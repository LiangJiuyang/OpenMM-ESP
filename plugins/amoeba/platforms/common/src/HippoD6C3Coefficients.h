// Explicit inverse-sixth scalar/window C3 loader and device-source adapter.
// Near energy and derivative share one retained scalar. The Fourier transform includes
// all represented modes, its nonzero zero mode and the positive self correction.
#ifndef OPENMM_HIPPO_D6_C3_COEFFICIENTS_H_
#define OPENMM_HIPPO_D6_C3_COEFFICIENTS_H_
#include "HippoC3Coefficients.h"
#include <cstring>
#include <limits>
namespace hippoD6C3 {
struct Coefficients {
    std::string id,path,fingerprint,evaluator;
    int P=0,grid=42,coulombGrid=42,spreadOrder=0,d1Order=0,degree=0,intervals=0,nodes=0,smoothness=3;
    double cs=0,cw=0,cutoff=0,qmax=0,self=0,zero=0;
    std::vector<double> h,hermite,fourier;
    std::vector<float> spread,d1,inv;
    bool automatic=false;
    hippoC3::Mesh mesh, chargeMesh;
    std::map<int, std::vector<float>> axisInv;
};
inline std::runtime_error error(const std::string& why){return std::runtime_error("HIPPO D6 C3: "+why);}
inline std::string quote(const std::string& s){return hippoC3::quote(s);}
inline std::string hashString(std::uint64_t h){std::ostringstream out;out<<"fnv1a64:"<<std::hex<<std::setw(16)<<std::setfill('0')<<h;return out.str();}
inline void hashBytes(std::uint64_t& h,std::uint64_t bits,int bytes){for(int j=0;j<bytes;j++){h^=(bits>>(8*j))&255;h*=1099511628211ULL;}}
template<class T>inline std::string bufferFingerprint(const std::vector<T>& a){
    std::uint64_t h=14695981039346656037ULL;
    for(T v:a){std::uint64_t bits=0;std::memcpy(&bits,&v,sizeof(T));hashBytes(h,bits,sizeof(T));}return hashString(h);
}
inline std::string scalarFingerprint(double value){return bufferFingerprint(std::vector<double>(1,value));}
inline std::string fileFingerprint(const std::string& bytes){std::uint64_t h=14695981039346656037ULL;for(unsigned char v:bytes){h^=v;h*=1099511628211ULL;}return hashString(h);}
inline int integer(double x,const std::string& key,int lo,int hi){if(!std::isfinite(x)||x!=std::floor(x)||x<lo||x>hi)throw error("invalid "+key);return (int)x;}
inline std::pair<double,double> globalAt(const std::vector<double>& a,double z){
    const double t=2*z-1;double b1=0,b2=0,d1=0,d2=0;
    for(int j=(int)a.size()-1;j>=1;j--){
        const double b=2*t*b1-b2+a[j],d=2*b1+2*t*d1-d2;b2=b1;b1=b;d2=d1;d1=d;
    }
    return std::make_pair(a[0]+t*b1-b2,2*(b1+t*d1-d2));
}
inline std::pair<double,double> hermiteAt(const Coefficients& c,double z){
    const double scaled=std::max(0.,std::min(1.,z))*c.intervals;const int i=std::min((int)std::floor(scaled),c.intervals-1);
    const double t=scaled-i;const double* a=c.hermite.data()+8*i;double p=a[7],d=0;
    for(int j=6;j>=0;j--){d=d*t+p;p=p*t+a[j];}return std::make_pair(p,c.intervals*d);
}
inline std::pair<double,double> scalarAt(const Coefficients& c,double z){return c.evaluator=="global"?globalAt(c.h,z):hermiteAt(c,z);}
inline std::vector<double> derivativeCheb(const std::vector<double>& a){
    if(a.size()<2)return std::vector<double>(1,0);
    const int n=a.size()-1;std::vector<double> d(n,0);d[n-1]=2*n*a[n];
    if(n>1)d[n-2]=2*(n-1)*a[n-1];
    for(int k=n-3;k>=0;k--)d[k]=d[k+2]+2*(k+1)*a[k+1];d[0]*=.5;
    for(double& x:d)x*=2;return d; // dz, because t=2z-1.
}
inline std::shared_ptr<Coefficients> load(const std::string& path){
    std::ifstream file(path.c_str(),std::ios::binary);if(!file)throw error("cannot read coefficient file "+path);
    std::ostringstream raw;raw<<file.rdbuf();const std::string bytes=raw.str();if(bytes.size()>8*1024*1024)throw error("coefficient file exceeds 8 MiB");
    std::istringstream in(bytes);in.imbue(std::locale::classic());std::string tag;
    if(!(in>>tag)||(tag!="hippo-d6-c3-v1" && tag!="hippo-d6-c3-large-v1"))throw error("unsupported coefficient format");
    const bool large=tag=="hippo-d6-c3-large-v1";
    const std::string invKey=large?"inv_moduli":"inv_moduli42";
    const std::set<std::string> scalarKeys={"mesh","P_disp","c_s","c_w","cutoff_nm","scalar_smoothness","window_endpoint_order","spread_order","d1_order","scalar_h_degree","hermite_points","fourier_nodes","fourier_qmax","self_value","fourier_zero"};
    const std::set<std::string> arrayKeys={"h6_cheb","hermite_coefficients","spread","d1","inv_moduli42","inv_moduli","fourier_values"};
    std::map<std::string,double> s;std::map<std::string,std::vector<double> > a;std::string id;bool end=false;
    while(in>>tag){
        if(tag=="end"){end=true;break;}
        if(tag=="coefficient_id"){if(!id.empty()||!(in>>id)||id.size()>256)throw error("invalid coefficient_id");continue;}
        if(scalarKeys.count(tag)){double v;if(s.count(tag)||!(in>>v)||!std::isfinite(v))throw error("invalid scalar "+tag);s[tag]=v;continue;}
        if(arrayKeys.count(tag)){int n;if(a.count(tag)||!(in>>n)||n<1||n>32768)throw error("invalid array count "+tag);std::vector<double>& values=a[tag];values.resize(n);for(double& v:values)if(!(in>>v)||!std::isfinite(v))throw error("invalid array value "+tag);continue;}
        throw error("unknown field or malformed counted array "+tag);
    }
    if(!end||(in>>tag)||id.empty())throw error("missing end or trailing fields");
    for(const std::string& k:scalarKeys)if(!s.count(k)&&(k!="mesh"||large))throw error("missing scalar "+k);
    for(const std::string& k:arrayKeys)if(!a.count(k)&&((k!="inv_moduli"&&k!="inv_moduli42")||k==invKey))throw error("missing array "+k);
    std::shared_ptr<Coefficients> c(new Coefficients());c->path=path;c->id=id;c->fingerprint=fileFingerprint(bytes);
    if(large) {
        c->grid=integer(s["mesh"],"mesh",42,168);
        if (c->grid != 60 && c->grid != 42 && c->grid != 80 && c->grid != 84 && c->grid != 168)
            throw error("unsupported dispersion mesh");
    }
    if(a.count(large?"inv_moduli42":"inv_moduli")||(!large&&s.count("mesh")))throw error("mixed coefficient formats");
    c->P=integer(s["P_disp"],"P_disp",5,7);c->degree=integer(s["scalar_h_degree"],"scalar_h_degree",3,64);
    c->spreadOrder=integer(s["spread_order"],"spread_order",1,64);c->d1Order=integer(s["d1_order"],"d1_order",1,63);
    if(c->d1Order!=std::max(1,c->spreadOrder-1))throw error("derivative order mismatch");
    c->intervals=integer(s["hermite_points"],"hermite_points",4096,4096);c->nodes=integer(s["fourier_nodes"],"fourier_nodes",4096,4096);
    c->cs=s["c_s"];c->cw=s["c_w"];c->cutoff=s["cutoff_nm"];c->qmax=s["fourier_qmax"];c->self=s["self_value"];c->zero=s["fourier_zero"];
    if(c->cs<=0||c->cw<=0||std::abs(c->cutoff-.7)>1e-12)throw error("requires positive bandwidths and cutoff 0.7 nm");
    if(c->qmax!=32)throw error("fourier qmax must be 32");
    if(s["scalar_smoothness"]!=3||s["window_endpoint_order"]!=3)throw error("requires scalar C3 and window C3");
    c->h=a["h6_cheb"];c->hermite=a["hermite_coefficients"];c->fourier=a["fourier_values"];
    if(c->h.size()!=c->degree+1||c->hermite.size()!=8*c->intervals||c->fourier.size()!=c->nodes+4||a[invKey].size()!=c->grid)throw error("array length mismatch");
    const char* names[2]={"spread","d1"};const int orders[2]={c->spreadOrder,c->d1Order};
    std::vector<float>* stored[2]={&c->spread,&c->d1};
    for(int level=0;level<2;level++){
        const auto& values=a[names[level]];int n=orders[level];
        if(values.size()!=c->P*n)throw error("lane array length mismatch");
        stored[level]->resize(values.size());
        for(int lane=0;lane<c->P;lane++)for(int j=0;j<n;j++){
            double v=values[(n-1-j)*c->P+lane];float f=(float)v;
            if(!std::isfinite(f)||(double)f!=v)throw error("window coefficients must contain actual FP32 values");
            (*stored[level])[lane*n+j]=f;
        }
    }
    for(int lane=0;lane<c->P;lane++)for(int j=0;j<c->d1Order;j++)
        if(c->d1[lane*c->d1Order+j]!=(float)((c->spreadOrder-1-j)*c->spread[lane*c->spreadOrder+j]))throw error("d1 must be derived from stored FP32 spread");
    for(double v:a[invKey]){float f=(float)v;if(!std::isfinite(f)||f<=0||(double)f!=v)throw error("invalid actual FP32 inverse modulus");c->inv.push_back(f);}
    std::vector<double> derivative=c->h;const double target[4]={1,-3,12,-60};
    for(int j=0;j<4;j++){double v=globalAt(derivative,1).first;if(std::abs(v-target[j])>1e-8)throw error("scalar cutoff jet mismatch");derivative=derivativeCheb(derivative);}
    const double origin=globalAt(c->h,0).first/std::pow(c->cutoff,6);
    if(std::abs(origin-c->self)>1e-11*std::max(1.,std::abs(origin)))throw error("scalar self value mismatch");
    if(c->fourier[0]!=c->zero||!(c->zero>0))throw error("Fourier zero value mismatch");
    // Check each interval directly: selecting a node via hermiteAt() only sees its right interval.
    std::vector<double> globalDerivatives[4];globalDerivatives[0]=c->h;
    for(int j=1;j<4;j++)globalDerivatives[j]=derivativeCheb(globalDerivatives[j-1]);
    for(int i=0;i<c->intervals;i++)for(int side=0;side<2;side++){
        const double z=(double)(i+side)/c->intervals;const double* local=c->hermite.data()+8*i;
        double scale=1;
        for(int j=0;j<4;j++){
            double actual=0;
            for(int k=7;k>=j;k--){double factor=1;for(int ell=0;ell<j;ell++)factor*=k-ell;actual=actual*side+factor*local[k];}
            actual*=scale;scale*=c->intervals;
            const double expected=globalAt(globalDerivatives[j],z).first;
            if(std::abs(actual-expected)>1e-8*std::max(1.,std::abs(expected)))throw error("Hermite endpoint jet differs from retained scalar");
        }
    }
    return c;
}
inline std::map<const void*,std::shared_ptr<Coefficients> >& registry(){static std::map<const void*,std::shared_ptr<Coefficients> > x;return x;}
inline std::mutex& registryMutex(){static std::mutex x;return x;}
inline std::shared_ptr<Coefficients> get(const void* key){std::lock_guard<std::mutex> lock(registryMutex());auto i=registry().find(key);return i==registry().end()?std::shared_ptr<Coefficients>():i->second;}
inline void release(const void* key){std::lock_guard<std::mutex> lock(registryMutex());registry().erase(key);}
inline std::shared_ptr<Coefficients> configure(const void* key,const std::shared_ptr<hippoC3::Coefficients>& coulomb){
    const char* path=std::getenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS");const char* evaluator=std::getenv("OPENMM_HIPPO_D6_C3_EVALUATOR");
    if(path==NULL&&evaluator==NULL){if(coulomb)throw error("Coulomb C3 and dispersion C3 controls must be enabled together");release(key);return std::shared_ptr<Coefficients>();}
    if(path==NULL||evaluator==NULL||!*path)throw error("COEFFICIENTS and EVALUATOR controls must be specified together");
    const std::string mode=evaluator;if(mode!="hermite")throw error("supported runtime evaluator is hermite");
    if(!coulomb||coulomb->nearMode!="table")throw error("requires a supported Coulomb C3 native table configuration");
    if (coulomb->tighterSplit) {
        path = std::getenv("OPENMM_HIPPO_D6_C3_TIGHT_COEFFICIENTS");
        if (path == nullptr || *path == '\0')
            throw error("missing paired tight dispersion coefficients");
    }
    auto c=load(path);
    const bool legacy=coulomb->P==7 && coulomb->grid==42 && c->P==5 && c->grid==42;
    const bool selected21=coulomb->P==6 && coulomb->grid==42 && c->P==5 && c->grid==42 && std::abs(c->cw-8.0)<1e-12;
    const bool selected171=coulomb->P==6 && coulomb->grid==81 && c->P==6 && c->grid==80 && std::abs(c->cw-9.14819279331136)<1e-12;
    const bool quartic = coulomb->P == 5 && c->P == 5 && std::abs(c->cw-8.0)<1e-12 &&
            c->spreadOrder == 11 &&
            ((coulomb->grid == 90 && c->grid == 42) || (coulomb->grid == 180 && c->grid == 84) ||
             (coulomb->grid == 360 && c->grid == 168));
    const bool standardCharge = coulomb->id == "HIPPO-C3-PME-Coulomb-v1";
    const bool standardDispersion = c->id == "HIPPO-C3-PME-Dispersion-v1";
    if (standardCharge || standardDispersion) {
        if (!standardCharge || !standardDispersion || c->P != 5 || c->grid != 60 ||
                c->spreadOrder != 11 || std::abs(c->cs-13) > 1e-12 || std::abs(c->cw-8) > 1e-12)
            throw error("unsupported paired C3 Coulomb and dispersion profiles");
        // The small box has exactly half as many grid planes at the same spacing.
        if (coulomb->grid == 48) {
            for (int i = 0; i < 30; i++)
                c->inv[i] = c->inv[2*i];
            c->inv.resize(30);
            c->grid = 30;
        }
    }
    else if ((!legacy && !selected21 && !selected171 && !quartic) || std::abs(c->cs-14.471)>1e-12)
        throw error("unsupported paired C3 Coulomb and dispersion profiles");
    c->automatic = coulomb->automatic;
    if (c->automatic && c->cutoff != coulomb->cutoff) {
        const double ratio3 = std::pow(c->cutoff/coulomb->cutoff, 3);
        for (double& value : c->fourier)
            value *= ratio3;
        c->zero = c->fourier[0];
        c->self *= ratio3*ratio3;
        c->cutoff = coulomb->cutoff;
    }
    c->mesh.fft.fill(c->grid);
    c->chargeMesh.fft.fill(coulomb->grid);
    c->coulombGrid=coulomb->grid;c->evaluator=mode;
    {std::lock_guard<std::mutex> lock(registryMutex());registry()[key]=c;}return c;
}
inline const std::vector<double>& nearPayload(const Coefficients& c){return c.evaluator=="global"?c.h:c.hermite;}
inline void apply(const Coefficients& c,hippopswf::EspCoefficients& e){
    e.P=c.P;e.c_s=c.cs;e.c_w=c.cw;e.c=c.cs;e.window_taper=0;e.spread_poly_order=c.spreadOrder;e.spread_der_poly_order=c.d1Order;e.spread_coeffs=c.spread;e.spread_der_coeffs=c.d1;
}
inline void setMesh(Coefficients& c, const hippoC3::Mesh& mesh, const hippoC3::Mesh& chargeMesh) {
    c.mesh = mesh;
    c.chargeMesh = chargeMesh;
    for (int n : mesh.fft)
        if (!c.axisInv.count(n))
            c.axisInv[n] = hippoC3::fittedInverseModuli(n, c.P, 1, c.spreadOrder, c.spread);
}
template<class T> inline std::vector<T> inverseModuli(const Coefficients& c, int n) {
    if (!c.automatic && n != c.grid)
        throw error("inverse moduli do not match configured mesh");
    const auto& values = c.automatic ? c.axisInv.at(n) : c.inv;
    return std::vector<T>(values.begin(), values.end());
}
inline double requiredCoverage(const Coefficients& c,const double recip[3][3],int nx,int ny,int nz){
    // All eight corners. Match espDispersion.cc exactly: fx=mx*recipX.x, fy=mx*recipY.x+my*recipY.y, etc.
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)
        if(!std::isfinite(recip[i][j]))throw error("reciprocal box entries must be finite");
    double largest=0;const int n[3]={nx/2,ny/2,nz/2};
    for(int sx:{-1,1})for(int sy:{-1,1})for(int sz:{-1,1}){
        const double m[3]={(double)sx*n[0],(double)sy*n[1],(double)sz*n[2]};double k2=0;
        for(int j=0;j<3;j++){double v=0;for(int i=0;i<3;i++)v+=m[i]*recip[j][i];k2+=v*v;}
        largest=std::max(largest,2*std::acos(-1.)*c.cutoff*std::sqrt(k2));
    }
    return largest;
}
inline void validateCoverage(const Coefficients& c,const double recip[3][3],int nx,int ny,int nz){
    if (!(requiredCoverage(c, recip, nx, ny, nz) < c.qmax))
        throw error("compact Fourier qmax does not cover represented FFT cube; box rejected");
}

// Extend the true compact transform on the original sampling lattice. This is
// needed only if an FFT corner in the current box leaves the packaged table.
// For q >= 32 the exterior radial integral is well conditioned in Laplace form:
// x^-5 = integral_0^inf t^4 exp(-tx) dt / 24. The omitted t>64 tail is <2e-22
// after the q denominators at these frequencies.
inline void extendFourier(Coefficients& c, double required) {
    const double dq = c.qmax/c.nodes;
    const double count = std::ceil(1.05*required/dq);
    if (!std::isfinite(count) || count > std::numeric_limits<int>::max()-4)
        throw error("dispersion Fourier table exceeds the supported size");
    const int nodes = static_cast<int>(count);
    const int panels = std::max(1, static_cast<int>(std::ceil((nodes+3)*dq/16)));
    const int order = 24, tailOrder = 64;
    double u[order], w[order], t[tailOrder], tw[tailOrder];
    hippopswf::legerts(order, u, w);
    hippopswf::legerts(tailOrder, t, tw);
    std::vector<double> x, mass;
    for (int panel = 0; panel < panels; panel++)
        for (int j = 0; j < order; j++) {
            const double r = (panel+0.5*(1+u[j]))/panels;
            x.push_back(r);
            mass.push_back(w[j]*r*globalAt(c.h, r*r).first/(2*panels));
        }
    for (int j = 0; j < tailOrder; j++) {
        t[j] = 32*(1+t[j]);
        tw[j] *= (32.0/24)*std::pow(t[j], 4)*std::exp(-t[j]);
    }
    const double scale = 4*std::acos(-1.0)/std::pow(c.cutoff, 3);
    const int first = static_cast<int>(c.fourier.size());
    c.fourier.resize(nodes+4);
    for (int i = first; i < nodes+4; i++) {
        const double q = i*dq, sinq = std::sin(q), cosq = std::cos(q);
        double integral = 0;
        for (size_t j = 0; j < x.size(); j++)
            integral += mass[j]*std::sin(q*x[j]);
        for (int j = 0; j < tailOrder; j++)
            integral += tw[j]*(t[j]*sinq+q*cosq)/(t[j]*t[j]+q*q);
        c.fourier[i] = scale*integral/q;
    }
    c.nodes = nodes;
    c.qmax = nodes*dq;
}
inline std::string scalarKernel(const Coefficients& c, bool useFloatHermite=false){
    if (useFloatHermite && c.evaluator == "hermite") {
        // Keep the stored FP64 coefficients and round each load to the evaluation precision.
        // Simultaneous Horner evaluation differentiates the same local polynomial.
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "DEVICE void lookupEspDispersionS6(real x, GLOBAL const float2* RESTRICT table, real* RESTRICT s6, real* RESTRICT ds6) {\n"
            << "    const int intervals = " << c.intervals << R"(;
    float scaled = (x*x)*intervals;
    int index = min((int) scaled, intervals-1);
    float t = scaled-index;
    GLOBAL const double* row = (GLOBAL const double*) table+8*index;
    float h = (float) row[7], dh = 0;
    for (int j = 6; j >= 0; --j) {
        dh = dh*t+h;
        h = h*t+(float) row[j];
    }
    *s6 = h;
    *ds6 = (2*x)*(dh*intervals);
}
)";
        return out.str();
    }
    std::ostringstream out;out.imbue(std::locale::classic());
    out<<"// HIPPO_D6_C3_FP64_SAME_SCALAR_DERIVATIVE\nDEVICE void lookupEspDispersionS6(real x, GLOBAL const float2* RESTRICT table, real* RESTRICT s6, real* RESTRICT ds6) {\n";
    out<<" GLOBAL const double* RESTRICT a=(GLOBAL const double*)table;\n const double xd=(double)x,z=xd*xd;\n double h=0,dh=0;\n";
    if(c.evaluator=="hermite"){
        out<<" const double scaled=z*(double)"<<c.intervals<<"; const int index=min((int)floor(scaled),"<<c.intervals-1<<"); const double t=scaled-index;\n";
        out<<" a+=8*index;h=a[7];\n for(int j=6;j>=0;j--){dh=dh*t+h;h=h*t+a[j];}\n dh*=(double)"<<c.intervals<<";\n";
    }else{
        out<<" const double t=2*z-1;double b1=0,b2=0,d1=0,d2=0;\n for(int j="<<c.h.size()-1<<";j>=1;j--){const double b=2*t*b1-b2+a[j],d=2*b1+2*t*d1-d2;b2=b1;b1=b;d2=d1;d1=d;}\n h=a[0]+t*b1-b2;dh=2*(b1+t*d1-d2);\n";
    }
    out<<" *s6=(real)h;*ds6=(real)(2*xd*dh); // z=x^2: dS6/dx=2*x*dH6/dz\n}\n";return out.str();
}
inline std::string nearHeader(const std::string& input,const std::shared_ptr<Coefficients>& c,bool useFloatHermite=false){
    if(!c)return input;
    const size_t start=input.find("DEVICE void lookupEspDispersionS6(");if(start==std::string::npos)throw error("missing dispersion lookup splice");
    const size_t end=input.find("\n}",start);if(end==std::string::npos)throw error("missing dispersion lookup end");
    const std::string old=input.substr(start,end+2-start);return hippoC3::replaceOne(input,old,scalarKernel(*c,useFloatHermite));
}
inline std::string dispersionSource(const std::string& input,const std::shared_ptr<Coefficients>& c){
    if(!c)return input;std::string s=input;
    s=hippoC3::replaceOne(s,"DEVICE inline real espDispHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {","DEVICE inline real espDispHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {\n    x -= (real)0.5; // Actual centered C3 dispersion lane polynomial");
    s=hippoC3::replaceOne(s,"GLOBAL const float* RESTRICT table, real invDk,","GLOBAL const double* RESTRICT table, double invDk,");
    if (c->automatic) {
        s=hippoC3::replaceOne(s, "GLOBAL const real* RESTRICT invModZ) {", "GLOBAL const real* RESTRICT invModZ, int tableSize) {");
        s=hippoC3::replaceOne(s, "j+2 < ESP_DISP_TABLE_SIZE", "j+2 < tableSize");
    }
    s=hippoC3::replaceOne(s,"const real x = kmag*invDk;","const double x = (double)kmag*invDk;");
    s=hippoC3::replaceOne(s,"real multiplier = 0;","double multiplier = 0;");
    s=hippoC3::replaceOne(s,"const real f = x-j;","const double f = x-j;");
    s=hippoC3::replaceOne(s,"const real p0 = table[j == 0 ? 1 : j-1], p1 = table[j], p2 = table[j+1], p3 = table[j+2];","const double p0 = table[j == 0 ? 1 : j-1], p1 = table[j], p2 = table[j+1], p3 = table[j+2];");
    return hippoC3::replaceOne(s,"multiplier = p1 + (real) 0.5*f*","multiplier = p1 + (double) 0.5*f*");
}
inline std::string coulombEvidence(const std::string& input,const std::shared_ptr<Coefficients>& c){
    if(!c)return input;
    std::ostringstream p;p<<"\"P_disp\":"<<c->P;
    std::string text=hippoC3::replaceOne(hippoC3::replaceOne(input,"\"P_disp\":7",p.str()),"\"dispersion_policy\":\"plain_P7_same_fixed_grid\"","\"dispersion_policy\":\"compact_C3_D6_independent_window_fixed42\"");
    if (c->automatic) {
        const auto fixed = hippoC3::axes(std::array<int, 3>{{c->coulombGrid, c->coulombGrid, c->coulombGrid}});
        text = hippoC3::replaceOne(text, "\"dispersion_grid\":"+fixed, "\"dispersion_grid\":"+
                hippoC3::axes(c->mesh.fft)+",\"dispersion_grid_target\":"+hippoC3::axes(c->mesh.target));
        return hippoC3::replaceOne(text, "compact_C3_D6_independent_window_fixed42", "compact_C3_D6_fitted_per_axis");
    }
    if (c->grid != c->coulombGrid) {
        std::ostringstream oldGrid,newGrid;
        oldGrid<<"\"dispersion_grid\":["<<c->coulombGrid<<','<<c->coulombGrid<<','<<c->coulombGrid<<']';
        newGrid<<"\"dispersion_grid\":["<<c->grid<<','<<c->grid<<','<<c->grid<<']';
        text=hippoC3::replaceOne(text,oldGrid.str(),newGrid.str());
        text=hippoC3::replaceOne(text,"compact_C3_D6_independent_window_fixed42","compact_C3_D6_independent_window_mesh_specific");
    }
    return text;
}
inline std::string evidence(const Coefficients& c,int pc,int nx,int ny,int nz,const std::string& precision,bool useFloatHermite=false){
    std::ostringstream o;o.imbue(std::locale::classic());o<<std::setprecision(17);
    o<<"{\"coefficient_id\":"<<quote(c.id)<<",\"coefficient_path\":"<<quote(c.path)<<",\"loaded_file_fingerprint\":"<<quote(c.fingerprint)
     <<",\"model\":\"hippo\",\"method\":\"ESP\",\"P_charge\":"<<pc<<",\"P_disp\":"<<c.P<<",\"evaluator\":"<<quote(c.evaluator)
     <<",\"precision\":"<<quote(precision)<<",\"near_precision\":"<<quote(useFloatHermite && c.evaluator=="hermite" ? "float32" : "float64")<<",\"fourier_precision\":\"float64\",\"window_precision\":\"float32\",\"deconvolution_precision\":\"float32\""
     <<",\"scalar_smoothness\":"<<c.smoothness<<",\"window_endpoint_order\":"<<c.smoothness<<",\"cutoff_nm\":"<<c.cutoff<<",\"c_s\":"<<c.cs<<",\"c_w\":"<<c.cw
     <<",\"scalar_h_degree\":"<<c.degree<<",\"spread_order\":"<<c.spreadOrder<<",\"d1_order\":"<<c.d1Order<<",\"hermite_points\":"<<c.intervals
     <<",\"fourier_nodes\":"<<c.nodes<<",\"fourier_qmax\":"<<c.qmax<<",\"self_value\":"<<c.self<<",\"fourier_zero\":"<<c.zero
     <<",\"electrostatic_grid\":"<<hippoC3::axes(c.automatic ? c.chargeMesh.fft : std::array<int, 3>{{c.coulombGrid, c.coulombGrid, c.coulombGrid}})<<",\"dispersion_grid\":["<<nx<<','<<ny<<','<<nz<<"]"
     <<",\"dispersion_policy\":"<<quote(c.automatic?"compact_C3_D6_fitted_per_axis":c.grid==42?"compact_C3_D6_independent_window_fixed42":"compact_C3_D6_independent_window_mesh_specific")<<",\"fourier_policy\":\"true_compact_all_represented_fft_modes\""
     <<",\"self_correction_sign\":\"+0.5*c6^2*M6(0)\",\"lane_coordinate\":\"dr-0.5\",\"near_argument_abi\":\"float2_pointer_reinterpreted_FP64\""
     <<",\"scalar_buffer_fingerprint\":"<<quote(bufferFingerprint(c.h))<<",\"hermite_buffer_fingerprint\":"<<quote(bufferFingerprint(c.hermite))
     <<",\"near_buffer_fingerprint\":"<<quote(bufferFingerprint(nearPayload(c)))<<",\"spread_buffer_fingerprint\":"<<quote(bufferFingerprint(c.spread))
     <<",\"d1_buffer_fingerprint\":"<<quote(bufferFingerprint(c.d1));
    if (c.automatic)
        o<<",\"inv_moduli_axis_fingerprints\":["<<quote(bufferFingerprint(c.axisInv.at(nx)))<<','
         <<quote(bufferFingerprint(c.axisInv.at(ny)))<<','<<quote(bufferFingerprint(c.axisInv.at(nz)))<<']';
    else
        o<<",\"inv_moduli_buffer_fingerprint\":"<<quote(bufferFingerprint(c.inv));
    o<<",\"fourier_buffer_fingerprint\":"<<quote(bufferFingerprint(c.fourier))<<",\"self_fingerprint\":"<<quote(scalarFingerprint(c.self))
     <<",\"zero_fingerprint\":"<<quote(scalarFingerprint(c.zero))<<'}';return o.str();
}
} // namespace hippoD6C3
#endif

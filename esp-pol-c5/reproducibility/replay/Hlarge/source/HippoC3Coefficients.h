#include "C5NearTableData.h"
// Isolated CPU loader and runtime source assembly for Coulomb scalar C3 / window C3.
// This header does not change the frozen mathematical header or the HIPPO class ABI.
#ifndef OPENMM_HIPPO_C3_COEFFICIENTS_H_
#define OPENMM_HIPPO_C3_COEFFICIENTS_H_
#include "HippoEspPswf.h"
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <cstdlib>
#include <cstdint>
namespace hippoC3 {
struct Coefficients {
    std::string id, path, fingerprint;
    std::string nearMode="analytic", directTablesFingerprint="unused", correctionTablesFingerprint="unused", packedBn0123Fingerprint="unused";
    int tablePoints=0;
    int P, grid, order[4];
    int subcells=1;
    int windowEndpoint=3, scalarSmoothness=3;
    double cs, cw, cutoff, psi0, c0, dipole, quadrupole, plasma, qCut;
    std::vector<float> spread[4];
    std::vector<double> h, far[6], split;
    std::map<int,std::vector<double> > inv;
};
inline std::runtime_error error(const std::string& why) {return std::runtime_error("HIPPO C3: "+why);}
inline std::string quote(const std::string& value) {
    std::ostringstream s;s<<'"';
    for(unsigned char c:value) {if(c=='"'||c=='\\')s<<'\\'<<c;else if(c<32)s<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<(int)c;else s<<c;}
    s<<'"';return s.str();
}
inline double evaluate(const std::vector<double>& a,double t) {
    double b1=0,b2=0;for(int j=(int)a.size()-1;j>=1;j--){double b=2*t*b1-b2+a[j];b2=b1;b1=b;}return a[0]+t*b1-b2;
}
inline double farAt(const Coefficients& c,int m,double r){double x=r/c.cutoff;return evaluate(c.far[m],2*x*x-1);}
inline int integer(double value,const std::string& key,int lo,int hi) {
    if(!std::isfinite(value)||value!=std::floor(value)||value<lo||value>hi)throw error("invalid "+key);return (int)value;
}
inline std::shared_ptr<Coefficients> load(const std::string& path) {
    std::ifstream file(path.c_str(),std::ios::binary);if(!file)throw error("cannot read coefficient file "+path);
    std::ostringstream contents;contents<<file.rdbuf();std::string bytes=contents.str();
    if(bytes.size()>4*1024*1024)throw error("coefficient file exceeds 4 MiB");
    std::uint64_t hash=14695981039346656037ULL;for(unsigned char b:bytes){hash^=b;hash*=1099511628211ULL;}
    std::ostringstream fingerprint;fingerprint<<"fnv1a64:"<<std::hex<<std::setw(16)<<std::setfill('0')<<hash;
    std::istringstream in(bytes);in.imbue(std::locale::classic());std::string tag;
    if(!(in>>tag)||tag!="hippo-c3-coefficients-v1")throw error("unsupported coefficient format");
    const std::set<std::string> scalarKeys={"reciprocal_q_cut","subcells","P","c_s","c_w","cutoff_nm","scalar_smoothness","window_endpoint_order","spread_order","d1_order","d2_order","d3_order","far_h_degree","split_degree","psi0","c0","dipole_far_field_A0","quadrupole_far_field_B0","plasma_energy_factor"};
    const std::set<std::string> arrayKeys={"spread","d1","d2","d3","far_h_cheb","far_r0_cheb","far_r1_cheb","far_r2_cheb","far_r3_cheb","far_r4_cheb","far_r5_cheb","split_cheb","inv_moduli21","inv_moduli42","inv_moduli48","inv_moduli54","inv_moduli64","inv_moduli72","inv_moduli81","inv_moduli90","inv_moduli96","inv_moduli108","inv_moduli120","inv_moduli128","inv_moduli144","inv_moduli162","inv_moduli180","inv_moduli360"};
    std::map<std::string,double> scalars;std::map<std::string,std::vector<double> > arrays;std::string id;bool end=false;
    while(in>>tag) {
        if(tag=="end"){end=true;break;}
        if(tag=="coefficient_id") {if(!id.empty()||!(in>>id)||id.size()>256)throw error("invalid coefficient_id");continue;}
        if(scalarKeys.count(tag)) {double value;if(scalars.count(tag)||!(in>>value)||!std::isfinite(value))throw error("invalid scalar "+tag);scalars[tag]=value;continue;}
        if(arrayKeys.count(tag)) {int count;if(arrays.count(tag)||!(in>>count)||count<1||count>65536)throw error("invalid array size "+tag);std::vector<double>& a=arrays[tag];a.resize(count);for(double& value:a)if(!(in>>value)||!std::isfinite(value))throw error("invalid array value "+tag);continue;}
        throw error("unknown field "+tag);
    }
    if(!end||(in>>tag)||id.empty())throw error("missing end or trailing fields");
    for(const std::string& k:scalarKeys)if(!scalars.count(k)&&k!="far_h_degree"&&k!="split_degree"&&k!="subcells"&&k!="reciprocal_q_cut")throw error("missing scalar "+k);
    for(const std::string& k:arrayKeys)if(k.compare(0,10,"inv_moduli")!=0&&!arrays.count(k))throw error("missing array "+k);
    std::shared_ptr<Coefficients> c(new Coefficients());c->id=id;c->path=path;c->fingerprint=fingerprint.str();c->grid=0;
    c->subcells=scalars.count("subcells")?integer(scalars["subcells"],"subcells",1,256):1;
    if(c->subcells&(c->subcells-1))throw error("subcells must be a power of two");
    c->P=integer(scalars["P"],"P",5,7);c->cs=scalars["c_s"];c->cw=scalars["c_w"];c->cutoff=scalars["cutoff_nm"];

    c->scalarSmoothness=integer(scalars["scalar_smoothness"],"scalar_smoothness",3,5);
    if(c->scalarSmoothness==5) {
        const char* admitted=std::getenv("HIPPO_C5_MULTIPOLE_DIAGNOSTIC");
        if(admitted==NULL||std::string(admitted)!="1"||!((id=="H171-C5-N180-C12.024-Q32-W14"&&std::abs(scalars["reciprocal_q_cut"]-32.0)<1e-12)||(id=="H1375-C5-N360-C12.024-Q32-W14"&&std::abs(scalars["reciprocal_q_cut"]-32.0)<1e-12)||(id=="H21-C5-N90-C12.024-Q32-W14"&&std::abs(scalars["reciprocal_q_cut"]-32.0)<1e-12)||(id=="H21-C5-N96-C12.024-Q32-W10"&&std::abs(scalars["reciprocal_q_cut"]-32.0)<1e-12)||(id=="H21-C5-N96-C12.024-Q32-W14"&&std::abs(scalars["reciprocal_q_cut"]-32.0)<1e-12)||(id=="H21-C5-N108-C12.024-Q32-W12"&&std::abs(scalars["reciprocal_q_cut"]-32.0)<1e-12)||(id=="H21-C5-N120-C12.024-Q32-W10"&&std::abs(scalars["reciprocal_q_cut"]-32.0)<1e-12))||
           c->P!=5||std::abs(c->cs-12.024)>1e-12||std::abs(c->cw-12.432)>1e-12||
           c->subcells!=1||scalars["window_endpoint_order"]!=5)
            throw error("scalar C5 requires the explicitly enabled H-21k P5 diagnostic profile");
    } else if(c->scalarSmoothness!=3) throw error("unsupported scalar endpoint order");
    if(scalars["window_endpoint_order"]==2) {
        const char* admitted=std::getenv("HIPPO_PAPER_B2_DIAGNOSTIC");
        const std::string prefix="diagnostic-paper-B2-P5-C2-H7-N256";
        if(scalars["scalar_smoothness"]!=3||c->P!=5||c->cs!=12.024||c->cw!=12.43205514510644||c->subcells!=256||id.compare(0,prefix.size(),prefix)!=0||admitted==NULL||std::string(admitted)!="1")
            throw error("article B2 C2 requires exact identity, scalar C3 and HIPPO_PAPER_B2_DIAGNOSTIC=1");
    } else {
        if(c->scalarSmoothness==3&&scalars["window_endpoint_order"]!=3)throw error("requires explicit scalar C3 and window C3");
    }
    c->windowEndpoint=(int)scalars["window_endpoint_order"];
    if((std::abs(c->cs-14.471)>1e-12&&std::abs(c->cs-12.024)>1e-12)||(!std::isfinite(c->cw)||c->cw<8.0||c->cw>16.0)||std::abs(c->cutoff-.7)>1e-12)throw error("requires scalar bandwidth 12.024 or14.471, window bandwidth8..16 and cutoff0.7nm");

    c->qCut=scalars.count("reciprocal_q_cut")?scalars["reciprocal_q_cut"]:c->cs;
    if(c->qCut<c->cs-1e-12)throw error("reciprocal_q_cut must be at least c_s");
    if(std::abs(c->cs-12.024)<=1e-12) {
        bool allowed=false;for(double value:{12.024,14.471,16.0,32.0})if(std::abs(c->qCut-value)<=1e-12)allowed=true;
        if(!allowed)throw error("Cs12 reciprocal_q_cut is outside the four declared cuts");
    } else if(std::abs(c->qCut-c->cs)>1e-12)throw error("legacy Cs14 profiles require reciprocal_q_cut equal to c_s");
    const char* names[4]={"spread","d1","d2","d3"};const char* orders[4]={"spread_order","d1_order","d2_order","d3_order"};
    for(int level=0;level<4;level++) {
        c->order[level]=integer(scalars[orders[level]],orders[level],1,64);
        int n=c->order[level];if(c->subcells>1&&n!=8-level)throw error("subcell runtime requires degree7 base");const std::vector<double>& a=arrays[names[level]];if((int)a.size()!=c->P*c->subcells*n)throw error("lane coefficient length mismatch");
        if(level&&n!=std::max(1,c->order[level-1]-1))throw error("derivative order mismatch");
        c->spread[level].resize(a.size());
        const int lanes=c->P*c->subcells;
        for(int lane=0;lane<lanes;lane++)for(int j=0;j<n;j++)c->spread[level][lane*n+j]=(float)a[(n-1-j)*lanes+lane];
        if(level) {
            int oldOrder=c->order[level-1];
            for(int lane=0;lane<lanes;lane++)for(int j=0;j<n;j++) {
                volatile float first=(float)((oldOrder-1-j)*c->spread[level-1][lane*oldOrder+j]);
                float derived=(float)(first*(float)c->subcells);
                if(c->spread[level][lane*n+j]!=derived)throw error("derivatives must be recursively derived from stored float base");
            }
        }
    }
    c->h=arrays["far_h_cheb"];c->split=arrays["split_cheb"];
    if(c->h.size()>128||c->split.size()>128)throw error("Chebyshev order exceeds diagnostic limit");
    if(scalars.count("far_h_degree")&&scalars["far_h_degree"]!=(double)c->h.size()-1)throw error("far_h_degree mismatch");
    if(scalars.count("split_degree")&&scalars["split_degree"]!=(double)c->split.size()-1)throw error("split_degree mismatch");
    for(int m=0;m<6;m++) {std::ostringstream key;key<<"far_r"<<m<<"_cheb";c->far[m]=arrays[key.str()];if(c->far[m].size()>c->h.size())throw error("untrimmed radial order");}
    std::set<int> inverseInventory;
    for(int n:{21,42,48,54,64,72,81,90,96,108,120,128,144,162,180,360}) {
        std::ostringstream key;key<<"inv_moduli"<<n;
        const auto found=arrays.find(key.str());
        if(found==arrays.end())continue;
        c->inv[n]=found->second;inverseInventory.insert(n);
        if((int)c->inv[n].size()!=n)throw error("inverse modulus size mismatch");
        for(double v:c->inv[n])if(v<0)throw error("negative inverse modulus");
    }
    const std::set<int> legacyInverseInventory={21,42,81,162};
    if(inverseInventory.size()!=1&&inverseInventory!=legacyInverseInventory)
        throw error("requires one current mesh inverse table or the exact four legacy tables");
    c->psi0=scalars["psi0"];c->c0=scalars["c0"];c->dipole=scalars["dipole_far_field_A0"];c->quadrupole=scalars["quadrupole_far_field_B0"];c->plasma=scalars["plasma_energy_factor"];
    if(c->c0<=0)throw error("nonpositive c0");
    if(c->scalarSmoothness==5) {
        if(!((id=="H171-C5-N180-C12.024-Q32-W14"&&inverseInventory==std::set<int>{180})||(id=="H1375-C5-N360-C12.024-Q32-W14"&&inverseInventory==std::set<int>{360})||(id=="H21-C5-N90-C12.024-Q32-W14"&&inverseInventory==std::set<int>{90})||(id=="H21-C5-N96-C12.024-Q32-W10"&&inverseInventory==std::set<int>{96})||(id=="H21-C5-N96-C12.024-Q32-W14"&&inverseInventory==std::set<int>{96})||(id=="H21-C5-N108-C12.024-Q32-W12"&&inverseInventory==std::set<int>{108})||(id=="H21-C5-N120-C12.024-Q32-W10"&&inverseInventory==std::set<int>{120})))throw error("scalar C5 requires its candidate-specific mesh inverse");
        static const int bare[6]={1,1,3,15,105,945};
        for(int d=0;d<6;d++) {
            const double target=bare[d]/std::pow(c->cutoff,2*d+1);
            if(c->far[d].size()+d!=c->h.size()||std::abs(farAt(*c,d,c->cutoff)-target)>1e-10*target)
                throw error("scalar C5 radial endpoint mismatch");
        }
    }
    return c;
}

// Stored float buffers use canonical little-endian IEEE754 bytes in their FNV evidence.
inline void tableHashFloat(std::uint64_t& hash,float value) {
    std::uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));
    for(int b=0;b<4;b++){hash^=(bits>>(8*b))&255;hash*=1099511628211ULL;}
}
inline std::string tableHashString(std::uint64_t hash) {
    std::ostringstream out;out<<"fnv1a64:"<<std::hex<<std::setw(16)<<std::setfill('0')<<hash;return out.str();
}

// ComputeContext::doubleToString(value,false), in the admitted mixed context.
inline std::string mixedReciprocalArgumentDefine(double value) {
    std::ostringstream out;out.imbue(std::locale::classic());out.precision(8);out<<std::scientific<<value<<'f';return out.str();
}
inline std::string reciprocalConfigEvidence(const Coefficients& c,const std::string& argumentDefine,const std::string& orderDefine,const std::vector<float>& host,const std::vector<float>& gpu) {
    size_t used=0;const float actualScale=std::stof(argumentDefine,&used);
    if(!std::isfinite(actualScale)||actualScale<=0||used+1!=argumentDefine.size()||argumentDefine.back()!='f')throw error("invalid actual mixed ESP_ARG_SCALE define");
    size_t orderUsed=0;const int order=std::stoi(orderDefine,&orderUsed);
    if(orderUsed!=orderDefine.size()||order<1||size_t(order)!=host.size()||host.size()!=gpu.size())throw error("actual ESP_CHEB_ORDER/upload count mismatch");
    if(std::memcmp(host.data(),gpu.data(),host.size()*sizeof(float))!=0)throw error("actual reciprocal coefficient GPU readback differs");
    std::uint64_t hostHash=14695981039346656037ULL,gpuHash=hostHash;
    for(float value:host)tableHashFloat(hostHash,value);for(float value:gpu)tableHashFloat(gpuHash,value);
    std::ostringstream out;out.imbue(std::locale::classic());out<<std::setprecision(17);
    out<<"{\"c_s\":"<<c.cs<<",\"q_cut\":"<<c.qCut<<",\"actual_arg_scale\":"<<double(actualScale)<<",\"order\":"<<order<<",\"coefficient_count\":"<<gpu.size()<<",\"host_fnv1a64\":"<<quote(tableHashString(hostHash))<<",\"gpu_fnv1a64\":"<<quote(tableHashString(gpuHash))<<",\"readback_exact\":true}";return out.str();
}

inline void buildNativeTables(Coefficients& c,int points,std::vector<float> direct[6],std::vector<float> correction[6]) {
    if(points!=4096)throw error("native C3 diagnostic requires 4096 table points");
    static const double bare[6]={1,1,3,15,105,945};
    for(int m=0;m<6;m++){direct[m].resize(points+4);correction[m].resize(points+4);}
    for(int i=0;i<points+4;i++) {
        if(i>points){for(int m=0;m<6;m++){direct[m][i]=0;correction[m][i]=(float)-bare[m];}continue;}
        if(i==0){for(int m=0;m<6;m++){direct[m][i]=(float)bare[m];correction[m][i]=0;}continue;}
        const double x=(double)i/points;const double r=x*c.cutoff;const double r2=r*r;double power=r;
        for(int m=0;m<6;m++) {
            const double corr=-power*farAt(c,m,r);
            correction[m][i]=(float)corr;direct[m][i]=(float)(bare[m]+corr);power*=r2;
        }
    }
    std::uint64_t directHash=14695981039346656037ULL,correctionHash=directHash,packedHash=directHash;
    for(int m=0;m<6;m++)for(int i=0;i<points+4;i++){tableHashFloat(directHash,direct[m][i]);tableHashFloat(correctionHash,correction[m][i]);}
    for(int i=0;i<points+4;i++)for(int m=0;m<4;m++)tableHashFloat(packedHash,direct[m][i]);
    c.tablePoints=points;c.directTablesFingerprint=tableHashString(directHash);c.correctionTablesFingerprint=tableHashString(correctionHash);c.packedBn0123Fingerprint=tableHashString(packedHash);
}

inline std::map<const void*,std::shared_ptr<Coefficients> >& registry(){static std::map<const void*,std::shared_ptr<Coefficients> > value;return value;}
inline std::mutex& registryMutex(){static std::mutex value;return value;}
inline std::shared_ptr<Coefficients> get(const void* key){std::lock_guard<std::mutex> lock(registryMutex());auto i=registry().find(key);return i==registry().end()?std::shared_ptr<Coefficients>():i->second;}
inline void release(const void* key){std::lock_guard<std::mutex> lock(registryMutex());registry().erase(key);}
inline std::shared_ptr<Coefficients> configure(const void* key,int P,double cutoff,bool periodic,bool esp,bool mixed,bool singleContext,double tolerance) {
    const char* path=std::getenv("OPENMM_HIPPO_C3_COEFFICIENTS");const char* grid=std::getenv("OPENMM_HIPPO_C3_GRID");
    if(path==NULL&&grid==NULL){release(key);return std::shared_ptr<Coefficients>();}
    if(path==NULL||grid==NULL||!*path)throw error("coefficient path and fixed grid must be specified together");
    if(!periodic||!esp||!mixed||!singleContext||std::abs(cutoff-.7)>1e-12||std::abs(tolerance-1e-5)>1e-15)throw error("diagnostic requires periodic ESP mixed precision, one context, cutoff .7 nm and tolerance 1e-5");
    int size=0;
    for(int allowed:{42,48,54,64,72,81,90,96,108,120,128,144,162,180,360})if(std::string(grid)==std::to_string(allowed))size=allowed;
    if(!size)throw error("OPENMM_HIPPO_C3_GRID is outside the finite joint/legacy mesh set");
    auto c=load(path);if(c->P!=P)throw error("coefficient P disagrees with OPENMM_HIPPO_PLAIN_ORDER");
    const bool c12=std::abs(c->cs-12.024)<=1e-12;
    if((c12&&P!=5)||(!c12&&size!=42&&size!=81&&size!=162))
        throw error("scalar/order/grid combination is outside the fixed joint experiment");
    if(!c->inv.count(size))throw error("actual mesh has no matching stored-window inverse table");
    c->grid=size;
    const char* mode=std::getenv("OPENMM_HIPPO_C3_NEAR_MODE");
    if(mode!=NULL){c->nearMode=mode;if(c->nearMode!="analytic"&&c->nearMode!="table"&&c->nearMode!="c5-hermite")throw error("OPENMM_HIPPO_C3_NEAR_MODE must be exactly analytic or table");}
    if(c->scalarSmoothness==5&&c->nearMode!="analytic"&&c->nearMode!="c5-hermite")
        throw error("scalar C5 requires its analytic or derivative-consistent near evaluator");
    if(c->nearMode=="c5-hermite"){
        if(c->scalarSmoothness!=5||!((c->grid==90&&c->fingerprint==hippoC5NearData::profileFingerprint)||(c->grid==180&&c->id=="H171-C5-N180-C12.024-Q32-W14"&&c->fingerprint=="fnv1a64:a121ca7330c8734c")||(c->grid==360&&c->id=="H1375-C5-N360-C12.024-Q32-W14"&&c->fingerprint=="fnv1a64:519bcc2b5d4ffebb")))
            throw error("C5 Hermite table requires the exact vetted Coulomb scalar");
        c->tablePoints=hippoC5NearData::intervals;
        c->packedBn0123Fingerprint=hippoC5NearData::tableFingerprint;
    }
    {std::lock_guard<std::mutex> lock(registryMutex());registry()[key]=c;}return c;
}
inline void apply(const Coefficients& c,hippopswf::EspCoefficients& e) {
    e.c_s=c.cs;e.c_w=c.cw;e.c=c.cs;e.P=c.P;e.window_taper=0;e.psi0=c.psi0;e.c0=c.c0;e.dipole_far_field_A0=c.dipole;e.quadrupole_far_field_B0=c.quadrupole;e.plasma_energy_factor=c.plasma;
    e.spread_poly_order=c.order[0];e.spread_der_poly_order=c.order[1];e.spread_der2_poly_order=c.order[2];e.spread_der3_poly_order=c.order[3];
    e.spread_coeffs=c.spread[0];e.spread_der_coeffs=c.spread[1];e.spread_der2_coeffs=c.spread[2];e.spread_der3_coeffs=c.spread[3];e.split_fourier_cheb_order=c.split.size();e.split_fourier_cheb_coeffs=c.split;
}
template<class T>inline std::vector<T> inverseModuli(const Coefficients& c,int n){auto it=c.inv.find(n);if(it==c.inv.end())throw error("fixed mesh has no fitted-window inverse moduli");return std::vector<T>(it->second.begin(),it->second.end());}
inline std::string replaceOne(std::string text,const std::string& old,const std::string& replacement) {
    size_t i=text.find(old);if(i==std::string::npos||text.find(old,i+old.size())!=std::string::npos)throw error("frozen kernel source does not match reviewed splice");text.replace(i,old.size(),replacement);return text;
}
inline std::string c5NearHelper(const Coefficients& c) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17);
    const int n=hippoC5NearData::intervals;
    for(int order:{2,3,5}) {
        out<<"DEVICE inline void hippoC5FarJets"<<order
           <<"(real r, GLOBAL const float4* RESTRICT packed, mixed* far) {\n"
           <<" const mixed x=(mixed)r*(mixed)("<<1/c.cutoff<<");\n"
           <<" const mixed z=x*x*(mixed)"<<n<<";\n"
           <<" const int cell=min((int)z,"<<n-1<<"); const mixed u=z-(mixed)cell;\n"
           <<" GLOBAL const mixed* RESTRICT a=(GLOBAL const mixed*)packed+12*cell;\n"
           <<" mixed d0=a[11]";
        for(int m=1;m<=order;m++)out<<",d"<<m<<"=0";
        out<<";\n";
        // d[m] is the coefficient of s^m in the Horner polynomial at u+s.
        for(int j=10;j>=0;j--) {
            const int highest=std::min(order,11-j);
            for(int m=highest;m>0;m--) {
                out<<" d"<<m<<"=";
                if(m!=11-j)out<<"d"<<m<<"*u+";
                out<<"d"<<m-1<<";\n";
            }
            out<<" d0=d0*u+a["<<j<<"];\n";
        }
        double scale=1/c.cutoff;
        for(int m=0;m<=order;m++) {
            if(m>0)scale*=m*(-2*n/(c.cutoff*c.cutoff));
            out<<" far["<<m<<"]=d"<<m<<"*(mixed)("<<scale<<");\n";
        }
        out<<"}\n";
    }
    return out.str();
}

inline std::string nearFarName(int order,bool hermite){
    const std::string d=std::to_string(order);
    return hermite?"hippoC5Values["+d+"]":"hippoC3Far"+d+"(r)";
}

inline std::string nearHelper(const Coefficients& c) {
    std::ostringstream out;out.imbue(std::locale::classic());out<<std::setprecision(17);
    out<<"// Coulomb scalar C"<<c.scalarSmoothness<<": six analytic radial derivatives.\n";
    for(int m=0;m<6;m++) {
        out<<"DEVICE inline mixed hippoC3Far"<<m<<"(real r) {\n const mixed x=(mixed)r/(mixed)("<<c.cutoff<<"); const mixed t=(mixed)2*x*x-(mixed)1;\n mixed b1=0,b2=0;\n";
        for(int j=(int)c.far[m].size()-1;j>=1;j--)out<<" {const mixed b=(mixed)2*t*b1-b2+(mixed)("<<c.far[m][j]<<");b2=b1;b1=b;}\n";
        out<<" return (mixed)("<<c.far[m][0]<<")+t*b1-b2;\n}\n";
    }
    return out.str();
}
inline std::string nearHeader(const std::string& input,const std::shared_ptr<Coefficients>& c){if(!c || c->nearMode=="table")return input;
    return (c->nearMode=="c5-hermite"?c5NearHelper(*c):nearHelper(*c))+input;}
inline std::string nearBlock(int first,int last,bool hermite) {
    static const int prefactors[6]={1,1,3,15,105,945};std::ostringstream out;
    if(hermite)out<<"mixed hippoC5Values["<<last+1<<"];\nhippoC5FarJets"<<last
                  <<"(r, espBn0123ScaleTable, hippoC5Values);\n";
    out<<"const mixed hippoC3InvR=(mixed)1/(mixed)r;\nconst mixed hippoC3InvR2=hippoC3InvR*hippoC3InvR;\nmixed hippoC3Power=hippoC3InvR;\n";
    for(int m=0;m<=last;m++){if(m>=first)out<<"mixed bn"<<m<<"=(mixed)"<<prefactors[m]<<"*hippoC3Power-"<<nearFarName(m,hermite)<<";\n";if(m<last)out<<"hippoC3Power*=hippoC3InvR2;\n";}return out.str();
}
inline std::string interactionSource(const std::string& input,const std::shared_ptr<Coefficients>& c){if(!c || c->nearMode=="table")return input;return replaceOne(input,R"C3OLD(#if HIPPO_ESP_PACKED_BN0123_TABLE
real espF0, espF1, espF2, espF3;
lookupEspScaleBn0123(r, espBn0123ScaleTable, &espF0, &espF1, &espF2, &espF3);
real bn0 = espF0*rInv;
real bn1 = espF1*rr3;
#else
real bn0 = lookupEspScale(r, espBn0EnergyTable)*rInv;
real bn1 = lookupEspScale(r, espBn1ScaleTable)*rr3;
#endif
// The ESP bn2-bn5 tables already include the Ewald recurrence prefactors,
// so they must be multiplied by plain 1/r^n rather than 3/r^5, 15/r^7, etc.
#if HIPPO_ESP_PACKED_BN0123_TABLE
real bn2 = espF2*invR5;
real bn3 = espF3*invR7;
#else
real bn2 = lookupEspScale(r, espBn2ScaleTable)*invR5;
real bn3 = lookupEspScale(r, espBn3ScaleTable)*invR7;
#endif
real bn4 = lookupEspScale(r, espBn4ScaleTable)*invR9;
real bn5 = lookupEspScale(r, espBn5ScaleTable)*invR11;)C3OLD",nearBlock(0,5,c->nearMode=="c5-hermite"));}
inline std::string fieldInteraction(const std::string& input,const std::shared_ptr<Coefficients>& c){if(!c || c->nearMode=="table")return input;
const bool hermite=c->nearMode=="c5-hermite";
if(input.find("lookupEspScaleBn123")!=std::string::npos)return replaceOne(input,R"C3OLD(#if HIPPO_ESP_PACKED_BN0123_TABLE
real espF1, espF2, espF3;
lookupEspScaleBn123(r, espBn0123ScaleTable, &espF1, &espF2, &espF3);
real bn1 = espF1*invR3;
real bn2 = espF2*invR5;
real bn3 = espF3*invR7;
#else
real bn1 = lookupEspScale(r, espBn1ScaleTable)*invR3;
real bn2 = lookupEspScale(r, espBn2ScaleTable)*invR5;
real bn3 = lookupEspScale(r, espBn3ScaleTable)*invR7;
#endif
#ifdef COMPUTING_EXCEPTIONS
real corr1 = lookupEspScale(r, espBn1CorrTable)*invR3;
real corr2 = lookupEspScale(r, espBn2CorrTable)*invR5;
real corr3 = lookupEspScale(r, espBn3CorrTable)*invR7;
#endif)C3OLD",nearBlock(1,3,hermite)+"#ifdef COMPUTING_EXCEPTIONS\nmixed corr1=-"+nearFarName(1,hermite)+";\nmixed corr2=-"+nearFarName(2,hermite)+";\nmixed corr3=-"+nearFarName(3,hermite)+";\n#endif\n");
if(input.find("lookupEspScaleBn12")!=std::string::npos)return replaceOne(input,R"C3OLD(#if HIPPO_ESP_PACKED_BN0123_TABLE
real espF1, espF2;
lookupEspScaleBn12(r, espBn0123ScaleTable, &espF1, &espF2);
real bn1 = espF1*invR3;
real bn2 = espF2*invR3*invR2;
#else
real bn1 = lookupEspScale(r, espBn1ScaleTable)*invR3;
real bn2 = lookupEspScale(r, espBn2ScaleTable)*invR3*invR2;
#endif
#ifdef COMPUTING_EXCEPTIONS
real corr1 = lookupEspScale(r, espBn1CorrTable)*invR3;
real corr2 = lookupEspScale(r, espBn2CorrTable)*invR3*invR2;
real scale3 = -corr1 - fdamp3*invR3;
real scale5 = corr2 + 3*fdamp5*invR3*invR2;
#else
real scale3 = -bn1 + (1-fdamp3)*invR3;
real scale5 = bn2 - 3*(1-fdamp5)*invR3*invR2;
#endif)C3OLD",nearBlock(1,2,hermite)+"#ifdef COMPUTING_EXCEPTIONS\nmixed corr1=-"+nearFarName(1,hermite)+";\nmixed corr2=-"+nearFarName(2,hermite)+";\nmixed scale3=-corr1-(mixed)fdamp3*hippoC3InvR*hippoC3InvR2;\nmixed scale5=corr2+(mixed)3*fdamp5*hippoC3InvR*hippoC3InvR2*hippoC3InvR2;\n#else\nmixed scale3=-bn1+((mixed)1-fdamp3)*hippoC3InvR*hippoC3InvR2;\nmixed scale5=bn2-(mixed)3*((mixed)1-fdamp5)*hippoC3InvR*hippoC3InvR2*hippoC3InvR2;\n#endif\n");
throw error("unknown field interaction template");}
inline std::string fieldSource(const std::string& input,const std::shared_ptr<Coefficients>& c){return nearHeader(input,c);}
inline std::string pmeSource(const std::string& input,const std::shared_ptr<Coefficients>& c){if(!c)return input;
    std::string text=replaceOne(input,"DEVICE inline real espHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {", "DEVICE inline real espHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {\n#ifdef HIPPO_C3_SUBCELLS\n    const real scaled=x*(real)HIPPO_C3_SUBCELLS;\n    const int bin=min(HIPPO_C3_SUBCELLS-1,(int)scaled);\n    offset=offset*HIPPO_C3_SUBCELLS+bin*order;\n    x=scaled-bin-(real)0.5;\n#elif defined(HIPPO_C3_CENTERED_HORNER)\n    x -= (real)0.5;\n#endif");
    return replaceOne(text,"const real t = (real) 2*x - (real) 1;","const real t = (real) 2*x*x - (real) 1; // HIPPO_C3_EVEN_SPLIT_CHEB");
}
inline std::string analyticEvidence(const Coefficients& c,bool mixed) {
    std::ostringstream out;out.imbue(std::locale::classic());out<<std::setprecision(17);
    out<<"{\"coefficient_id\":"<<quote(c.id)<<",\"coefficient_path\":"<<quote(c.path)<<",\"loaded_file_fingerprint\":"<<quote(c.fingerprint)
       <<",\"model\":\"hippo\",\"method\":\"ESP\",\"P_charge\":"<<c.P<<",\"P_disp\":7,\"precision\":\""<<(mixed?"mixed":"unsupported")<<"\",\"cutoff_nm\":"<<c.cutoff<<",\"c_s\":"<<c.cs<<",\"c_w\":"<<c.cw
       <<",\"reciprocal_q_cut\":"<<c.qCut<<",\"scalar_smoothness\":"<<c.scalarSmoothness<<",\"window_endpoint_order\":"<<c.windowEndpoint<<",\"taper\":0,\"subcells_per_unit\":"<<c.subcells<<",\"lane_coordinate\":\"N*dr-bin-0.5\",\"spread_order\":"<<c.order[0]<<",\"d1_order\":"<<c.order[1]<<",\"d2_order\":"<<c.order[2]<<",\"d3_order\":"<<c.order[3]
       <<",\"electrostatic_grid\":["<<c.grid<<','<<c.grid<<','<<c.grid<<"],\"dispersion_grid\":["<<c.grid<<','<<c.grid<<','<<c.grid<<"],\"far_radial_orders\":[";
    for(int m=0;m<6;m++){if(m)out<<',';out<<c.far[m].size();}
    out<<"],\"cutoff_radial_bn\":[";
    static const int bare[6]={1,1,3,15,105,945};for(int m=0;m<6;m++){if(m)out<<',';out<<bare[m]/std::pow(c.cutoff,2*m+1)-farAt(c,m,c.cutoff);}
    out<<"],\"split_order\":"<<c.split.size()<<",\"dispersion_policy\":\"frozen_plain_P7_same_fixed_grid\",\"near_mode\":\"same_scalar_analytic_mixed_chebyshev\",\"legacy_near_tables_unused\":true,\"fourier_policy\":\"bandlimited_at_independent_reciprocal_q_cut_over_rc\"";
    if(c.windowEndpoint==2)out<<",\"window_family\":\"article_B2\",\"paper_b2_diagnostic\":true";
    out<<"}";return out.str();
}

inline std::string evidence(const Coefficients& c,bool mixed) {
    const bool table=c.nearMode=="table";
    const bool hermite=c.nearMode=="c5-hermite";
    std::string text=analyticEvidence(c,mixed);
    text=replaceOne(text,"\"near_mode\":\"same_scalar_analytic_mixed_chebyshev\"","\"near_mode\":"+quote(c.nearMode));
    text=replaceOne(text,"\"legacy_near_tables_unused\":true",std::string("\"legacy_near_tables_unused\":")+(table?"false":"true"));
    if(text.empty()||text.back()!='}')throw error("invalid base C3 evidence");text.pop_back();
    std::ostringstream out;out<<text<<",\"near_evaluation\":"<<quote(hermite?"same_scalar_c5_hermite11_fp64":(table?"native_linear_scaled_c3_tables":"same_scalar_analytic_mixed_chebyshev"))
        <<",\"near_table_points\":"<<c.tablePoints<<",\"legacy_q0_table_coefficients_used\":false,\"native_lookup_kernels_used\":"<<((table||hermite)?"true":"false")
        <<",\"near_table_origin\":"<<quote(hermite?"regenerated_same_retained_c5_h":(table?"regenerated_same_retained_c3_h":"analytic_same_retained_c5_h"))
        <<",\"direct_tables_fingerprint\":"<<quote(c.directTablesFingerprint)
        <<",\"correction_tables_fingerprint\":"<<quote(c.correctionTablesFingerprint)
        <<",\"packed_bn0123_fingerprint\":"<<quote(c.packedBn0123Fingerprint)<<"}";return out.str();
}

} // namespace hippoC3
#endif

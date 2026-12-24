// Explicit Coulomb scalar/window C3 coefficients and portable runtime assembly.
// The selected near path interpolates independent FP32 radial tables linearly;
// it is not a globally C3 energy/force evaluator. No HIPPO class ABI changes.
#ifndef OPENMM_HIPPO_C3_COEFFICIENTS_H_
#define OPENMM_HIPPO_C3_COEFFICIENTS_H_
#include "HippoC3Mesh.h"
#include <array>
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
    double reciprocalCut = 0;
    std::string nearMode="analytic", directTablesFingerprint="unused", correctionTablesFingerprint="unused", packedBn0123Fingerprint="unused";
    int tablePoints=0;
    int P, grid, order[4];
    int subcells=1, smoothness=3;
    bool automatic=false, tighterSplit=false;
    Mesh mesh;
    double cs, cw, cutoff, psi0, c0, dipole, quadrupole, plasma;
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
    const std::set<std::string> arrayKeys={"spread","d1","d2","d3","far_h_cheb","far_r0_cheb","far_r1_cheb","far_r2_cheb","far_r3_cheb","far_r4_cheb","far_r5_cheb","split_cheb","inv_moduli21","inv_moduli42","inv_moduli81","inv_moduli90","inv_moduli96","inv_moduli162","inv_moduli180","inv_moduli360"};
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
    for (const auto& key : arrayKeys)
        if (key.compare(0, 10, "inv_moduli") != 0 && !arrays.count(key))
            throw error("missing array "+key);
    std::shared_ptr<Coefficients> c(new Coefficients());c->id=id;c->path=path;c->fingerprint=fingerprint.str();c->grid=0;
    c->subcells=scalars.count("subcells")?integer(scalars["subcells"],"subcells",1,256):1;
    if(c->subcells&(c->subcells-1))throw error("subcells must be a power of two");
    c->P=integer(scalars["P"],"P",5,7);c->cs=scalars["c_s"];c->cw=scalars["c_w"];c->cutoff=scalars["cutoff_nm"];
    if(scalars["scalar_smoothness"]!=3||scalars["window_endpoint_order"]!=3)throw error("requires explicit scalar C3 and window C3");
    const bool quartic = c->P == 5;
    const double expectedWindowBandwidth = quartic ? 12.432 : 14.471;
    c->reciprocalCut = scalars.count("reciprocal_q_cut") ? scalars["reciprocal_q_cut"] : c->cs;
    const bool standard = c->id == "HIPPO-C3-PME-Coulomb-v1";
    const bool supported = standard ? (quartic && std::abs(c->cs-12.021) < 1e-12 &&
            std::abs(c->cw-12.432) < 1e-12 && std::abs(c->reciprocalCut-16) < 1e-12) :
            (std::abs(c->cs-14.471) <= 1e-12 && std::abs(c->cw-expectedWindowBandwidth) <= 1e-12 &&
             std::abs(c->reciprocalCut-(quartic ? 18.0 : c->cs)) <= 1e-12);
    if (!supported || std::abs(c->cutoff-.7)>1e-12)
        throw error("bandwidth, reciprocal cutoff or real-space cutoff differs from the supported profile");
    const char* names[4]={"spread","d1","d2","d3"};const char* orders[4]={"spread_order","d1_order","d2_order","d3_order"};
    for(int level=0;level<4;level++) {
        c->order[level]=integer(scalars[orders[level]],orders[level],1,64);
        int n=c->order[level];
        if (c->subcells>1 && n != (quartic ? 5 : 8)-level)
            throw error("unexpected subcell polynomial degree");
        const int lanes=c->P*c->subcells;
        const std::vector<double>& a=arrays[names[level]];if((int)a.size()!=lanes*n)throw error("lane coefficient length mismatch");
        if(level&&n!=std::max(1,c->order[level-1]-1))throw error("derivative order mismatch");
        c->spread[level].resize(a.size());
        for(int lane=0;lane<lanes;lane++)for(int j=0;j<n;j++) {
            c->spread[level][lane*n+j]=(float)a[(n-1-j)*lanes+lane];
            if(!std::isfinite(c->spread[level][lane*n+j]))
                throw error(std::string("window coefficient exceeds FP32 range: ")+names[level]);
        }
        if(level) {
            int oldOrder=c->order[level-1];
            for(int lane=0;lane<lanes;lane++)for(int j=0;j<n;j++) {
                // Round each multiplication to stored FP32, including the local coordinate scale.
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
    for(int n:{21,42,81,90,96,162,180,360}) {std::ostringstream key;key<<"inv_moduli"<<n;if(!arrays.count(key.str()))continue;c->inv[n]=arrays[key.str()];if((int)c->inv[n].size()!=n)throw error("inverse modulus size mismatch");for(double v:c->inv[n])if(v<0)throw error("negative inverse modulus");}
    if (!quartic && (!c->inv.count(21) || !c->inv.count(42) || !c->inv.count(81)))
        throw error("legacy coefficient file is missing its inverse modulus tables");
    c->psi0=scalars["psi0"];c->c0=scalars["c0"];c->dipole=scalars["dipole_far_field_A0"];c->quadrupole=scalars["quadrupole_far_field_B0"];c->plasma=scalars["plasma_energy_factor"];
    if(c->c0<=0)throw error("nonpositive c0");return c;
}

// Stored float buffers use canonical little-endian IEEE754 bytes in their FNV evidence.
inline void tableHashFloat(std::uint64_t& hash,float value) {
    std::uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));
    for(int b=0;b<4;b++){hash^=(bits>>(8*b))&255;hash*=1099511628211ULL;}
}
inline std::string tableHashString(std::uint64_t hash) {
    std::ostringstream out;out<<"fnv1a64:"<<std::hex<<std::setw(16)<<std::setfill('0')<<hash;return out.str();
}
inline void buildNativeTables(Coefficients& c,int points,std::vector<float> direct[6],std::vector<float> correction[6]) {
    if(points!=4096)throw error("native C3 configuration requires 4096 table points");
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
inline bool quarticGrid(int grid) {
    return grid == 48 || grid == 96 || grid == 90 || grid == 180 || grid == 360;
}

// Each P5 profile carries the quartic arrays and its own Fourier compensation.
inline void validateRuntimeShape(const Coefficients& c) {
    const bool legacy=c.P==7 && c.grid==42 && c.subcells==1;
    const bool selected=c.P==6 && (c.grid==42 || c.grid==81) && c.subcells==256 &&
            c.order[0]==8 && c.order[1]==7 && c.order[2]==6 && c.order[3]==5;
    const bool quartic = c.P == 5 && quarticGrid(c.grid) && c.subcells == 256 &&
            c.order[0] == 5 && c.order[1] == 4 && c.order[2] == 3 && c.order[3] == 2 &&
            c.inv.size() == 1;
    if (!legacy && !selected && !quartic)
        throw error("unsupported Coulomb support, grid or subcell polynomial shape");
    if(c.inv.find(c.grid)==c.inv.end())throw error("selected mesh has no stored inverse moduli");
}
// Environment controls are process-wide and sampled only at Context creation.
// Keep unsupported combinations explicit while retaining the reusable math helpers.
inline std::shared_ptr<Coefficients> configure(const void* key, int P, double cutoff,
        bool periodic, bool esp, bool mixed, bool singleContext, double tolerance) {
    const char* path=std::getenv("OPENMM_HIPPO_C3_COEFFICIENTS");
    const char* grid=std::getenv("OPENMM_HIPPO_C3_GRID");
    const char* mode=std::getenv("OPENMM_HIPPO_C3_NEAR_MODE");
    if (path==NULL && grid==NULL && mode==NULL) {
        release(key);
        return std::shared_ptr<Coefficients>();
    }
    if (path==NULL || grid==NULL || mode==NULL || !*path)
        throw error("COEFFICIENTS, GRID and NEAR_MODE must be specified together");
    const std::string gridName(grid);
    const bool automatic = gridName == "auto";
    if (!periodic || !esp || !mixed || !singleContext || !std::isfinite(cutoff) || cutoff <= 0 ||
            !std::isfinite(tolerance) || tolerance < 5e-7 || tolerance > 0.1)
        throw error("requires periodic single-device CUDA ESP, mixed precision and a valid cutoff and tolerance");
    if (!automatic && (std::abs(cutoff-.7)>1e-12 || std::abs(tolerance-1e-5)>1e-15))
        throw error("requires periodic single-device CUDA ESP, mixed precision, cutoff 0.7 nm and tolerance 1e-5");
    if ((!automatic && gridName != "48" && gridName != "96" && gridName != "42" && gridName != "81" && gridName != "90" &&
            gridName != "180" && gridName != "360") || std::string(mode) != "table")
        throw error("unsupported fixed Coulomb mesh or near evaluation mode");
    const char* tightPath = std::getenv("OPENMM_HIPPO_C3_TIGHT_COEFFICIENTS");
    const bool tighterSplit = automatic && tolerance < 1e-5 && tightPath != nullptr && *tightPath != '\0';
    auto c=load(tighterSplit ? tightPath : path);
    c->tighterSplit = tighterSplit;
    if (c->P!=P) throw error("coefficient order disagrees with setESPParameters()");
    if (automatic && (P != 5 || c->inv.size() != 1))
        throw error("automatic meshes require a P5 Coulomb profile");
    c->automatic = automatic;
    c->grid = automatic ? c->inv.begin()->first : std::stoi(gridName);
    if (c->id == "HIPPO-C3-PME-Coulomb-v1") {
        const auto full = c->inv.find(96);
        if ((c->grid != 48 && c->grid != 96) || full == c->inv.end() || c->inv.size() != 1)
            throw error("PME accuracy requires the matching Coulomb mesh and compensation");
        if (c->grid == 48) {
            std::vector<double> sampled(48);
            for (int i = 0; i < 48; i++)
                sampled[i] = full->second[2*i];
            c->inv.clear();
            c->inv.emplace(48, std::move(sampled));
        }
    }
    validateRuntimeShape(*c);
    if (automatic && cutoff != c->cutoff) {
        const double ratio = c->cutoff/cutoff;
        for (int m = 0; m < 6; m++)
            for (double& value : c->far[m])
                value *= std::pow(ratio, 2*m+1);
        c->cutoff = cutoff;
    }
    c->mesh.fft.fill(c->grid);
    c->nearMode="table";
    {std::lock_guard<std::mutex> lock(registryMutex()); registry()[key]=c;}
    return c;
}
inline void setMesh(Coefficients& c, const Mesh& mesh) {
    c.mesh = mesh;
    c.inv.clear();
    for (int n : mesh.fft) {
        if (!c.inv.count(n)) {
            auto values = fittedInverseModuli(n, c.P, c.subcells, c.order[0], c.spread[0]);
            c.inv[n].assign(values.begin(), values.end());
        }
    }
}
inline void validateMeshes(const Coefficients& c, const std::array<int,3>& charge,
        const std::array<int,3>& dispersion, int dispersionGrid=0) {
    const int nd=dispersionGrid==0?c.grid:dispersionGrid;
    if ((charge!=std::array<int,3>{{0,0,0}} && charge!=std::array<int,3>{{c.grid,c.grid,c.grid}}) ||
        (dispersion!=std::array<int,3>{{0,0,0}} && dispersion!=std::array<int,3>{{nd,nd,nd}}))
        throw error("explicit ESP mesh parameters must agree with the selected Coulomb and dispersion meshes");
}
// If the box is larger than the one a fixed mesh was made for, the forces are less accurate, and nothing else would report it.
// Width-five windows may have a mesh that is up to 10% coarser than the automatic one.  This doubles the error at most.  The other
// windows have no automatic mesh.  Theirs must hold nearly all modes up to the reciprocal cutoff.
inline void validateFixedMeshes(const Coefficients& c, int dispersionGrid, const std::array<double,3>& lengths, double tolerance, bool high) {
    const auto charge = meshTargets(lengths, c.cutoff, tolerance, high, false, {{0, 0, 0}}, c.reciprocalCut);
    const auto dispersion = meshTargets(lengths, c.cutoff, tolerance, high, true, {{0, 0, 0}});
    for (int i = 0; i < 3; i++) {
        const double retained = lengths[i]*c.reciprocalCut/(std::acos(-1.0)*c.cutoff);
        const bool valid = (c.P == 5 ? c.grid >= 0.9*charge[i] && dispersionGrid >= 0.9*dispersion[i] : c.grid >= 0.95*retained);
        if (!valid) {
            std::ostringstream message;
            message.imbue(std::locale::classic());
            message << "the fixed meshes (" << c.grid << " points for the charges, " << dispersionGrid << " for dispersion) are too coarse for a box vector of "
                    << lengths[i] << " nm. Use the automatic mesh or a preset for a larger box";
            throw error(message.str());
        }
    }
}
inline void apply(const Coefficients& c,hippopswf::EspCoefficients& e) {
    e.c_s=c.cs;e.c_w=c.cw;e.c=c.cs;e.P=c.P;e.window_taper=0;e.psi0=c.psi0;e.c0=c.c0;e.dipole_far_field_A0=c.dipole;e.quadrupole_far_field_B0=c.quadrupole;e.plasma_energy_factor=c.plasma;
    e.spread_poly_order=c.order[0];e.spread_der_poly_order=c.order[1];e.spread_der2_poly_order=c.order[2];e.spread_der3_poly_order=c.order[3];
    e.spread_coeffs=c.spread[0];e.spread_der_coeffs=c.spread[1];e.spread_der2_coeffs=c.spread[2];e.spread_der3_coeffs=c.spread[3];e.split_fourier_cheb_order=c.split.size();e.split_fourier_cheb_coeffs=c.split;
}
template<class T>inline std::vector<T> inverseModuli(const Coefficients& c,int n) {
    auto it=c.inv.find(n);
    if(it==c.inv.end())throw error("fixed mesh has no fitted-window inverse moduli");
    std::vector<T> values(it->second.begin(),it->second.end());
    for(T value:values)if(!std::isfinite(value))throw error("inverse modulus exceeds storage precision");
    return values;
}
inline std::string replaceOne(std::string text,const std::string& old,const std::string& replacement) {
    size_t i=text.find(old);if(i==std::string::npos||text.find(old,i+old.size())!=std::string::npos)throw error("kernel source does not match reviewed splice");text.replace(i,old.size(),replacement);return text;
}
inline std::string nearHelper(const Coefficients& c) {
    std::ostringstream out;out.imbue(std::locale::classic());out<<std::setprecision(17);
    out<<"// Coulomb scalar C3: analytic radial far derivatives from one h polynomial.\n";
    for(int m=0;m<6;m++) {
        out<<"DEVICE inline mixed hippoC3Far"<<m<<"(real r) {\n const mixed x=(mixed)r/(mixed)("<<c.cutoff<<"); const mixed t=(mixed)2*x*x-(mixed)1;\n mixed b1=0,b2=0;\n";
        for(int j=(int)c.far[m].size()-1;j>=1;j--)out<<" {const mixed b=(mixed)2*t*b1-b2+(mixed)("<<c.far[m][j]<<");b2=b1;b1=b;}\n";
        out<<" return (mixed)("<<c.far[m][0]<<")+t*b1-b2;\n}\n";
    }
    return out.str();
}
inline std::string nearHeader(const std::string& input,const std::shared_ptr<Coefficients>& c){return c && c->nearMode=="analytic"?nearHelper(*c)+input:input;}
inline std::string nearBlock(int first,int last) {
    static const int prefactors[6]={1,1,3,15,105,945};std::ostringstream out;
    out<<"const mixed hippoC3InvR=(mixed)1/(mixed)r;\nconst mixed hippoC3InvR2=hippoC3InvR*hippoC3InvR;\nmixed hippoC3Power=hippoC3InvR;\n";
    for(int m=0;m<=last;m++){if(m>=first)out<<"mixed bn"<<m<<"=(mixed)"<<prefactors[m]<<"*hippoC3Power-hippoC3Far"<<m<<"(r);\n";if(m<last)out<<"hippoC3Power*=hippoC3InvR2;\n";}return out.str();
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
real bn5 = lookupEspScale(r, espBn5ScaleTable)*invR11;)C3OLD",nearBlock(0,5));}
inline std::string fieldInteraction(const std::string& input,const std::shared_ptr<Coefficients>& c){if(!c || c->nearMode=="table")return input;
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
#endif)C3OLD",nearBlock(1,3)+"#ifdef COMPUTING_EXCEPTIONS\nmixed corr1=-hippoC3Far1(r);\nmixed corr2=-hippoC3Far2(r);\nmixed corr3=-hippoC3Far3(r);\n#endif\n");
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
#endif)C3OLD",nearBlock(1,2)+"#ifdef COMPUTING_EXCEPTIONS\nmixed corr1=-hippoC3Far1(r);\nmixed corr2=-hippoC3Far2(r);\nmixed scale3=-corr1-(mixed)fdamp3*hippoC3InvR*hippoC3InvR2;\nmixed scale5=corr2+(mixed)3*fdamp5*hippoC3InvR*hippoC3InvR2*hippoC3InvR2;\n#else\nmixed scale3=-bn1+((mixed)1-fdamp3)*hippoC3InvR*hippoC3InvR2;\nmixed scale5=bn2-(mixed)3*((mixed)1-fdamp5)*hippoC3InvR*hippoC3InvR2*hippoC3InvR2;\n#endif\n");
throw error("unknown field interaction template");}
inline std::string fieldSource(const std::string& input,const std::shared_ptr<Coefficients>& c){return nearHeader(input,c);}
inline std::string pmeSource(const std::string& input,const std::shared_ptr<Coefficients>& c){if(!c)return input;
    std::string text=replaceOne(input,"DEVICE inline real espHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {", "DEVICE inline real espHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {\n#ifdef HIPPO_C3_CENTERED_HORNER\n    x -= (real)0.5;\n#endif");
    if(c->subcells>1)
        text=replaceOne(text,"#ifdef HIPPO_C3_CENTERED_HORNER\n    x -= (real)0.5;\n#endif",
            "#ifdef HIPPO_C3_SUBCELLS\n    const real scaled=x*(real)HIPPO_C3_SUBCELLS;\n    const int bin=min(HIPPO_C3_SUBCELLS-1,(int)scaled);\n    offset=offset*HIPPO_C3_SUBCELLS+bin*order;\n    x=scaled-bin-(real)0.5;\n#elif defined(HIPPO_C3_CENTERED_HORNER)\n    x -= (real)0.5;\n#endif");
    return replaceOne(text,"const real t = (real) 2*x - (real) 1;","const real t = (real) 2*x*x - (real) 1; // HIPPO_C3_EVEN_SPLIT_CHEB");
}
inline std::string analyticEvidence(const Coefficients& c,const std::string& precision) {
    std::ostringstream out;out.imbue(std::locale::classic());out<<std::setprecision(17);
    out<<"{\"coefficient_id\":"<<quote(c.id)<<",\"coefficient_path\":"<<quote(c.path)<<",\"loaded_file_fingerprint\":"<<quote(c.fingerprint)
       <<",\"model\":\"hippo\",\"method\":\"ESP\",\"P_charge\":"<<c.P<<",\"P_disp\":7,\"precision\":\""<<precision<<"\",\"cutoff_nm\":"<<c.cutoff<<",\"c_s\":"<<c.cs<<",\"c_w\":"<<c.cw
       <<",\"reciprocal_q_cut\":"<<c.reciprocalCut<<",\"scalar_smoothness\":"<<c.smoothness<<",\"window_endpoint_order\":"<<c.smoothness<<",\"taper\":0,\"lane_coordinate\":\"dr-0.5\",\"spread_order\":"<<c.order[0]<<",\"d1_order\":"<<c.order[1]<<",\"d2_order\":"<<c.order[2]<<",\"d3_order\":"<<c.order[3]
       <<",\"electrostatic_grid\":["<<c.grid<<','<<c.grid<<','<<c.grid<<"],\"dispersion_grid\":["<<c.grid<<','<<c.grid<<','<<c.grid<<"],\"far_radial_orders\":[";
    for(int m=0;m<6;m++){if(m)out<<',';out<<c.far[m].size();}
    out<<"],\"cutoff_radial_bn\":[";
    static const int bare[6]={1,1,3,15,105,945};for(int m=0;m<6;m++){if(m)out<<',';out<<bare[m]/std::pow(c.cutoff,2*m+1)-farAt(c,m,c.cutoff);}
    out<<"],\"split_order\":"<<c.split.size()<<",\"dispersion_policy\":\"plain_P7_same_fixed_grid\",\"near_mode\":\"same_scalar_analytic_mixed_chebyshev\",\"legacy_near_tables_unused\":true,\"fourier_policy\":\""<<(c.P==5 ? "bandlimited_at_independent_reciprocal_q_cut_over_rc" : "bandlimited_at_c_s_over_rc")<<"\"}";return out.str();
}

inline std::string evidence(const Coefficients& c,const std::string& precision) {
    const bool table=c.nearMode=="table";
    std::string text=analyticEvidence(c,precision);
    if (c.automatic) {
        const auto fixed = axes(std::array<int, 3>{{c.grid, c.grid, c.grid}});
        text = replaceOne(text, "\"electrostatic_grid\":"+fixed, "\"electrostatic_grid\":"+axes(c.mesh.fft)+
                ",\"electrostatic_grid_target\":"+axes(c.mesh.target));
    }
    if(c.subcells>1) {
        text=replaceOne(text,"\"lane_coordinate\":\"dr-0.5\"","\"lane_coordinate\":\"N*dr-bin-0.5\"");
        text=replaceOne(text,"\"taper\":0","\"taper\":0,\"subcells_per_unit\":"+std::to_string(c.subcells));
    }
    text=replaceOne(text,"\"near_mode\":\"same_scalar_analytic_mixed_chebyshev\"","\"near_mode\":"+quote(c.nearMode));
    text=replaceOne(text,"\"legacy_near_tables_unused\":true",std::string("\"legacy_near_tables_unused\":")+(table?"false":"true"));
    if(text.empty()||text.back()!='}')throw error("invalid base C3 evidence");text.pop_back();
    std::ostringstream out;out<<text<<",\"near_evaluation\":"<<quote(table?"native_linear_scaled_c3_tables":"same_scalar_analytic_mixed_chebyshev")
        <<",\"near_table_points\":"<<c.tablePoints<<",\"legacy_q0_table_coefficients_used\":false,\"native_lookup_kernels_used\":"<<(table?"true":"false")
        <<",\"near_table_origin\":"<<quote(table?"regenerated_same_retained_c3_h":"analytic_same_retained_c3_h")
        <<",\"direct_tables_fingerprint\":"<<quote(c.directTablesFingerprint)
        <<",\"correction_tables_fingerprint\":"<<quote(c.correctionTablesFingerprint)
        <<",\"packed_bn0123_fingerprint\":"<<quote(c.packedBn0123Fingerprint)<<"}";return out.str();
}

} // namespace hippoC3
#endif

// CPU checks and actual runtime-source emitter. No OpenMM Context is created.
#include "HippoD6C3Coefficients.h"
#include <cassert>
#include <functional>
#include <iostream>
using namespace std;
static string read(const string& path) {
    ifstream input(path.c_str(), ios::binary);
    if (!input) throw runtime_error("Cannot read "+path);
    ostringstream contents; contents << input.rdbuf(); return contents.str();
}
static void rejected(const function<void()>& operation) {
    bool threw=false; try {operation();} catch (const runtime_error&) {threw=true;} assert(threw);
}
static string helper(const string& source, const string& signature) {
    const size_t start=source.find(signature);
    if (start==string::npos) throw runtime_error("Missing helper: "+signature);
    const size_t body=source.find('{',start);
    int depth=1; size_t end=body+1;
    while (end<source.size() && depth) {
        if (source[end]=='{') ++depth;
        if (source[end]=='}') --depth;
        ++end;
    }
    if (depth) throw runtime_error("Unbalanced helper source");
    return source.substr(start,end-start)+"\n";
}
int main(int argc, char** argv) try {
    if (argc==3 && string(argv[1])=="--load-coulomb") {const auto c=hippoC3::load(argv[2]); hippoC3::inverseModuli<float>(*c,42); return 0;}
    if (argc==3 && string(argv[1])=="--load-dispersion") {hippoD6C3::load(argv[2]); return 0;}
#ifndef HIPPO_C3_REFERENCE
    if (argc == 3 && string(argv[1]) == "--emit-standard-dispersion") {
        const auto d = hippoD6C3::load(argv[2]);
        d->evaluator = "global";
        assert(hippoD6C3::scalarKernel(*d, true) == hippoD6C3::scalarKernel(*d));
        d->evaluator = "hermite";
        cout << hippoD6C3::scalarKernel(*d, true);
        return 0;
    }
#endif
    assert(argc==5);
    const auto c=hippoC3::load(argv[1]); const auto d=hippoD6C3::load(argv[2]);
    c->grid=42; c->nearMode="table"; d->evaluator="hermite";
    assert(c->P==7 && d->P==5 && d->intervals==4096 && d->nodes==4096);
    assert(c->cs==14.471 && c->cw==14.471 && d->cs==14.471);
    vector<float> direct[6],correction[6]; hippoC3::buildNativeTables(*c,4096,direct,correction);
    assert(direct[0].size()==4100 && direct[0][0]==1 && correction[0][0]==0);
    assert(hippoD6C3::nearPayload(*d)==d->hermite);
    assert(hippoD6C3::inverseModuli<float>(*d,42)==d->inv);
    assert(hippoC3::inverseModuli<float>(*c,42).size()==42);
    rejected([&]{hippoD6C3::inverseModuli<float>(*d,81);});
    hippopswf::EspCoefficients charge,dispersion;
    hippoC3::apply(*c,charge); hippoD6C3::apply(*d,dispersion);
    assert(charge.P==7 && dispersion.P==5 && charge.window_taper==0 && dispersion.window_taper==0);
    assert(charge.spread_coeffs==c->spread[0] && dispersion.spread_coeffs==d->spread);
    assert(charge.spread_der3_coeffs==c->spread[3] && dispersion.spread_der_coeffs==d->d1);
    assert(charge.split_fourier_cheb_coeffs==c->split);
    const string shaders=argv[3];
    const string header=read(shaders+"/hippoInteractionHeader.cc"),interaction=read(shaders+"/hippoInteraction.cc");
    const string fixed=read(shaders+"/hippoFixedField.cc"),mutual=read(shaders+"/hippoMutualField.cc");
    const string field=read(shaders+"/hippoComputeField.cc"),pme=read(shaders+"/hippoPme.cc"),dispersionMesh=read(shaders+"/espDispersion.cc");
    const shared_ptr<hippoC3::Coefficients> noCharge; const shared_ptr<hippoD6C3::Coefficients> noDispersion;
    // Disabling the candidate restores every input byte in every adapter.
    assert(hippoC3::nearHeader(header,noCharge)==header);
    assert(hippoC3::interactionSource(interaction,noCharge)==interaction);
    assert(hippoC3::fieldInteraction(fixed,noCharge)==fixed && hippoC3::fieldInteraction(mutual,noCharge)==mutual);
    assert(hippoC3::fieldSource(field,noCharge)==field && hippoC3::pmeSource(pme,noCharge)==pme);
    assert(hippoD6C3::nearHeader(header,noDispersion)==header && hippoD6C3::dispersionSource(dispersionMesh,noDispersion)==dispersionMesh);
    // The selected Coulomb path consumes the existing native linear lookup.
    assert(hippoC3::nearHeader(header,c)==header && hippoC3::interactionSource(interaction,c)==interaction);
    assert(hippoC3::fieldInteraction(fixed,c)==fixed && hippoC3::fieldInteraction(mutual,c)==mutual);
    assert(hippoC3::fieldSource(field,c)==field);
    const string activeHeader=hippoD6C3::nearHeader(header,d),activePme=hippoC3::pmeSource(pme,c);
    const string activeDispersion=hippoD6C3::dispersionSource(dispersionMesh,d);
    assert(activeHeader!=header && activePme!=pme && activeDispersion!=dispersionMesh);
    assert(activeHeader.find("HIPPO_D6_C3_FP64_SAME_SCALAR_DERIVATIVE")!=string::npos);
    assert(activePme.find("HIPPO_C3_EVEN_SPLIT_CHEB")!=string::npos);
    assert(activeDispersion.find("GLOBAL const double* RESTRICT table, double invDk,")!=string::npos);
    rejected([&]{hippoC3::pmeSource("changed upstream",c);});
    rejected([&]{hippoD6C3::dispersionSource("changed upstream",d);});
    const double reciprocal[3][3]={{1/6.08,0,0},{0,1/6.08,0},{0,0,1/6.08}};
    hippoD6C3::validateCoverage(*d,reciprocal,42,42,42);
    const double small[3][3]={{1,0,0},{0,1,0},{0,0,1}};
    rejected([&]{hippoD6C3::validateCoverage(*d,small,42,42,42);});
#ifndef HIPPO_C3_REFERENCE
    int key;
    auto configure=[&](int order=7,bool periodic=true,bool esp=true,bool mixed=true,
                      bool oneContext=true,double cutoff=.7,double tolerance=1e-5) {
        return hippoC3::configure(&key,order,cutoff,periodic,esp,mixed,oneContext,tolerance);
    };
    assert(!configure() && !hippoD6C3::configure(&key,noCharge));
    setenv("OPENMM_HIPPO_C3_NEAR_MODE","table",1); rejected([&]{configure();});
    unsetenv("OPENMM_HIPPO_C3_NEAR_MODE");
    setenv("OPENMM_HIPPO_C3_COEFFICIENTS",argv[1],1); rejected([&]{configure();});
    setenv("OPENMM_HIPPO_C3_GRID","42",1); setenv("OPENMM_HIPPO_C3_NEAR_MODE","table",1);
    setenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS",argv[2],1); setenv("OPENMM_HIPPO_D6_C3_EVALUATOR","hermite",1);
    const auto configured=configure(); assert(hippoC3::get(&key)==configured);
    assert(hippoD6C3::configure(&key,configured)->P==5);
    hippoC3::validateMeshes(*configured,{42,42,42},{0,0,0});
    rejected([&]{hippoC3::validateMeshes(*configured,{81,81,81},{42,42,42});});
    rejected([&]{hippoC3::validateMeshes(*configured,{42,42,42},{42,42,43});});
    unsetenv("OPENMM_HIPPO_D6_C3_EVALUATOR");
    rejected([&]{hippoD6C3::configure(&key,configured);});
    unsetenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS");
    rejected([&]{hippoD6C3::configure(&key,configured);});
    setenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS",argv[2],1);
    setenv("OPENMM_HIPPO_D6_C3_EVALUATOR","hermite",1);
    rejected([&]{configure(6);}); rejected([&]{configure(7,false);});
    rejected([&]{configure(7,true,false);}); rejected([&]{configure(7,true,true,false);});
    rejected([&]{configure(7,true,true,true,false);});
    rejected([&]{configure(7,true,true,true,true,.8);});
    rejected([&]{configure(7,true,true,true,true,.7,1e-4);});
    rejected([&]{configure(7,true,true,true,true,std::numeric_limits<double>::quiet_NaN());});
    rejected([&]{configure(7,true,true,true,true,.7,std::numeric_limits<double>::quiet_NaN());});
    const double nonfinite[3][3]={{std::numeric_limits<double>::quiet_NaN(),0,0},{0,1,0},{0,0,1}};
    rejected([&]{hippoD6C3::validateCoverage(*d,nonfinite,42,42,42);});
    setenv("OPENMM_HIPPO_C3_GRID","81",1); rejected([&]{configure();});
    setenv("OPENMM_HIPPO_C3_GRID","42",1);
    setenv("OPENMM_HIPPO_C3_NEAR_MODE","analytic",1); rejected([&]{configure();});
    setenv("OPENMM_HIPPO_C3_NEAR_MODE","table",1);
    setenv("OPENMM_HIPPO_D6_C3_EVALUATOR","global",1);
    rejected([&]{hippoD6C3::configure(&key,configured);});
    for(const char* name:{"OPENMM_HIPPO_C3_COEFFICIENTS","OPENMM_HIPPO_C3_GRID","OPENMM_HIPPO_C3_NEAR_MODE",
                         "OPENMM_HIPPO_D6_C3_COEFFICIENTS","OPENMM_HIPPO_D6_C3_EVALUATOR"}) unsetenv(name);
    assert(!configure() && !hippoC3::get(&key));
    assert(!hippoD6C3::configure(&key,noCharge) && !hippoD6C3::get(&key));
#endif
    const string output=argv[4];
    ofstream(output+"/hippoInteractionHeader.cc")<<activeHeader;
    ofstream(output+"/hippoPme.cc")<<activePme; ofstream(output+"/espDispersion.cc")<<activeDispersion;
    ofstream helpers(output+"/emitted_helpers.h");
    helpers<<helper(activeHeader,"DEVICE real lookupEspScale(")
           <<helper(activeHeader,"DEVICE void lookupEspScaleBn0123(")
           <<helper(activeHeader,"DEVICE void lookupEspDispersionS6(")
           <<helper(activePme,"DEVICE inline real espHorner(")
           <<helper(activeDispersion,"DEVICE inline real espDispHorner(");
    cout<<"{\"coulomb_file\":"<<hippoC3::quote(c->fingerprint)
        <<",\"dispersion_file\":"<<hippoD6C3::quote(d->fingerprint)
        <<",\"direct\":"<<hippoC3::quote(c->directTablesFingerprint)
        <<",\"correction\":"<<hippoC3::quote(c->correctionTablesFingerprint)
        <<",\"packed_bn0123\":"<<hippoC3::quote(c->packedBn0123Fingerprint)
        <<",\"near\":"<<hippoD6C3::quote(hippoD6C3::bufferFingerprint(hippoD6C3::nearPayload(*d)))
        <<",\"spread\":"<<hippoD6C3::quote(hippoD6C3::bufferFingerprint(d->spread))
        <<",\"d1\":"<<hippoD6C3::quote(hippoD6C3::bufferFingerprint(d->d1))
        <<",\"inverse_moduli\":"<<hippoD6C3::quote(hippoD6C3::bufferFingerprint(d->inv))
        <<",\"fourier\":"<<hippoD6C3::quote(hippoD6C3::bufferFingerprint(d->fourier))
        <<",\"self\":"<<hippoD6C3::quote(hippoD6C3::scalarFingerprint(d->self))
        <<",\"zero\":"<<hippoD6C3::quote(hippoD6C3::scalarFingerprint(d->zero))<<"}\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}

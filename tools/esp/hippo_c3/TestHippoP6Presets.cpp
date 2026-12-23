// Selected H7/P6 and independent S6 profiles; CPU only.
#include "HippoD6C3Coefficients.h"
#include "HippoNearPack.h"
#include <cassert>
#include <functional>
#include <iostream>
#include <cstring>
#include <fstream>
#ifndef HIPPO_EXPECTED_NARROW
#define HIPPO_EXPECTED_NARROW "fnv1a64:6e2be789210a72a9"
#endif
static void rejected(const std::function<void()>& fn) {
    bool failed=false;try {fn();}catch(const std::exception&){failed=true;}
    if(!failed)throw std::runtime_error("unsupported configuration accepted");
}
static std::string read(const std::string& path) {std::ifstream f(path);std::ostringstream s;s<<f.rdbuf();return s.str();}
int main(int argc,char**argv) {
 try {
    if(argc==3&&std::string(argv[1])=="--load-coulomb"){hippoC3::load(argv[2]);return 0;}
    if(argc==3&&std::string(argv[1])=="--load-dispersion"){hippoD6C3::load(argv[2]);return 0;}
    if(argc!=7)throw std::runtime_error("usage: probe Coulomb D6 Nc Nd kernels output");
    const int nc=std::stoi(argv[3]),nd=std::stoi(argv[4]);
    auto c=hippoC3::load(argv[1]);auto d=hippoD6C3::load(argv[2]);
    assert(c->P==6&&c->subcells==256);
    for(int level=0;level<4;level++)assert(c->spread[level].size()==6*256*(8-level));
    assert(d->P==(nd==42?5:6)&&d->grid==nd);
    #ifndef HIPPO_P6_REFERENCE
    int owner=0;
    setenv("OPENMM_HIPPO_C3_COEFFICIENTS",argv[1],1);
    setenv("OPENMM_HIPPO_C3_GRID",argv[3],1);
    setenv("OPENMM_HIPPO_C3_NEAR_MODE","table",1);
    setenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS",argv[2],1);
    setenv("OPENMM_HIPPO_D6_C3_EVALUATOR","hermite",1);
    const auto configured=hippoC3::configure(&owner,6,.7,true,true,true,true,1e-5);
    const auto disp=hippoD6C3::configure(&owner,configured);
    assert(configured->grid==nc&&disp->grid==nd&&disp->coulombGrid==nc);
    hippoC3::validateMeshes(*configured,{nc,nc,nc},{nd,nd,nd},nd);
    rejected([&]{hippoC3::validateMeshes(*configured,{nc,nc,nc},{nd,nd,nd+1},nd);});
    rejected([&]{hippoC3::configure(&owner,7,.7,true,true,true,true,1e-5);});
    rejected([&]{hippoC3::configure(&owner,6,.7,true,true,false,true,1e-5);});
    auto altered=*configured;altered.subcells=128;
    rejected([&]{hippoC3::validateRuntimeShape(altered);});
    altered=*configured;altered.P=5;
    rejected([&]{hippoC3::validateRuntimeShape(altered);});
    setenv("OPENMM_HIPPO_C3_GRID",nc==42?"81":"42",1);
    auto mismatched=hippoC3::configure(&owner,6,.7,true,true,true,true,1e-5);
    rejected([&]{hippoD6C3::configure(&owner,mismatched);});
    setenv("OPENMM_HIPPO_C3_GRID",argv[3],1);
    #endif
    std::vector<float> direct[6],correction[6];hippoC3::buildNativeTables(*c,4096,direct,correction);
    const auto bn12=hippoNearPack::pack(direct[1],direct[2]);
    std::uint64_t hash=14695981039346656037ULL;
    for(auto v:bn12){hippoC3::tableHashFloat(hash,v.x);hippoC3::tableHashFloat(hash,v.y);}
    if(std::string(HIPPO_EXPECTED_NARROW)!="compiler-specific")
        assert(hippoC3::tableHashString(hash)==HIPPO_EXPECTED_NARROW);
    const std::string kernels=argv[5],output=argv[6];
    std::ofstream packed(output+"/bn0123.bin",std::ios::binary);
    for(int i=0;i<4100;i++)for(int m=0;m<4;m++)packed.write(reinterpret_cast<const char*>(&direct[m][i]),sizeof(float));
    packed.close();
    const auto pme=hippoC3::pmeSource(read(kernels+"/hippoPme.cc"),c);
    auto begin=pme.find("DEVICE inline real espHorner(");auto end=pme.find("\n}",begin);
    if(begin==std::string::npos||end==std::string::npos)throw std::runtime_error("missing rendered Horner");
    std::ofstream(output+"/horner.h")<<pme.substr(begin,end+2-begin)<<'\n';
    std::ofstream(output+"/pme.cc")<<pme;
    std::ofstream(output+"/espDispersion.cc")<<hippoD6C3::dispersionSource(read(kernels+"/espDispersion.cc"),d);
    std::cout<<"{\"spread\":[";
    for(int level=0;level<4;level++){if(level)std::cout<<',';std::cout<<hippoC3::quote(hippoD6C3::bufferFingerprint(c->spread[level]));}
    std::cout<<"],\"inv\":"<<hippoC3::quote(hippoD6C3::bufferFingerprint(hippoC3::inverseModuli<float>(*c,nc)))
      <<",\"narrow\":"<<hippoC3::quote(hippoC3::tableHashString(hash))<<"}\n";
    #ifndef HIPPO_P6_REFERENCE
    hippoC3::release(&owner);hippoD6C3::release(&owner);
    #endif
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}

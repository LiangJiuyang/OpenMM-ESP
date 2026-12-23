// CPU-only exact runtime metadata and buffer fingerprints. Does not link OpenMM or CUDA.
#include "HippoD6C3Coefficients.h"
#include "HippoD6Spread.h"
#include <fstream>
#include <iostream>
#include <iterator>
int main(int argc,char** argv){try{
 if(argc!=7)throw std::runtime_error("inspect profile P CoulombMesh S6profile atoms shader");
 const int P=std::stoi(argv[2]),mesh=std::stoi(argv[3]),atoms=std::stoi(argv[5]);
 setenv("OPENMM_HIPPO_C3_COEFFICIENTS",argv[1],1);setenv("OPENMM_HIPPO_C3_GRID",argv[3],1);const char* evaluator=std::getenv("HIPPO_C5_HERMITE_TEST_MODE");
 if(!evaluator)throw std::runtime_error("missing private near test mode");
 setenv("OPENMM_HIPPO_C3_NEAR_MODE",evaluator,1);
 const bool hermite=std::string(evaluator)=="c5-hermite";
 int owner=0;auto c=hippoC3::configure(&owner,P,.7,true,true,true,true,1e-5);
 setenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS",argv[4],1);
 setenv("OPENMM_HIPPO_D6_C3_EVALUATOR","hermite",1);
 auto d=hippoD6C3::configure(&owner,c);
 hippoD6C3::release(&owner);hippoC3::release(&owner);
 auto shader=[&](const std::string& name) {
  std::ifstream f(std::string(argv[6])+"/"+name+".cc");
  if(!f)throw std::runtime_error("missing shader "+name);
  return std::string(std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>());
 };
 if(hippoC3::nearHeader(shader("hippoInteractionHeader"),c).find(hermite?"hippoC5FarJets5":"hippoC3Far5")==std::string::npos||
    hippoC3::interactionSource(shader("hippoInteraction"),c).find(hermite?"hippoC5FarJets5":"hippoC3Far5")==std::string::npos||
    hippoC3::fieldInteraction(shader("hippoFixedField"),c).find(hermite?"hippoC5FarJets3":"hippoC3Far3")==std::string::npos||
    hippoC3::fieldInteraction(shader("hippoMutualField"),c).find(hermite?"hippoC5FarJets2":"hippoC3Far2")==std::string::npos||
    hippoC3::pmeSource(shader("hippoPme"),c).find("HIPPO_C3_EVEN_SPLIT_CHEB")==std::string::npos)
   throw std::runtime_error("analytic shader splice failed");
 const std::string raw = shader("espDispersion");
 const auto mode=hippoD6Spread::Mode::ZLanes;
 const std::string source=hippoD6Spread::render(hippoD6C3::dispersionSource(raw,d),mode);
 const auto plan=hippoD6Spread::makePlan(mode,d->P,atoms,false,false,source);
 std::cout<<"{\"coulomb\":"<<hippoD6C3::coulombEvidence(hippoC3::evidence(*c,true),d)
  <<",\"D6\":"<<hippoD6C3::evidence(*d,P,d->grid,d->grid,d->grid)
  <<",\"spread\":"<<hippoD6Spread::evidence(plan)
  <<",\"analytic_shader_splices_valid\":true"
  <<",\"H7_buffers\":{\"hashes\":[";
 std::uint64_t combined=14695981039346656037ULL;
 for(int k=0;k<7;k++){
  std::uint64_t h=14695981039346656037ULL;const auto values=k<4?c->spread[k]:hippoC3::inverseModuli<float>(*c,mesh);
  for(float v:values){hippoC3::tableHashFloat(h,v);hippoC3::tableHashFloat(combined,v);}
  if(k)std::cout<<',';std::cout<<'"'<<hippoC3::tableHashString(h)<<'"';
 }
 const std::vector<float> reciprocalHost(c->split.begin(),c->split.end());
 const auto reciprocal=hippoC3::reciprocalConfigEvidence(*c,hippoC3::mixedReciprocalArgumentDefine(2*std::acos(-1.)*c->cutoff/c->qCut),std::to_string(c->split.size()),reciprocalHost,reciprocalHost);
 std::cout<<"],\"combined\":\""<<hippoC3::tableHashString(combined)<<"\",\"subcells_per_unit\":"<<c->subcells<<"},\"reciprocal\":"<<reciprocal<<",\"GPU_executed\":false,\"Context_created\":false}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}

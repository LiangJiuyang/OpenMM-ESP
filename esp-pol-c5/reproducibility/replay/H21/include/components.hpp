#ifndef HIPPO_COMPONENTS_HPP
#define HIPPO_COMPONENTS_HPP
#include "openmm/HippoNonbondedForce.h"
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace hippoComponents {
inline void require(bool ok,const std::string& why){if(!ok)throw std::runtime_error(why);}
inline bool valid(const std::string& c){return c=="full"||c=="E"||c=="ED"||c=="D";}
struct Hash {
 uint64_t h=14695981039346656037ULL;
 template<class T>void put(T v){const unsigned char* p=reinterpret_cast<const unsigned char*>(&v);for(size_t i=0;i<sizeof(v);i++){h^=p[i];h*=1099511628211ULL;}}
 void text(const std::string& s){put(uint64_t(s.size()));for(unsigned char c:s)put(c);}
 std::string str()const{std::ostringstream s;s<<"fnv1a64:"<<std::hex<<std::setw(16)<<std::setfill('0')<<h;return s.str();}
};
struct Particle {
 double charge,core,alpha,epsilon,damping,c6,pauliK,pauliQ,pauliAlpha,polarizability;
 int axis,z,x,y;std::vector<double> dipole,quadrupole;
 std::vector<double> scalars()const{return {charge,core,alpha,epsilon,damping,c6,pauliK,pauliQ,pauliAlpha,polarizability};}
 std::array<int,4> axes()const{return {{axis,z,x,y}};}
 void hash(Hash& h)const{for(double v:scalars())h.put(v);for(double v:dipole)h.put(v);for(double v:quadrupole)h.put(v);for(int v:axes())h.put(int32_t(v));}
 bool equals(const Particle& p)const{return scalars()==p.scalars()&&dipole==p.dipole&&quadrupole==p.quadrupole&&axes()==p.axes();}
};
inline Particle read(const OpenMM::HippoNonbondedForce& f,int i){
 Particle p;f.getParticleParameters(i,p.charge,p.dipole,p.quadrupole,p.core,p.alpha,p.epsilon,p.damping,p.c6,p.pauliK,p.pauliQ,p.pauliAlpha,p.polarizability,p.axis,p.z,p.x,p.y);
 require(p.dipole.size()==3&&p.quadrupole.size()==9,"multipole shape differs");
 for(double v:p.scalars())require(std::isfinite(v),"nonfinite particle scalar");
 for(double v:p.dipole)require(std::isfinite(v),"nonfinite dipole");
 for(double v:p.quadrupole){require(std::isfinite(v),"nonfinite quadrupole");}
 return p;
}
inline void set(OpenMM::HippoNonbondedForce& f,int i,const Particle& p){
 f.setParticleParameters(i,p.charge,p.dipole,p.quadrupole,p.core,p.alpha,p.epsilon,p.damping,p.c6,p.pauliK,p.pauliQ,p.pauliAlpha,p.polarizability,p.axis,p.z,p.x,p.y);
}
inline Particle masked(Particle p,const std::string& c){
 require(valid(c),"unknown component");if(c=="full")return p;
 p.epsilon=0;p.pauliK=0;
 if(c=="E")p.c6=0;
 if(c=="D"){p.charge=0;p.core=0;p.polarizability=0;for(auto& v:p.dipole)v=0;for(auto& v:p.quadrupole)v=0;}
 return p;
}
inline Hash exceptions(const OpenMM::HippoNonbondedForce& f){
 Hash h;h.put(int32_t(f.getNumExceptions()));
 for(int i=0;i<f.getNumExceptions();i++){
  int a,b;double mm,dm,dd,d,r,c;f.getExceptionParameters(i,a,b,mm,dm,dd,d,r,c);
  h.put(int32_t(a));h.put(int32_t(b));for(double x:{mm,dm,dd,d,r,c})h.put(x);
 }return h;
}
inline Hash properties(const OpenMM::HippoNonbondedForce& f){
 Hash h;h.text(f.getName());h.put(int32_t(f.getForceGroup()));h.put(int32_t(f.getNonbondedMethod()));h.put(int32_t(f.getReciprocalSpaceKernelType()));
 for(double v:{f.getCutoffDistance(),f.getSwitchingDistance(),f.getEwaldErrorTolerance()})h.put(v);
 for(double v:f.getExtrapolationCoefficients())h.put(v);
 double a;int x,y,z;f.getPMEParameters(a,x,y,z);h.put(a);h.put(int32_t(x));h.put(int32_t(y));h.put(int32_t(z));
 f.getDPMEParameters(a,x,y,z);h.put(a);h.put(int32_t(x));h.put(int32_t(y));h.put(int32_t(z));return h;
}
inline std::string mask(OpenMM::HippoNonbondedForce& f,const std::string& c){
 require(valid(c),"unknown component");Hash before,after,wanted;auto ex=exceptions(f),props=properties(f);int mutated=0;
 for(int i=0;i<f.getNumParticles();i++){
  auto old=read(f,i);old.hash(before);auto expected=masked(old,c);expected.hash(wanted);
  if(c!="full")set(f,i,expected);
  auto actual=read(f,i);actual.hash(after);require(actual.equals(expected),"actual particle readback violates mask/unmasked parameters");
  if(!actual.equals(old))mutated++;
 }
 require(after.h==wanted.h&&exceptions(f).h==ex.h&&properties(f).h==props.h,"mask changed exceptions or non-particle properties");
 std::ostringstream s;s<<"{\"component\":\""<<c<<"\",\"atoms\":"<<f.getNumParticles()<<",\"mutated_particles\":"<<mutated
 <<",\"particle_hash_before\":\""<<before.str()<<"\",\"particle_hash_after\":\""<<after.str()<<"\",\"exception_hash\":\""<<ex.str()
 <<"\",\"property_hash\":\""<<props.str()<<"\",\"unmasked_parameters_exact\":true,\"exceptions_exact\":true,\"Context_created\":false}";return s.str();
}
}
#endif

#include "HippoNearPack.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <functional>
using namespace hippoNearPack;
static int passed=0,failed=0;
static void test(const char*name,const std::function<void()>&fn){try{fn();++passed;}catch(const std::exception&e){++failed;std::cerr<<"FAIL "<<name<<": "<<e.what()<<'\n';}}
static void check(bool ok,const char*why){if(!ok)throw std::runtime_error(why);}
static void rejects(const std::function<void()>&fn){bool thrown=false;try{fn();}catch(const std::exception&){thrown=true;}check(thrown,"expected rejection");}
static std::uint32_t bits(float x){std::uint32_t b;std::memcpy(&b,&x,4);return b;}
static std::string block(const std::string&s,const std::string&name){size_t a=s.find("DEVICE void "+name+"(");check(a!=std::string::npos,"function absent");size_t b=s.find("\n}\n",a);check(b!=std::string::npos,"function end absent");return s.substr(a,b+3-a);}
int main(int argc,char**argv){
 if(argc<2){std::cerr<<"actual legacy field source required\n";return 2;}
 std::ifstream in(argv[1]);std::ostringstream content;content<<in.rdbuf();const auto source=content.str();check(!source.empty(),"empty source");
 if(argc==3&&std::string(argv[2])=="--emit"){std::cout<<block(render(source,true),"lookupEspScaleBn12");return 0;}
 test("pair layout",[]{check(sizeof(Pair)==8&&offsetof(Pair,y)==4,"GPU float2 layout");});
 test("exact component packing",[]{std::vector<float>a={1,-0.f,3,4},b={9,8,-7,6};auto p=pack(a,b);check(p.size()==a.size(),"packed count");for(size_t i=0;i<a.size();++i)check(bits(p[i].x)==bits(a[i])&&bits(p[i].y)==bits(b[i]),"packed component bits");});
 test("all points and guards preserved",[]{std::vector<float>a(4100),b(4100);for(size_t i=0;i<a.size();++i){a[i]=float(i)-1234;b[i]=float(i)*-.25f;}auto p=pack(a,b);check(p.size()==4100,"guard entries lost");check(p.back().x==a.back()&&p.back().y==b.back(),"guard bytes changed");});
 test("mismatched shapes rejected",[]{rejects([]{pack({1,2},{1});});rejects([]{pack({},{});});});
 test("nonfinite table rejected",[]{rejects([]{pack({1,std::numeric_limits<float>::quiet_NaN()},{2,3});});rejects([]{pack({1,2},{3,std::numeric_limits<float>::infinity()});});});
 test("disabled selector",[]{check(!select(false,false,false,"unrelated"),"disabled changed behavior");});
 test("exact mutual selector",[]{check(select(true,true,true,"lookupEspScaleBn12(r, x, &a, &b);"),"mutual not selected");check(!select(true,true,true,"lookupEspScaleBn123(r, x, &a, &b, &c);"),"fixed field selected");});
 test("unsupported table modes rejected",[]{rejects([]{select(true,false,true,"lookupEspScaleBn12(");});rejects([]{select(true,true,false,"lookupEspScaleBn12(");});});
 test("disabled shader byte identity",[&]{check(render(source,false)==source,"disabled shader mutated");});
 test("fixed helper byte identity",[&]{check(block(render(source,true),"lookupEspScaleBn123")==block(source,"lookupEspScaleBn123"),"fixed helper mutated");});
 test("narrow shader type and components",[&]{auto helper=block(render(source,true),"lookupEspScaleBn12");check(helper.find("GLOBAL const float2* RESTRICT table")!=std::string::npos,"wrong pointer type");check(helper.find("float2 value1 = table[index];")!=std::string::npos,"wrong node load");check(helper.find("*scale1 = coeff1*value1.x + coeff2*value2.x;")!=std::string::npos,"wrong first component");check(helper.find("*scale2 = coeff1*value1.y + coeff2*value2.y;")!=std::string::npos,"wrong second component");});
 test("missing duplicate anchors fail",[&]{rejects([&]{render("unrelated",true);});rejects([&]{render(source+source,true);});});
 test("dense FP32 packing equivalence",[]{std::vector<float>a(4100),b(4100);for(size_t i=0;i<a.size();++i){a[i]=std::sin(float(i)*.03f);b[i]=std::cos(float(i)*.11f)*30;}auto p=pack(a,b);check(p.size()==a.size(),"no packed data");for(size_t i=0;i<4096;++i)for(float u:{0.f,.125f,.5f,.875f,std::nextafter(1.f,0.f)}){float v=1-u;float x=std::fma(v,a[i],u*a[i+1]),y=std::fma(v,b[i],u*b[i+1]);check(bits(x)==bits(std::fma(v,p[i].x,u*p[i+1].x))&&bits(y)==bits(std::fma(v,p[i].y,u*p[i+1].y)),"interpolated bits differ");}});
 std::cout<<passed<<"/"<<(passed+failed)<<" passed\n";return failed?1:0;
}

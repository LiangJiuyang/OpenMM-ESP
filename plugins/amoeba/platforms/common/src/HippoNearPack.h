#pragma once
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
namespace hippoNearPack {
struct alignas(8) Pair {float x,y;};
static_assert(sizeof(Pair)==8,"packed bn12 must have float2 byte layout");
inline std::vector<Pair> pack(const std::vector<float>&one,const std::vector<float>&two){
 if(one.size()!=two.size()||one.size()<2)throw std::invalid_argument("bn12 table shapes differ/are empty");
 std::vector<Pair> result;result.reserve(one.size());
 for(size_t i=0;i<one.size();++i){
  if(!std::isfinite(one[i])||!std::isfinite(two[i]))throw std::invalid_argument("nonfinite bn12 table value");
  result.push_back(Pair{one[i],two[i]});
 }
 return result;
}
inline bool select(bool enabled,bool tableMode,bool packed,const std::string&interaction){
 if(!enabled)return false;
 if(!tableMode||!packed)throw std::invalid_argument("narrow bn12 requires packed C3 table mode");
 return interaction.find("lookupEspScaleBn12(")!=std::string::npos;
}
inline std::string once(std::string text,const std::string&old,const std::string&replacement){
 auto at=text.find(old);
 if(at==std::string::npos||text.find(old,at+old.size())!=std::string::npos)throw std::invalid_argument("unreviewed narrow shader anchor");
 text.replace(at,old.size(),replacement);return text;
}
inline std::string render(const std::string&source,bool enabled){
 if(!enabled)return source;
 const std::string signature="DEVICE void lookupEspScaleBn12(real r, GLOBAL const float4* RESTRICT table,";
 auto begin=source.find(signature);
 if(begin==std::string::npos||source.find(signature,begin+signature.size())!=std::string::npos)throw std::invalid_argument("missing or duplicate bn12 helper");
 auto end=source.find("\n}\n",begin);if(end==std::string::npos)throw std::invalid_argument("bn12 helper not terminated");
 auto old=source.substr(begin,end+3-begin);auto replacement=old;
 replacement=once(replacement,"GLOBAL const float4* RESTRICT table","GLOBAL const float2* RESTRICT table");
 replacement=once(replacement,"float4 value1 = table[index];","float2 value1 = table[index];");
 replacement=once(replacement,"float4 value2 = table[index+1];","float2 value2 = table[index+1];");
 replacement=once(replacement,"*scale1 = coeff1*value1.y + coeff2*value2.y;","*scale1 = coeff1*value1.x + coeff2*value2.x;");
 replacement=once(replacement,"*scale2 = coeff1*value1.z + coeff2*value2.z;","*scale2 = coeff1*value1.y + coeff2*value2.y;");
 std::string result=source;result.replace(begin,old.size(),replacement);return result;
}
}

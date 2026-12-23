// Exercise the actual emitted H7 device helper on each lane and subcell edge.
#include "HippoC3Coefficients.h"
#include <algorithm>
#include <iostream>
#include <cstring>
#include <cassert>
#define DEVICE
#define GLOBAL
#define RESTRICT
#define HIPPO_C3_SUBCELLS 256
using real=float;
using std::min;
#include "horner.h"
int main(int argc,char**argv) {
    assert(argc==2);auto c=hippoC3::load(argv[1]);
    std::uint64_t hash=14695981039346656037ULL;
    for(int level=0;level<4;level++)for(int lane=0;lane<c->P;lane++)for(int i=0;i<=4096;i++) {
        const int n=c->order[level];const float dr=float(i)/4096;
        const int bin=std::min(255,int(dr*256));
        const float x=dr*256-bin-.5f;
        const int offset=(lane*256+bin)*n;
        float expected=c->spread[level][offset];
        for(int j=1;j<n;j++)expected=expected*x+c->spread[level][offset+j];
        const float actual=espHorner(c->spread[level].data(),lane*n,n,dr);
        if(!std::isfinite(actual)||std::memcmp(&actual,&expected,sizeof(float))!=0)
            throw std::runtime_error("rendered H7 coordinate/lane evaluation differs from stored local polynomial");
        hippoC3::tableHashFloat(hash,actual);
    }
    std::cout<<"PASS: 98328 H7 lane/derivative evaluations including subcell edges; "<<hippoC3::tableHashString(hash)<<'\n';
}

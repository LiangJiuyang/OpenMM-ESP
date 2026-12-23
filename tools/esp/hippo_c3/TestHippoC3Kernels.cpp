// Compile and execute the exact scalar/window/native lookup helpers emitted by
// the production source adapters. This host probe is not a CUDA Context test.
#include "HippoD6C3Coefficients.h"
#include <algorithm>
#include <cassert>
#include <iostream>
using namespace std;
struct float2 {float x,y;};
struct float4 {float x,y,z,w;};
#define DEVICE
#define GLOBAL
#define RESTRICT
#define HIPPO_C3_CENTERED_HORNER 1
#define ESP_REAL_NUM_TABLE_POINTS 4096
#define ESP_REAL_INV_DX (4096.0/0.7)
namespace fp32 {
using real=float;
#include "emitted_helpers.h"
}
namespace fp64 {
using real=double;
#include "emitted_helpers.h"
}
namespace standard {
using real=float;
#include "standard_hermite.h"
}

// Sample both neighboring float coordinates at every Hermite interval boundary,
// plus interior coordinates. The independent FP64 Chebyshev polynomial is in z=x*x.
static void checkStandardDispersion(const hippoD6C3::Coefficients& d) {
    const float2* payload = reinterpret_cast<const float2*>(d.hermite.data());
    auto check = [&](float x) {
        const auto truth = hippoD6C3::globalAt(d.h, (double) x*x);
        const double derivative = 2*x*truth.second;
        float value, slope;
        standard::lookupEspDispersionS6(x, payload, &value, &slope);
        assert(abs(value-truth.first) <= 5e-7*max(1.0, abs(truth.first)));
        assert(abs(slope-derivative) <= 5e-7*max(1.0, abs(derivative)));
    };
    for (int i = 0; i <= d.intervals; i++) {
        float x = (float) sqrt((double) i/d.intervals);
        check(x);
        check(nextafter(x, 0.0f));
        check(nextafter(x, 1.0f));
        if (i < d.intervals)
            check((float) sqrt((i+0.5)/d.intervals));
    }
}

int main(int argc,char** argv) {
    assert(argc==4);
    checkStandardDispersion(*hippoD6C3::load(argv[3]));
    auto c=hippoC3::load(argv[1]);auto d=hippoD6C3::load(argv[2]);
    c->nearMode="table";d->evaluator="hermite";
    vector<float> direct[6],correction[6];hippoC3::buildNativeTables(*c,4096,direct,correction);
    vector<float4> packed(4100);
    for(int i=0;i<4100;i++)packed[i]={direct[0][i],direct[1][i],direct[2][i],direct[3][i]};
    const float2* payload=reinterpret_cast<const float2*>(d->hermite.data());
    double scalarPeak=0,derivativePeak=0,scalarError=0,derivativeError=0,fp32Error=0,numericError=0;
    for(int i=0;i<=2048;i++) {
        const double x=i/2048.; const auto global=hippoD6C3::globalAt(d->h,x*x);
        const double truthDerivative=2*x*global.second;
        double value,derivative;fp64::lookupEspDispersionS6(x,payload,&value,&derivative);
        scalarPeak=max(scalarPeak,abs(global.first)); derivativePeak=max(derivativePeak,abs(truthDerivative));
        scalarError=max(scalarError,abs(value-global.first)); derivativeError=max(derivativeError,abs(derivative-truthDerivative));
        float fvalue,fderivative; const float xf=x;
        fp32::lookupEspDispersionS6(xf,payload,&fvalue,&fderivative);
        const auto ftruth=hippoD6C3::globalAt(d->h,(double)xf*xf);
        fp32Error=max(fp32Error,abs((double)fvalue-ftruth.first));
        if(x>.001 && x<.999) {
            const double eps=1e-4;double v[4],unused;
            fp64::lookupEspDispersionS6(x-2*eps,payload,&v[0],&unused);
            fp64::lookupEspDispersionS6(x-eps,payload,&v[1],&unused);
            fp64::lookupEspDispersionS6(x+eps,payload,&v[2],&unused);
            fp64::lookupEspDispersionS6(x+2*eps,payload,&v[3],&unused);
            numericError=max(numericError,abs((v[0]-8*v[1]+8*v[2]-v[3])/(12*eps)-derivative));
        }
        const float r=(float)(.7*x),position=r*(float)ESP_REAL_INV_DX;
        const int index=min((int)floor(position),4096); const float fraction=position-index;
        float scales[4];fp32::lookupEspScaleBn0123(r,packed.data(),&scales[0],&scales[1],&scales[2],&scales[3]);
        for(int m=0;m<6;m++) {
            const float expected=(1-fraction)*direct[m][index]+fraction*direct[m][index+1];
            assert(fp32::lookupEspScale(r,direct[m].data())==expected);
            if(m<4) assert(scales[m]==expected);
        }
        for(int lane=0;lane<7;lane++) {
            const int order=c->order[0],offset=lane*order; float expected=c->spread[0][offset];
            for(int j=1;j<order;j++)expected=expected*((float)x-.5f)+c->spread[0][offset+j];
            assert(fp32::espHorner(c->spread[0].data(),offset,order,(float)x)==expected);
        }
        for(int lane=0;lane<5;lane++) {
            const int order=d->spreadOrder,offset=lane*order; float expected=d->spread[offset];
            for(int j=1;j<order;j++)expected=expected*((float)x-.5f)+d->spread[offset+j];
            assert(fp32::espDispHorner(d->spread.data(),offset,order,(float)x)==expected);
        }
    }
    assert(scalarError/scalarPeak<1e-11 && derivativeError/derivativePeak<1e-10);
    assert(fp32Error/scalarPeak<1e-7 && numericError/derivativePeak<1e-8);
    const double self=hippoD6C3::globalAt(d->h,0).first/pow(d->cutoff,6);
    assert(abs(self-d->self)<1e-11*abs(self) && d->fourier[0]==d->zero && d->zero>0);
    cout<<"PASS: 2049 scalar/derivative and centered-window points; native packed/unpacked tables; "
        <<"scalar relative error="<<scalarError/scalarPeak<<", derivative="<<derivativeError/derivativePeak
        <<", finite difference="<<numericError/derivativePeak<<"\n";
}

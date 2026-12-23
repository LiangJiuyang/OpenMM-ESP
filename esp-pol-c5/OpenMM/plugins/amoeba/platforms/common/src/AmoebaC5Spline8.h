#pragma once
#include "C5NearTableData.h"
#include <sstream>
#include <locale>
#include <iomanip>
#include <algorithm>
inline std::string c5NearHelper(double cutoff) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17);
    const int n=hippoC5NearData::intervals;
    for(int order:{3,5}) {
        out<<"DEVICE inline void hippoC5FarJets"<<order
           <<"(real r, GLOBAL const float* RESTRICT packed, mixed* far) {\n"
           <<" const mixed x=(mixed)r*(mixed)("<<1/cutoff<<");\n"
           <<" const mixed z=x*x*(mixed)"<<n<<";\n"
           <<" const int cell=min((int)z,"<<n-1<<"); const mixed u=z-(mixed)cell;\n"
           <<" GLOBAL const mixed* RESTRICT a=(GLOBAL const mixed*)packed+10*cell;\n"
           <<" mixed d0=a[8]";
        for(int m=1;m<=order;m++)out<<",d"<<m<<"=0";
        out<<";\n";
        // d[m] is the coefficient of s^m in the Horner polynomial at u+s.
        for(int j=7;j>=0;j--) {
            const int highest=std::min(order,8-j);
            for(int m=highest;m>0;m--) {
                out<<" d"<<m<<"=";
                if(m!=8-j)out<<"d"<<m<<"*u+";
                out<<"d"<<m-1<<";\n";
            }
            out<<" d0=d0*u+a["<<j<<"];\n";
        }
        double scale=1/cutoff;
        for(int m=0;m<=order;m++) {
            if(m>0)scale*=m*(-2*n/(cutoff*cutoff));
            out<<" far["<<m<<"]=d"<<m<<"*(mixed)("<<scale<<");\n";
        }
        out<<"}\n";
    }
    return out.str();
}


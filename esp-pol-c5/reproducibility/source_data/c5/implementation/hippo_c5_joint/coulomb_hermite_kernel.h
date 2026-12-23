inline std::string c5NearHelper(const Coefficients& c) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17);
    const int n=hippoC5NearData::intervals;
    for(int order:{2,3,5}) {
        out<<"DEVICE inline void hippoC5FarJets"<<order
           <<"(real r, GLOBAL const float4* RESTRICT packed, mixed* far) {\n"
           <<" const mixed x=(mixed)r*(mixed)("<<1/c.cutoff<<");\n"
           <<" const mixed z=x*x*(mixed)"<<n<<";\n"
           <<" const int cell=min((int)z,"<<n-1<<"); const mixed u=z-(mixed)cell;\n"
           <<" GLOBAL const mixed* RESTRICT a=(GLOBAL const mixed*)packed+12*cell;\n"
           <<" mixed d0=a[11]";
        for(int m=1;m<=order;m++)out<<",d"<<m<<"=0";
        out<<";\n";
        // d[m] is the coefficient of s^m in the Horner polynomial at u+s.
        for(int j=10;j>=0;j--) {
            const int highest=std::min(order,11-j);
            for(int m=highest;m>0;m--) {
                out<<" d"<<m<<"=";
                if(m!=11-j)out<<"d"<<m<<"*u+";
                out<<"d"<<m-1<<";\n";
            }
            out<<" d0=d0*u+a["<<j<<"];\n";
        }
        double scale=1/c.cutoff;
        for(int m=0;m<=order;m++) {
            if(m>0)scale*=m*(-2*n/(c.cutoff*c.cutoff));
            out<<" far["<<m<<"]=d"<<m<<"*(mixed)("<<scale<<");\n";
        }
        out<<"}\n";
    }
    return out.str();
}

inline std::string nearFarName(int order,bool hermite){
    const std::string d=std::to_string(order);
    return hermite?"hippoC5Values["+d+"]":"hippoC3Far"+d+"(r)";
}

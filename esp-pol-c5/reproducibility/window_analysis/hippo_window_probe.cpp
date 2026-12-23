// CPU-only extractor. Compile with -I/path/to/frozen/header; no OpenMM linking.
#include "HippoEspPswf.h"
#include <iomanip>
#include <iostream>
#include <vector>
using namespace hippopswf;

template<class T> void array(const std::vector<T>& values) {
    std::cout << "[";
    for (size_t i=0; i<values.size(); ++i) {
        if(i) std::cout << ",";
        std::cout << values[i];
    }
    std::cout << "]";
}
void profile(double c) {
    Prolate0Fun f(c);
    const double* w=f.workarray.data();
    int iw=(int)w[0], nterms=(int)w[4];
    std::vector<double> coefficients(w+iw-1,w+iw-1+nterms-1);
    std::vector<double> points={-1.,-.999,-.95,-.5,0.,.5,.95,.999,1.};
    std::vector<double> values, derivatives;
    for(double z:points) {values.push_back(f.eval_val(z)); derivatives.push_back(f.eval_derivative(z));}
    std::cout << "{\"c\":" << c << ",\"legendre_coefficients\":";
    array(coefficients);
    std::cout << ",\"probe_z\":"; array(points);
    std::cout << ",\"probe_values\":"; array(values);
    std::cout << ",\"probe_first_derivatives\":"; array(derivatives);
    std::cout << ",\"lambda_200_GL\":" << compute_lambda(f,c) << "}";
}
void fit(int q) {
    EspCoefficients e=build_esp_coefficients(1.e-5,9,q,1.0);
    std::cout << "{\"P\":" << e.P << ",\"q\":" << q << ",\"c_s\":" << e.c_s
              << ",\"c_w\":" << e.c_w << ",\"spread_poly_order\":" << e.spread_poly_order
              << ",\"spread_coeffs\":";
    array(e.spread_coeffs);
    std::cout << ",\"spread_der_coeffs\":"; array(e.spread_der_coeffs);
    std::cout << ",\"spread_der2_coeffs\":"; array(e.spread_der2_coeffs);
    std::cout << ",\"spread_der3_coeffs\":"; array(e.spread_der3_coeffs);
    std::cout << ",\"source_moduli\":[";
    Prolate0Data pdata(e.c_w);
    const int grids[3]={32,42,81};
    for(int j=0;j<3;++j) {
        if(j)std::cout<<",";
        std::cout << "{\"n\":" << grids[j] << ",\"inverse_moduli_double\":";
        array(compute_hippo_window_inv_moduli<double>(grids[j],e,pdata));
        std::cout << "}";
    }
    std::cout << "]}";
}
int main() {
    std::cout << std::setprecision(17);
    std::cout << "{\"schema_version\":1,\"tolerance\":1e-5,\"P\":9,\"profiles\":{\"archived_cw\":";
    profile(M_PI*9/2);
    std::cout << ",\"split_cs\":"; profile(get_prolate_c(1.e-5));
    std::cout << "},\"fitted_windows\":{\"archived_q2\":"; fit(2);
    std::cout << ",\"candidate_q0\":"; fit(0);
    std::cout << "}}\n";
}

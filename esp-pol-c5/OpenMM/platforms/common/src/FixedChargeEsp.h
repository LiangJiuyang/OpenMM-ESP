// Scalar and assignment functions for fixed-charge Coulomb and dispersion ESP.
#pragma once
#include "FixedChargeEspData.h"
#include "CommonKernelSources.h"
#include "SimTKOpenMMRealType.h"
#include "openmm/common/ComputeContext.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>

namespace FixedChargeEsp {
struct Coefficients {
    const double* data;
    int size;
    template <size_t N> Coefficients(const double (&values)[N]) : data(values), size(N) {}
    double operator[](int i) const { return data[i]; }
};

struct Profile {
    double meshPointsPerCutoff;
    Coefficients chargeScalar, dispersionScalar, chargeFourier, chargeWindow, dispersionFourier;
};
// The C2 mesh samples the retained Coulomb band (k*cutoff <= 14.471):
// its nominal Nyquist limit is pi*4.65. Both profiles use a seven-point window.
static const Profile c2 = {4.65, c2Charge, c2Dispersion, c2Fourier, c2Window, c2DispersionFourier};
static const Profile c3 = {5.0, c3Charge, c3Dispersion, c3Fourier, c3Window, c3DispersionFourier};

inline double chebyshev(Coefficients coeff, double t) {
    double b1 = 0, b2 = 0;
    for (int i = coeff.size-1; i > 0; --i) {
        double b = 2*t*b1-b2+coeff[i];
        b2 = b1;
        b1 = b;
    }
    return coeff[0]+t*b1-b2;
}

inline std::string literals(Coefficients coeff, bool window=false) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    for (int i = 0; i < coeff.size; ++i) {
        if (i)
            out << ", ";
        out << (window ? (double)(float)coeff[i] : coeff[i]);
    }
    return out.str();
}

inline std::string scalarSource(OpenMM::ComputeContext& cc, bool dispersion, double cutoff, const Profile& profile) {
    auto coeff = dispersion ? profile.dispersionScalar : profile.chargeScalar;
    std::string name = dispersion ? "dispersionFar" : "chargeFar";
    return cc.replaceStrings(OpenMM::CommonKernelSources::espScalar, {
        {"FAR_VALUE", name}, {"FAR_FORCE", name+"Force"},
        {"SCALAR_COEFFICIENTS", literals(coeff)},
        {"SCALAR_DEGREE", cc.intToString(coeff.size-1)},
        {"INV_CUTOFF_SQUARED", cc.doubleToString(1/(cutoff*cutoff))},
        {"INV_CUTOFF_POWER", cc.doubleToString(std::pow(cutoff, dispersion ? -6 : -1))}
    });
}

inline std::string meshSource(OpenMM::ComputeContext& cc, const Profile& profile) {
    return cc.replaceStrings(OpenMM::CommonKernelSources::espMesh, {
        {"WINDOW_COEFFICIENTS", literals(profile.chargeWindow, true)},
        {"WINDOW_DEGREE", cc.intToString(profile.chargeWindow.size/7-1)}
    });
}

// 16-point Gauss-Legendre quadrature on [a,b].
template <class F>
double integrate(double a, double b, F f) {
    static const double x[] = {0.0950125098376374, 0.281603550779259, 0.458016777657227,
        0.617876244402644, 0.755404408355003, 0.865631202387832, 0.944575023073233, 0.989400934991650};
    static const double w[] = {0.189450610455069, 0.182603415044924, 0.169156519395003,
        0.149595988816577, 0.124628971255534, 0.095158511682493, 0.062253523938648, 0.027152459411754};
    double center = (a+b)/2, radius = (b-a)/2, sum = 0;
    for (int i = 0; i < 8; ++i)
        sum += w[i]*(f(center-radius*x[i])+f(center+radius*x[i]));
    return radius*sum;
}

inline std::vector<double> inverseModuli(int n, Coefficients chargeWindow) {
    const int order = 7, degree = chargeWindow.size/order-1;
    std::vector<double> result(n);
    for (int k = 0; k <= n/2; ++k) {
        double frequency = 2*M_PI*k/n;
        double transform = 0;
        for (int lane = 0; lane < order; ++lane)
            transform += integrate(-0.5, 0.5, [&](double x) {
                double value = 0;
                for (int j = degree; j >= 0; --j)
                    value = value*x+(float)chargeWindow[j*order+lane];
                return value*std::cos(frequency*(x+0.5*(order-1)-lane));
            });
        result[k] = result[(n-k)%n] = 1/(transform*transform);
    }
    return result;
}

// Extend the released Fourier table for fine meshes or tilted cells.  For q>32,
// the exterior integral of x^-5 sin(qx) uses the Laplace representation of x^-5.
// This avoids cancellation of large powers of q in the sine-integral recurrence.
inline double dispersionTailSample(double q, Coefficients dispersionScalar) {
    int panels = (int)std::ceil(q/8);
    double interior = 0;
    for (int i = 0; i < panels; ++i)
        interior += integrate((double)i/panels, (i+1.0)/panels, [&](double x) {
            return x*chebyshev(dispersionScalar, 2*x*x-1)*std::sin(q*x);
        });
    double sq = std::sin(q), cq = std::cos(q), exterior = 0;
    for (int i = 0; i < 6; ++i)
        exterior += integrate(8*i, 8*i+8, [&](double t) {
            return t*t*t*t*std::exp(-t)*(t*sq+q*cq)/(24*(t*t+q*q));
        });
    return (4*M_PI/q)*(interior+exterior);
}

inline double dispersionTransform(double q, std::vector<double>& table, Coefficients dispersionScalar) {
    double index = 128*q;
    int j = (int)index;
    while ((int)table.size() <= j+2)
        table.push_back(dispersionTailSample(table.size()/128.0, dispersionScalar));
    double f = index-j;
    double a = table[std::abs(j-1)], b = table[j], c = table[j+1], d = table[j+2];
    return b+0.5*f*(c-a+f*(2*a-5*b+4*c-d+f*(3*(b-c)+d-a)));
}

inline std::vector<double> influence(int nx, int ny, int nz, bool dispersion, double cutoff,
        const OpenMM::Vec3* box, std::vector<double>& dispersionTable, const Profile& profile) {
    auto wx = inverseModuli(nx, profile.chargeWindow);
    auto wy = inverseModuli(ny, profile.chargeWindow);
    auto wz = inverseModuli(nz, profile.chargeWindow);
    double volume = box[0][0]*box[1][1]*box[2][2];
    OpenMM::Vec3 a = box[1].cross(box[2])*(2*M_PI/volume);
    OpenMM::Vec3 b = box[2].cross(box[0])*(2*M_PI/volume);
    OpenMM::Vec3 c = box[0].cross(box[1])*(2*M_PI/volume);
    int half = nz/2+1;
    std::vector<double> weights((size_t) nx*ny*half);
    double invCut3 = 1/(cutoff*cutoff*cutoff);
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            OpenMM::Vec3 xy = a*(ix <= nx/2 ? ix : ix-nx)+b*(iy <= ny/2 ? iy : iy-ny);
            for (int iz = 0; iz < half; ++iz) {
                OpenMM::Vec3 k = xy+c*iz;
                double k2 = k.dot(k);
                double q2 = k2*cutoff*cutoff;
                double transform = 0;
                if (dispersion)
                    transform = -invCut3*dispersionTransform(std::sqrt(q2), dispersionTable, profile.dispersionScalar);
                else if (k2 != 0 && q2 <= 14.471*14.471)
                    transform = (2*M_PI/k2)*chebyshev(profile.chargeFourier, 2*q2/(14.471*14.471)-1);
                weights[(ix*ny+iy)*half+iz] = transform*wx[ix]*wy[iy]*wz[iz]/volume;
            }
        }
    }
    // On a self-conjugate plane both signs are stored.  Project the multiplier
    // onto the Hermitian subspace, including Nyquist modes of triclinic cells.
    for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < ny; ++iy) {
            int left = (ix*ny+iy)*half;
            int right = (((nx-ix)%nx)*ny+(ny-iy)%ny)*half;
            for (int iz : {0, half-1}) {
                if (left < right && (iz == 0 || 2*iz == nz)) {
                    double mean = (weights[left+iz]+weights[right+iz])*0.5;
                    weights[left+iz] = weights[right+iz] = mean;
                }
            }
        }
    return weights;
}
}

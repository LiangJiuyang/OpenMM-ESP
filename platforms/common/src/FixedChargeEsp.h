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
#include <vector>

namespace FixedChargeEsp {
struct Coefficients {
    const double* data;
    int size;
    template <size_t N> Coefficients(const double (&values)[N]) : data(values), size(N) {}
    Coefficients(const double* data, int size) : data(data), size(size) {}
    double operator[](int i) const { return data[i]; }
};

struct PairPolynomial {
    Coefficients gradient, valueOffset, valueScale;
};

struct Profile {
    int continuity;
    Coefficients chargeScalar, dispersionScalar, chargeFourier, dispersionFourier;
    double directAlpha;
    Coefficients chargeGradient, dispersionGradient;
    double pairBeta;
    PairPolynomial chargePair, dispersionPair;
};
static const Profile c2 = {2, c2Charge, c2Dispersion, c2Fourier, c2DispersionFourier,
                           c2DirectAlpha, c2ChargeGradient, c2DispersionGradient,
                           c2PairBeta, {c2ChargePairGradient, c2ChargeOffset, c2ChargeScale},
                           {c2DispersionPairGradient, c2DispersionOffset, c2DispersionScale}};
static const Profile c3 = {3, c3Charge, c3Dispersion, c3Fourier, c3DispersionFourier,
                           c3DirectAlpha, c3ChargeGradient, c3DispersionGradient,
                           c3PairBeta, {c3ChargePairGradient, c3ChargeOffset, c3ChargeScale},
                           {c3DispersionPairGradient, c3DispersionOffset, c3DispersionScale}};

struct Window {
    int order;
    double meshPointsPerCutoff;
    Coefficients coefficients;
};
// The P7 C2 mesh resolves the retained Coulomb band (k*cutoff <= 14.471).
static const Window c2p7 = {7, 4.65, c2Window}, c3p7 = {7, 5.0, c3Window};
// The shorter assignment support needs more mesh points to suppress force aliasing.
static const Window c2p5 = {5, 7.0, c2Window5}, c3p5 = {5, 8.0, c3Window5};

inline double chebyshev(Coefficients coeff, double t) {
    double b1 = 0, b2 = 0;
    for (int i = coeff.size-1; i > 0; --i) {
        double b = 2*t*b1-b2+coeff[i];
        b2 = b1;
        b1 = b;
    }
    return coeff[0]+t*b1-b2;
}

inline std::string literals(Coefficients coeff, bool roundToFloat=false) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    for (int i = 0; i < coeff.size; ++i) {
        if (i)
            out << ", ";
        out << (roundToFloat ? (double)(float)coeff[i] : coeff[i]);
    }
    return out.str();
}

enum class ScalarForm { Compact, Pair, PairFusedEnergyScale };

inline std::string scalarSource(OpenMM::ComputeContext& cc, bool dispersion, double cutoff, const Profile& profile, ScalarForm form=ScalarForm::Compact) {
    const std::string name = dispersion ? "dispersionFar" : "chargeFar";
    const double invCutoffSquared = 1/(cutoff*cutoff), invCutoffPower = std::pow(cutoff, dispersion ? -6 : -1);
    if (form != ScalarForm::Compact) {
        const auto& pair = dispersion ? profile.dispersionPair : profile.chargePair;
        const double origin = chebyshev(dispersion ? profile.dispersionScalar : profile.chargeScalar, -1);
        const double c1 = dispersion ? 3.0 : 0.5, c2 = dispersion ? 6.0 : 0.375, c3 = dispersion ? 10.0 : 0.3125;
        const double anchor = origin-(1+c1+c2+(profile.continuity == 3 ? c3 : 0));
        const float forceScale = (-2.0f*(float)invCutoffPower)*(float)invCutoffSquared;
        return cc.replaceStrings(OpenMM::CommonKernelSources::espHopperPair, {
            {"FAR_VALUE", name}, {"FAR_FORCE", name+"Force"},
            {"PAIR_BETA", cc.doubleToString(profile.pairBeta)}, {"PAIR_GRADIENT", literals(pair.gradient)},
            {"GRADIENT_DEGREE", cc.intToString(pair.gradient.size-1)}, {"TAIL_INDEX", cc.intToString(profile.continuity+2)},
            {"VALUE_OFFSET", literals(pair.valueOffset)}, {"OFFSET_DEGREE", cc.intToString(pair.valueOffset.size-1)},
            {"VALUE_SCALE", literals(pair.valueScale)}, {"SCALE_DEGREE", cc.intToString(pair.valueScale.size-1)},
            {"FOLD_FORCE_SCALE", std::isnormal(forceScale) ? "1" : "0"},
            {"FUSE_ENERGY_SCALE", form == ScalarForm::PairFusedEnergyScale && std::isnormal(forceScale) ? "1" : "0"},
            {"VALUE_ANCHOR", cc.doubleToString(anchor)}, {"CONTINUITY_ORDER", cc.intToString(profile.continuity)},
            {"VALUE_C1", cc.doubleToString(c1)}, {"VALUE_C2", cc.doubleToString(c2)}, {"VALUE_C3", cc.doubleToString(c3)},
            {"INV_CUTOFF_SQUARED", cc.doubleToString(invCutoffSquared)}, {"INV_CUTOFF_POWER", cc.doubleToString(invCutoffPower)}
        });
    }
    auto gradient = dispersion ? profile.dispersionGradient : profile.chargeGradient;
    double alpha = profile.directAlpha;
    // For u=(1-z)(1+alpha*z) and L=du/dz, (L*Q(u))' = -2*alpha*Q + L^2*Q'.
    // L^2=(1+alpha)^2-4*alpha*u. Equate coefficients to integrate G(u)=dH/dz.
    std::vector<double> primitive(gradient.size);
    double discriminant = (1+alpha)*(1+alpha), next = 0;
    for (int k = gradient.size-1; k >= 0; --k) {
        primitive[k] = (discriminant*(k+1)*next-gradient[k])/(2*alpha*(2*k+1));
        next = primitive[k];
    }
    return cc.replaceStrings(OpenMM::CommonKernelSources::espScalar, {
        {"FAR_VALUE", name}, {"FAR_FORCE", name+"Force"},
        {"MAP_ALPHA", literals({&alpha, 1})},
        {"GRADIENT_COEFFICIENTS", literals(gradient)},
        {"PRIMITIVE_COEFFICIENTS", literals({primitive.data(), gradient.size})},
        {"GRADIENT_DEGREE", cc.intToString(gradient.size-1)},
        {"CONTINUITY_ORDER", cc.intToString(profile.continuity)},
        {"INV_CUTOFF_SQUARED", cc.doubleToString(invCutoffSquared)},
        {"INV_CUTOFF_POWER", cc.doubleToString(invCutoffPower)}
    });
}

// Factor the same radial gradient and its integral about both endpoints.
// In s=1-z, u=(1+alpha)*s-alpha*s^2. All coefficients of u in s are positive.
inline std::string radialPairSource(OpenMM::ComputeContext& cc, double cutoff, const Profile& profile, bool dispersion, bool compensate) {
    const double alpha = profile.directAlpha;
    auto coefficients = dispersion ? profile.dispersionGradient : profile.chargeGradient;
    const int degree = coefficients.size-1, p = profile.continuity;
    std::vector<double> g(2*degree+1, 0.0);
    for (int j = degree; j >= 0; --j) {
        for (int k = 2*(degree-j); k > 0; --k)
            g[k] = (1+alpha)*g[k-1] - (k > 1 ? alpha*g[k-2] : 0);
        g[0] = coefficients[j];
    }
    // For G=sum(g[k]*s^k), H=1-sum(g[k]*s^(k+1)/(k+1)). Remove
    // the bare cutoff Taylor terms, then write each remainder T(s) as
    // T(1)+(1-s)*R(s). Only coefficients of R require float precision.
    std::vector<double> gradResidual(2*degree-p), valueResidual(2*degree-p);
    double gradAnchor = 0, valueAnchor = 0;
    for (int k = 2*degree; k >= p; --k) {
        if (k < 2*degree) {
            gradResidual[k-p] = -gradAnchor;
            valueResidual[k-p] = -valueAnchor;
        }
        gradAnchor += g[k];
        valueAnchor -= g[k]/(k+1);
    }
    return cc.replaceStrings(OpenMM::CommonKernelSources::espRadialPair, {
        {"COMPENSATE_ENDPOINTS", compensate ? "1" : "0"},
        {"FAR_VALUE", dispersion ? "dispersionFar" : "chargeFar"},
        {"FAR_FORCE", dispersion ? "dispersionFarForce" : "chargeFarForce"},
        {"GRAD_C0", dispersion ? "-3.0" : "-0.5"}, {"GRAD_C1", dispersion ? "-12.0" : "-0.75"},
        {"GRAD_C2", dispersion ? "-30.0" : "-0.9375"}, {"VALUE_C1", dispersion ? "3.0" : "0.5"},
        {"VALUE_C2", dispersion ? "6.0" : "0.375"}, {"VALUE_C3", dispersion ? "10.0" : "0.3125"},
        {"GRAD_RESIDUAL", literals({gradResidual.data(), (int)gradResidual.size()}, true)},
        {"VALUE_RESIDUAL", literals({valueResidual.data(), (int)valueResidual.size()}, true)},
        {"GRAD_ANCHOR", literals({&gradAnchor, 1})}, {"VALUE_ANCHOR", literals({&valueAnchor, 1})},
        {"RESIDUAL_SIZE", cc.intToString(gradResidual.size())}, {"CONTINUITY_ORDER", cc.intToString(p)},
        {"INV_CUTOFF_SQUARED", cc.doubleToString(1/(cutoff*cutoff))}, {"INV_CUTOFF_POWER", cc.doubleToString(dispersion ? std::pow(cutoff, -6) : 1/cutoff)}
    });
}

inline std::string meshSource(OpenMM::ComputeContext& cc, const Window& window, const Profile& profile, double cutoff) {
    return cc.replaceStrings(OpenMM::CommonKernelSources::espMesh, {
        {"WINDOW_COEFFICIENTS", literals(window.coefficients, true)},
        {"ESP_CHARGE_FOURIER", literals(profile.chargeFourier)},
        {"ESP_FOURIER_SIZE", cc.intToString(profile.chargeFourier.size)},
        {"ESP_CUTOFF", literals({&cutoff, 1})},
        {"WINDOW_DEGREE", cc.intToString(window.coefficients.size/window.order-1)}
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

inline std::vector<double> inverseModuli(int n, const Window& window) {
    const int order = window.order, degree = window.coefficients.size/order-1;
    std::vector<double> result(n);
    for (int k = 0; k <= n/2; ++k) {
        double frequency = 2*M_PI*k/n;
        double transform = 0;
        for (int lane = 0; lane < order; ++lane)
            transform += integrate(-0.5, 0.5, [&](double x) {
                double value = 0;
                for (int j = degree; j >= 0; --j)
                    value = value*x+(float)window.coefficients[j*order+lane];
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

}

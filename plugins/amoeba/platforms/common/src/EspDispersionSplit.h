#ifndef OPENMM_ESP_DISPERSION_SPLIT_H_
#define OPENMM_ESP_DISPERSION_SPLIT_H_

/* Host math of the 1/r^6 ESP split used for the dispersion of periodic HIPPO systems, ported from torch-esp.
 *
 * The PSWF window phi(s) = psi_0^c(s)/psi_0^c(0) splits s^-6 into a smooth long-range part S6(s) (equal to s^-6 for
 * s >= 1) and a direct-space part inside the cutoff.  The mesh multiplies by the Fourier transform of S6(r/rc)/rc^6.
 *
 * The GPU reads this multiplier from a uniform table in |k| (MultiplierTable) with Catmull-Rom (cubic) interpolation on
 * the four nodes j-1..j+2, j = floor(|k|/dk), f = |k|/dk - j:
 *     v = p1 + 0.5 f (p2 - p0 + f (2 p0 - 5 p1 + 4 p2 - p3 + f (3 (p1 - p2) + p3 - p0))).
 *
 * Window values and derivatives come from hippopswf::Prolate0Fun; its Legendre expansion of psi_0 (stored in the work
 * array) gives the Taylor coefficients at the origin. */

#include "HippoEspPswf.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace OpenMM {
namespace EspDispersion {

class PswfWindow {
public:
    explicit PswfWindow(double c) : fun(c) {
        const double* w = fun.workarray.data();
        int iw = (int) w[0];
        int nterms = (int) w[4];
        leg.assign(w+iw-1, w+iw-1+nterms-1);     // the nterms-1 Legendre coefficients of psi_0, as in torch-esp
        psi0 = fun.eval_val(0.0);
        // a_m = phi^(2m)(0)/(2m)!, by repeated differentiation of the Legendre series.
        std::vector<double> p = leg;
        taylor.assign(24, 0.0);
        double fact = 1.0;
        for (int m = 0; m < 24 && !p.empty(); m++) {
            if (m > 0)
                fact *= (2.0*m-1.0)*(2.0*m);
            taylor[m] = legendreAtZero(p)/psi0/fact;
            p = legendreDeriv(legendreDeriv(p));
        }
    }
    double phi(double s) const {
        return fabs(s) <= 1.0 ? fun.eval_val(s)/psi0 : 0.0;
    }
    double dphi(double s, int k) const {
        if (fabs(s) > 1.0)
            return 0.0;
        switch (k) {
            case 1: return fun.eval_derivative(s)/psi0;
            case 2: return fun.eval_second_derivative(s)/psi0;
            case 3: return fun.eval_third_derivative(s)/psi0;
        }
        throw std::runtime_error("PswfWindow::dphi: derivative order must be 1, 2 or 3");
    }
    const std::vector<double>& evenTaylor() const {
        return taylor;
    }
private:
    static double legendreAtZero(const std::vector<double>& c) {
        double sum = 0.0, pn = 1.0;                // P_0(0)
        for (int j = 0; j < (int) c.size(); j += 2) {
            if (j > 0)
                pn *= -(j-1.0)/j;
            sum += c[j]*pn;
        }
        return sum;
    }
    // Derivative of a Legendre series (numpy.polynomial.legendre.legder).
    static std::vector<double> legendreDeriv(std::vector<double> c) {
        int n = (int) c.size();
        if (n <= 1)
            return std::vector<double>();
        std::vector<double> d(n-1);
        for (int j = n-1; j > 2; j--) {
            d[j-1] = (2*j-1)*c[j];
            c[j-2] += c[j];
        }
        if (n > 2)
            d[1] = 3*c[2];
        d[0] = c[1];
        return d;
    }
    hippopswf::Prolate0Fun fun;
    std::vector<double> leg, taylor;
    double psi0;
};

// S_6(s) = s^-6 for s >= 1; the closed form 1-phi+(5/8)s phi'-(1/8)s^2 phi'' over s^6 in between, and the power
// series sum_m b_m s^2m, b_m = a_{m+3}(-1 + 5(m+3)/4 - (m+3)(2m+5)/4), below 0.15 where the closed form cancels.
inline double S6(const PswfWindow& w, double s) {
    s = fabs(s);
    if (s >= 1.0)
        return 1.0/(s*s*s*s*s*s);
    if (s < 0.15) {
        const std::vector<double>& a = w.evenTaylor();
        double s2 = s*s, acc = 0.0;
        for (int m = (int) a.size()-4; m >= 0; m--) {
            double mm = m+3.0;
            double b = a[m+3]*(-1.0 + 5.0*mm/4.0 - mm*(2.0*mm-1.0)/4.0);
            acc = acc*s2 + b;
        }
        return acc;
    }
    double s6 = s*s*s*s*s*s;
    return (1.0 - w.phi(s) + 0.625*s*w.dphi(s, 1) - 0.125*s*s*w.dphi(s, 2))/s6;
}

// d S6/ds: -6 s^-7 for s >= 1; -dg6/s^6 - 6 S6/s in between; the derivative of the power series below 0.15.
inline double dS6(const PswfWindow& w, double s) {
    double sign = (s < 0 ? -1.0 : 1.0);
    s = fabs(s);
    if (s >= 1.0)
        return sign*(-6.0/(s*s*s*s*s*s*s));
    if (s < 0.15) {
        const std::vector<double>& a = w.evenTaylor();
        double s2 = s*s, acc = 0.0;
        for (int m = (int) a.size()-4; m >= 1; m--) {
            double mm = m+3.0;
            double b = a[m+3]*(-1.0 + 5.0*mm/4.0 - mm*(2.0*mm-1.0)/4.0);
            acc = acc*s2 + 2.0*m*b;
        }
        return sign*acc*s;
    }
    double s6 = s*s*s*s*s*s;
    double dg = 0.375*w.dphi(s, 1) - 0.375*s*w.dphi(s, 2) + 0.125*s*s*w.dphi(s, 3);
    return sign*(-dg/s6 - 6.0*S6(w, s)/s);
}

// 1 - s^6 S6(s) = phi - (5/8) s phi' + (1/8) s^2 phi''; zero for s >= 1.
inline double g6(const PswfWindow& w, double s) {
    if (s >= 1.0)
        return 0.0;
    return w.phi(s) - 0.625*s*w.dphi(s, 1) + 0.125*s*s*w.dphi(s, 2);
}

// d g6/ds = (3/8) phi' - (3/8) s phi'' + (1/8) s^2 phi'''
inline double dg6(const PswfWindow& w, double s) {
    if (s >= 1.0)
        return 0.0;
    return 0.375*w.dphi(s, 1) - 0.375*s*w.dphi(s, 2) + 0.125*s*s*w.dphi(s, 3);
}

// The multiplier on uniform |k| nodes j*dk, j = 0..values.size()-1.  Interpolated on the GPU with Catmull-Rom (see the top
// of this file).
struct MultiplierTable {
    double dk;
    std::vector<float> values;
};

namespace detail {

// Sine and cosine integrals Si(x), Ci(x) for x > 0: power series for x <= 2, the continued fraction of E1(ix) beyond
// (Numerical Recipes, cisi), to about 1e-15.
inline void sici(double x, double& si, double& ci) {
    const double eps = 1e-16, euler = 0.57721566490153286061;
    if (x > 2.0) {
        // E1(ix) = -Ci(x) + i (Si(x) - pi/2), by modified Lentz on the continued fraction.
        double br = 1.0, bi = x, cr = 1.0/1e-300, ci_ = 0.0;
        double den = br*br+bi*bi, dr = br/den, di = -bi/den;
        double hr = dr, hi = di;
        for (int i = 2; i <= 200; i++) {
            const double a = -(double) (i-1)*(i-1);
            br += 2.0;
            // d = 1/(a d + b), c = b + a/c
            double tr = a*dr+br, ti = a*di+bi;
            den = tr*tr+ti*ti;
            dr = tr/den;
            di = -ti/den;
            double ur = cr, ui = ci_;
            den = ur*ur+ui*ui;
            cr = br+a*ur/den;
            ci_ = bi-a*ui/den;
            const double delr = cr*dr-ci_*di, deli = ci_*dr+cr*di;
            const double nhr = hr*delr-hi*deli, nhi = hr*deli+hi*delr;
            hr = nhr;
            hi = nhi;
            if (fabs(delr-1.0)+fabs(deli) < eps)
                break;
        }
        // h *= (cos x - i sin x)
        const double cs = cos(x), sn = sin(x);
        const double er = hr*cs+hi*sn, ei = hi*cs-hr*sn;
        ci = -er;
        si = M_PI/2+ei;
        return;
    }
    // Series: Si = sum (-1)^k x^(2k+1)/((2k+1)(2k+1)!), Ci = gamma + ln x + sum (-1)^k x^(2k)/((2k)(2k)!)
    double sum_s = 0.0, sum_c = 0.0, term = 1.0;
    for (int k = 1; k < 60; k++) {
        term *= x/k;
        double contribution;
        if (k%2 == 1) {
            contribution = ((k/2)%2 == 0 ? 1.0 : -1.0)*term/k;
            sum_s += contribution;
        }
        else {
            contribution = ((k/2)%2 == 1 ? -1.0 : 1.0)*term/k;
            sum_c += contribution;
        }
        if (fabs(contribution) < eps*std::max(fabs(sum_s), 1e-300) && k > 4)
            break;
    }
    si = sum_s;
    ci = euler+log(x)+sum_c;
}

// T(a) = int_1^inf s^-4 sinc(a s) ds = I5(a)/a, I_n = int_1^inf sin(a s) s^-n ds, J_n the same with cos, from
// I_n = sin a/(n-1) + a J_{n-1}/(n-1), J_n = cos a/(n-1) - a I_{n-1}/(n-1), I_1 = pi/2 - Si(a), J_1 = -Ci(a).
inline double inverseQuarticSincTail(double a) {
    a = std::abs(a);  // The radial Fourier transform is even in the wave number.
    if (a < 1e-3) {
        // The algebraic tail contributes a nonanalytic |a|^3 term.  Omitting
        // it creates an O(1e-10) jump where this branch meets the Si recurrence.
        const double a2 = a*a;
        return 1.0/3.0-a2/6.0+M_PI*a*a2/48.0-a2*a2/120.0+a2*a2*a2/15120.0;
    }
    double si, ci;
    sici(a, si, ci);
    const double sn = sin(a), cs = cos(a);
    const double I1 = M_PI/2-si;
    const double J2 = cs-a*I1;
    const double I3 = sn/2+a*J2/2;
    const double J4 = cs/3-a*I3/3;
    const double I5 = sn/4+a*J4/4;
    return I5/a;
}

// Quadrature for the inner integral int_0^1 s^2 S6(s) sinc(a s) ds of periodicMultiplier6(): 16 panels of 16-point
// Gauss-Legendre.  The weighted integrand f_q = w_q s_q^2 S6(s_q) does not depend on the wavenumber, so it is
// evaluated once per window instead of once per table node (each S6 costs three PSWF evaluations).
struct PeriodicS6Quadrature {
    std::vector<double> s, f;
    explicit PeriodicS6Quadrature(const PswfWindow& w) {
        const int n = 16, panels = 16;
        double gx[n], gw[n];
        hippopswf::legerts(n, gx, gw);
        s.resize(n*panels);
        f.resize(n*panels);
        for (int p = 0; p < panels; p++)
            for (int i = 0; i < n; i++) {
                const double sq = (p+0.5*(gx[i]+1.0))/panels;
                s[p*n+i] = sq;
                f[p*n+i] = 0.5/panels*gw[i]*sq*sq*S6(w, sq);
            }
    }
    double multiplier(double rc, double k) const {
        const double a = k*rc;
        double inner = 0.0;
        for (size_t q = 0; q < s.size(); q++) {
            const double x = a*s[q];
            inner += f[q]*(x == 0.0 ? 1.0 : sin(x)/x);
        }
        return 4.0*M_PI/(rc*rc*rc)*(inner+inverseQuarticSincTail(a));
    }
};

}

// The Fourier transform of the long-range part S6(r/rc)/rc^6,
//     L(k) = (4 pi/rc^3) [int_0^1 s^2 S6(s) sinc(k rc s) ds + int_1^inf s^-4 sinc(k rc s) ds].
// It is the transform of exactly the S6 that the direct-space table subtracts, so direct and mesh parts add up to 1/r^6;
// its band-limited approximation (torch-esp, potentials/esp.py, exponent 6) differs from it by about the tolerance, at
// k = 0 too, where it sets the uniform long-range dispersion.  Beyond |k| = c/rc it falls to the tolerance level.
inline double periodicMultiplier6(const PswfWindow& w, double rc, double k) {
    return detail::PeriodicS6Quadrature(w).multiplier(rc, k);
}

// L(k) on uniform |k| nodes j*dk up to the band limit c/rc, the Nyquist wavenumber of the mesh (zero beyond, as the
// 1/r ESP split).  The box enters only through the wave vectors, so the table does not depend on it.
inline MultiplierTable buildPeriodicTable6(const PswfWindow& w, double c, double rc, int nodes = 4096) {
    const detail::PeriodicS6Quadrature quadrature(w);
    MultiplierTable table;
    table.dk = c/rc/nodes;
    table.values.resize(nodes+8);
    for (int j = 0; j < nodes+8; j++)
        table.values[j] = (float) (j <= nodes ? quadrature.multiplier(rc, j*table.dk) : 0.0);
    return table;
}

} // namespace EspDispersion
} // namespace OpenMM

#endif /*OPENMM_ESP_DISPERSION_SPLIT_H_*/

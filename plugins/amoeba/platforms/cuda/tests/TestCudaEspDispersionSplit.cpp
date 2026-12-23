#include "EspDispersionSplit.h"
#include "openmm/internal/AssertionUtilities.h"
#include <cmath>
#include <iostream>
#include <vector>

using namespace OpenMM;
using namespace std;

static void testInverseQuarticTailSmallWaveNumber() {
    for (double value : {0.0, 1e-6, 1e-4, 0.000999, 0.001001, 0.01}) {
        const long double a = value, a2 = a*a;
        const long double reference = 1.0L/3.0L-a2/6.0L+acosl(-1.0L)*a*a2/48.0L
                -a2*a2/120.0L+a2*a2*a2/15120.0L;
        ASSERT(fabs(EspDispersion::detail::inverseQuarticSincTail(value)-(double) reference) < 2e-14);
        ASSERT(fabs(EspDispersion::detail::inverseQuarticSincTail(-value)-(double) reference) < 2e-14);
    }
}

static void testAgainstTorchEsp() {
    EspDispersion::PswfWindow w(20.0);
    const double s[] = {0.0, 0.05, 0.1, 0.149, 0.151, 0.3, 0.5, 0.8, 0.999, 1.0, 1.5};
    const double S6ref[] = {1.2715313657236416e+02, 1.2520175156010524e+02, 1.1952800417278448e+02,
            1.1085024021276344e+02, 1.1044041599287429e+02, 7.3075156987146627e+01, 2.8007682267110471e+01,
            3.7083096712486268e+00, 1.0059392520499668e+00, 1.0, 8.7791495198902600e-02};
    for (int i = 0; i < 11; i++)
        ASSERT_EQUAL_TOL(S6ref[i], EspDispersion::S6(w, s[i]), 1e-9);
}

static void testG6() {
    EspDispersion::PswfWindow w(20.0);
    for (double s : {0.2, 0.5, 0.9}) {
        ASSERT_EQUAL_TOL(1.0-pow(s, 6)*EspDispersion::S6(w, s), EspDispersion::g6(w, s), 1e-9);
        double h = 1e-5;
        ASSERT_EQUAL_TOL((EspDispersion::g6(w, s+h)-EspDispersion::g6(w, s-h))/(2*h), EspDispersion::dg6(w, s), 1e-6);
    }
    // dS6 against a central difference of S6, on both sides of the series switch at 0.15 and of s = 1.
    for (double s : {0.01, 0.1, 0.149, 0.151, 0.4, 0.8, 0.99, 1.3}) {
        double h = 1e-5;
        double fd = (EspDispersion::S6(w, s+h)-EspDispersion::S6(w, s-h))/(2*h);
        ASSERT(fabs(fd-EspDispersion::dS6(w, s)) <= 1e-6*EspDispersion::S6(w, 0.0));
    }
    ASSERT_EQUAL(0.0, EspDispersion::g6(w, 1.2));
    ASSERT_EQUAL_TOL(1.0, EspDispersion::g6(w, 0.0), 1e-12);   // phi(0) = 1
}

// Simpson's rule with n (even) intervals.
template <class FUNCTION>
static double integrate(double start, double end, int n, FUNCTION f) {
    const double h = (end-start)/n;
    double sum = f(start)+f(end);
    for (int i = 1; i < n; i++)
        sum += (i%2 == 1 ? 4 : 2)*f(start+i*h);
    return sum*h/3;
}

// The multiplier is the full transform of S6(r/rc)/rc^6, which is compared to a direct integration over r (beyond 200 rc
// the integrand is negligible).  S6 has a small step at the cutoff, so the inner integral ends just below it.  Si and Ci
// are compared to tabulated values.
static void testPeriodicMultiplier() {
    double si, ci;
    EspDispersion::detail::sici(1.0, si, ci);
    ASSERT_EQUAL_TOL(0.946083070367183, si, 1e-14);
    ASSERT_EQUAL_TOL(0.337403922900968, ci, 1e-14);
    EspDispersion::detail::sici(5.0, si, ci);
    ASSERT_EQUAL_TOL(1.549931244944674, si, 1e-14);
    ASSERT_EQUAL_TOL(-0.190029749656644, ci, 1e-13);
    const double c = 20.0, rc = 0.9;
    const double cutoff = nextafter(1.0, 0.0);
    EspDispersion::PswfWindow w(c);
    const double L0 = 4*M_PI*(integrate(0, cutoff, 2000, [&](double s) { return s*s*EspDispersion::S6(w, s); })+1.0/3.0)/pow(rc, 3);
    ASSERT_EQUAL_TOL(L0, EspDispersion::periodicMultiplier6(w, rc, 0.0), 1e-10);
    for (double t : {0.02, 0.3, 0.7, 0.95, 1.1}) {
        const double a = t*c;
        const double inner = integrate(0, cutoff, 10000, [&](double s) { return s*EspDispersion::S6(w, s)*sin(a*s)/a; });
        auto tail = [&](double s) { return sin(a*s)/(a*pow(s, 5)); };
        const double expected = 4*M_PI*(inner+integrate(1, 10, 20000, tail)+integrate(10, 200, 40000, tail))/pow(rc, 3);
        ASSERT(fabs(EspDispersion::periodicMultiplier6(w, rc, a/rc)-expected) <= 1e-10*L0);
    }
    // The table: Catmull-Rom reproduces it below the band limit, zero beyond it.
    EspDispersion::MultiplierTable tab = EspDispersion::buildPeriodicTable6(w, c, rc);
    for (double t : {0.1, 0.5, 0.9}) {
        double x = t*c/rc/tab.dk; int j = (int) x; double f = x-j;
        double p0 = tab.values[j-1], p1 = tab.values[j], p2 = tab.values[j+1], p3 = tab.values[j+2];
        double v = p1 + 0.5*f*(p2-p0 + f*(2*p0-5*p1+4*p2-p3 + f*(3*(p1-p2)+p3-p0)));
        ASSERT(fabs(v-EspDispersion::periodicMultiplier6(w, rc, t*c/rc)) <= 1e-6*L0);
    }
    ASSERT_EQUAL(0.0f, tab.values.back());
}

int main() {
    try {
        testInverseQuarticTailSmallWaveNumber();
        testAgainstTorchEsp();
        testG6();
        testPeriodicMultiplier();
    }
    catch (const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}

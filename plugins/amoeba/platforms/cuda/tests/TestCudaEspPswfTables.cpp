// Checks representative entries of the PSWF tables built through HippoEspPswf.h (electrostatic and dispersion builders: scalars,
// spreading and split polynomials, inverse moduli on an even and an odd grid, direct-space tables) against stored
// reference values, with a relative tolerance.  Host only: no Context is created, so the test is registered once
// (not per precision; see CMakeLists.txt).
//
// Reference values are retained from HIPPO commit ca879135539c. The last bits
// depend on compiler FMA contraction; RTOL covers that rounding. Both private
// PSWF headers are included here to check their namespace isolation at build time.

#include "HippoEspPswf.h"
#include "AmoebaEspPswf.h"
#include <type_traits>

static_assert(!std::is_same<pswf::EspCoefficients, hippopswf::EspCoefficients>::value,
        "AMOEBA and HIPPO coefficient types must remain isolated");
#include "openmm/internal/AssertionUtilities.h"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace OpenMM;
using namespace std;

namespace {

const double RTOL = 1e-6;
const double ATOL = 1e-12;  // for the entries that are exactly 0 (out-of-support moduli, correction tables at r -> 0)
const double TOLERANCES[] = {1e-3, 1e-6};
const double CUTOFF = 0.7;
const int GRID_SIZES[] = {48, 75};  // even and odd
const int DIRECT_TABLE_POINTS = 4096;

struct Reference {
    const char* name;
    double value;
};

// Printed by "TestCudaEspPswfTables print" (GCC 13.3, -O3 -msse2, x86-64).
const Reference REFERENCE[] = {
#include "TestCudaEspPswfTablesReference.h"
};

typedef vector<pair<string, double> > Entries;

string key(const char* system, double tol, const string& table) {
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "%s tol=%g ", system, tol);
    return prefix+table;
}

void addScalar(Entries& out, const char* system, double tol, const string& name, double value) {
    out.push_back(make_pair(key(system, tol, name), value));
}

// First, middle and last entries of a table.
template <class T>
void addSamples(Entries& out, const char* system, double tol, const string& name, const vector<T>& v) {
    ASSERT(!v.empty());
    const size_t indices[] = {0, v.size()/2, v.size()-1};
    for (size_t i : indices)
        out.push_back(make_pair(key(system, tol, name+"["+to_string(i)+"]"), (double) v[i]));
}

// Inverse moduli: k = 0, 1, n/4, the two entries around the Nyquist index ((n-1)/2 and (n+1)/2, both n/2 for even n)
// and n-1.
template <class T>
void addModuli(Entries& out, const char* system, double tol, const string& name, const vector<T>& v) {
    const int n = v.size();
    const int indices[] = {0, 1, n/4, (n-1)/2, (n+1)/2, n-1};
    for (int i : indices)
        out.push_back(make_pair(key(system, tol, name+"_n"+to_string(n)+"["+to_string(i)+"]"), (double) v[i]));
}

// Direct and correction tables: orders 0, 2 and 5 at r/rc = 1/4096, 1/2 and 3/4.  (Closer to rc the order-0 value
// decays to 1e-9 and its float rounding reaches a few 1e-7 relative across compiler flags.)
void addDirect(Entries& out, const char* system, double tol, const vector<float> direct[6], const vector<float> correction[6]) {
    const int orders[] = {0, 2, 5};
    const int indices[] = {1, DIRECT_TABLE_POINTS/2, 3*DIRECT_TABLE_POINTS/4};
    for (int n : orders)
        for (int i : indices) {
            char name[64];
            snprintf(name, sizeof(name), "rc=%g direct%d[%d]", CUTOFF, n, i);
            out.push_back(make_pair(key(system, tol, name), (double) direct[n][i]));
            snprintf(name, sizeof(name), "rc=%g correction%d[%d]", CUTOFF, n, i);
            out.push_back(make_pair(key(system, tol, name), (double) correction[n][i]));
        }
}

// Same arithmetic as buildEspAmoebaDirectTables and buildEspAmoebaDirectCorrectionTables in AmoebaCommonKernels.cpp.
void amoebaDirectTables(const hippopswf::EspCoefficients& esp, double cutoff, int numPoints,
                        vector<float> direct[6], vector<float> correction[6]) {
    static const double unscreened[6] = {1.0, 1.0, 3.0, 15.0, 105.0, 945.0};
    hippopswf::Prolate0Fun pfun(esp.c_s);
    const double dx = cutoff/numPoints;
    for (int n = 0; n < 6; n++) {
        direct[n].resize(numPoints+4);
        correction[n].resize(numPoints+4);
    }
    for (int i = 0; i < numPoints+4; i++) {
        const double r = i*dx;
        const double x = r/cutoff;
        if (x >= 1.0 || r >= cutoff) {
            for (int n = 0; n < 6; n++) {
                direct[n][i] = 0.0f;
                correction[n][i] = (float) -unscreened[n];
            }
            continue;
        }
        const hippopswf::EspDirectScales s = hippopswf::compute_esp_direct_scales_up_to_5(pfun, esp.c0, x);
        const double f[6] = {s.f0, s.f1, s.f2, s.f3, s.f4, s.f5};
        for (int n = 0; n < 6; n++) {
            direct[n][i] = (float) f[n];
            correction[n][i] = (float) (f[n]-unscreened[n]);
        }
    }
    for (int n = 0; n < 6; n++) {
        direct[n][0] = (float) unscreened[n];
        correction[n][0] = 0.0f;
    }
}

void addCommonEntries(Entries& out, const char* system, double tol, const hippopswf::EspCoefficients& esp) {
    addScalar(out, system, tol, "c_s", esp.c_s);
    addScalar(out, system, tol, "c_w", esp.c_w);
    addScalar(out, system, tol, "c0", esp.c0);
    addScalar(out, system, tol, "psi0", esp.psi0);
    addScalar(out, system, tol, "lambda", esp.lambda);
    addScalar(out, system, tol, "lambda_w", esp.lambda_w);
    addScalar(out, system, tol, "P", esp.P);
    addScalar(out, system, tol, "spread_poly_order", esp.spread_poly_order);
    addScalar(out, system, tol, "spread_der3_poly_order", esp.spread_der3_poly_order);
    addScalar(out, system, tol, "split_fourier_cheb_order", esp.split_fourier_cheb_order);
    addScalar(out, system, tol, "plasma_energy_factor", esp.plasma_energy_factor);
    addScalar(out, system, tol, "dipole_far_field_A0", esp.dipole_far_field_A0);
    addScalar(out, system, tol, "quadrupole_far_field_B0", esp.quadrupole_far_field_B0);
    addSamples(out, system, tol, "spread", esp.spread_coeffs);
    addSamples(out, system, tol, "der", esp.spread_der_coeffs);
    addSamples(out, system, tol, "der2", esp.spread_der2_coeffs);
    addSamples(out, system, tol, "der3", esp.spread_der3_coeffs);
    addSamples(out, system, tol, "split_cheb", esp.split_fourier_cheb_coeffs);
}

void amoebaEntries(Entries& out, double tol) {
    const int P = hippopswf::select_amoeba_esp_order_from_tolerance(tol);
    const hippopswf::EspCoefficients esp = hippopswf::build_esp_coefficients_with_P(tol, P);
    addCommonEntries(out, "amoeba", tol, esp);
    addScalar(out, "amoeba", tol, "c0_w", esp.c0_w);
    addScalar(out, "amoeba", tol, "psi0_w", esp.psi0_w);
    addSamples(out, "amoeba", tol, "split_fourier", esp.split_fourier_coeffs);
    addSamples(out, "amoeba", tol, "split_fourier_der", esp.split_fourier_der_coeffs);
    const hippopswf::Prolate0Data pdata = hippopswf::prolate0_prepare(esp.c_w);
    for (int n : GRID_SIZES) {
        addModuli(out, "amoeba", tol, "inv_moduli", hippopswf::compute_pswf_inv_moduli(n, P, pdata, esp.c_w, esp.lambda_w));
        addModuli(out, "amoeba", tol, "inv_moduli_options_aliased",
                  hippopswf::compute_pswf_inv_moduli_with_options(n, P, pdata, esp.c_w, esp.lambda_w, 1, true));
        addModuli(out, "amoeba", tol, "inv_moduli_options_double",
                  hippopswf::compute_pswf_inv_moduli_with_options_double(n, P, pdata, esp.c_w, esp.lambda_w, 0, false));
    }
    vector<float> direct[6], correction[6];
    amoebaDirectTables(esp, CUTOFF, DIRECT_TABLE_POINTS, direct, correction);
    addDirect(out, "amoeba", tol, direct, correction);
}

void hippoEntries(Entries& out, double tol) {
    const int P = hippopswf::select_esp_order_from_tolerance(tol);
    const hippopswf::EspCoefficients esp = hippopswf::build_esp_coefficients(tol, P);
    addCommonEntries(out, "hippo", tol, esp);
    const hippopswf::Prolate0Data pdata = hippopswf::prolate0_prepare(esp.c_w);
    for (int n : GRID_SIZES) {
        addModuli(out, "hippo", tol, "inv_moduli_float",
                  hippopswf::compute_pswf_inv_moduli_hippo<float>(n, P, pdata, esp.c_w, esp.lambda_w));
        addModuli(out, "hippo", tol, "inv_moduli_double",
                  hippopswf::compute_pswf_inv_moduli_hippo<double>(n, P, pdata, esp.c_w, esp.lambda_w));
    }
    vector<float> direct[6], correction[6];
    hippopswf::build_hippo_direct_tables(esp, CUTOFF, hippopswf::HIPPO_DIRECT_TABLE_POINTS, direct, correction);
    addDirect(out, "hippo", tol, direct, correction);
}

Entries computeEntries() {
    Entries entries;
    for (double tol : TOLERANCES)
        amoebaEntries(entries, tol);
    for (double tol : TOLERANCES)
        hippoEntries(entries, tol);
    return entries;
}

void printReference() {
    for (const auto& entry : computeEntries())
        printf("    {\"%s\", %.17g},\n", entry.first.c_str(), entry.second);
}


// Periodic HIPPO uses the unmodified PSWF window.  Check the fitted polynomial
// and its AD derivatives against the eigenfunction, independently of the fit.
void testPeriodicHippoPlainWindows() {
    const double tol = 1e-5;
    for (int P : {5, 6, 7}) {
        const hippopswf::EspCoefficients values[] = {
            hippopswf::build_periodic_hippo_esp_coefficients(tol, P),
            hippopswf::build_periodic_hippo_dispersion_coefficients(tol, P)
        };
        for (const hippopswf::EspCoefficients& esp : values) {
            ASSERT_EQUAL(0, esp.window_taper);
            ASSERT_EQUAL(P, esp.P);
            ASSERT_EQUAL_TOL(14.471, esp.c_s, 1e-12);
            ASSERT_EQUAL(esp.c_s, esp.c_w);
            hippopswf::Prolate0Fun psi(esp.c_w);
            const vector<float>* coefficients[] = {&esp.spread_coeffs, &esp.spread_der_coeffs,
                    &esp.spread_der2_coeffs, &esp.spread_der3_coeffs};
            const int orders[] = {esp.spread_poly_order, esp.spread_der_poly_order,
                    esp.spread_der2_poly_order, esp.spread_der3_poly_order};
            double error2[4] = {}, reference2[4] = {};
            for (int ip = 0; ip < P; ip++) {
                for (int sample = 0; sample <= 256; sample++) {
                    const double x = sample/256.0;
                    const double z = 2*(x+0.5*P-1-ip)/P;
                    const double reference[] = {psi.eval_val(z), psi.eval_derivative(z)*2/P,
                            psi.eval_second_derivative(z)*4/(P*P), psi.eval_third_derivative(z)*8/(P*P*P)};
                    for (int d = 0; d < 4; d++) {
                        ASSERT_EQUAL(P*orders[d], (int) coefficients[d]->size());
                        double actual = (*coefficients[d])[ip*orders[d]];
                        for (int k = 1; k < orders[d]; k++)
                            actual = actual*x+(*coefficients[d])[ip*orders[d]+k];
                        ASSERT(isfinite(actual) && isfinite(reference[d]));
                        error2[d] += (actual-reference[d])*(actual-reference[d]);
                        reference2[d] += reference[d]*reference[d];
                    }
                }
            }
            for (int d = 0; d < 4; d++) {
                // This is a polynomial-fit regression, not a molecular-force
                // tolerance.  The validated P5 dispersion third derivative has
                // a relative L2 residual of 2.68e-4 with float coefficients.
                const double bound = (&esp == &values[1] && P == 5 && d == 3 ? 3e-4 : 1e-4);
                ASSERT(sqrt(error2[d]/reference2[d]) < bound);
            }
            // Check the fitted endpoint too: a tapered window vanishes here.
            const double endpoint = esp.spread_coeffs[(P-1)*esp.spread_poly_order+esp.spread_poly_order-1];
            ASSERT(endpoint > 0.5*psi.eval_val(1.0));
        }
        const hippopswf::EspCoefficients plain = values[0];
        const hippopswf::EspCoefficients legacy = hippopswf::build_esp_coefficients(tol, P, 0);
        ASSERT_EQUAL(legacy.c0, plain.c0);
        ASSERT_EQUAL(legacy.psi0, plain.psi0);
        ASSERT_EQUAL(legacy.plasma_energy_factor, plain.plasma_energy_factor);
        ASSERT_EQUAL(legacy.dipole_far_field_A0, plain.dipole_far_field_A0);
        ASSERT_EQUAL(legacy.quadrupole_far_field_B0, plain.quadrupole_far_field_B0);
        ASSERT(legacy.split_fourier_cheb_coeffs == plain.split_fourier_cheb_coeffs);
        vector<float> directPlain[6], correctionPlain[6], directLegacy[6], correctionLegacy[6];
        hippopswf::build_hippo_direct_tables(plain, CUTOFF, DIRECT_TABLE_POINTS, directPlain, correctionPlain);
        hippopswf::build_hippo_direct_tables(legacy, CUTOFF, DIRECT_TABLE_POINTS, directLegacy, correctionLegacy);
        for (int i = 0; i < 6; i++) {
            ASSERT(directPlain[i] == directLegacy[i]);
            ASSERT(correctionPlain[i] == correctionLegacy[i]);
        }
    }
    ASSERT_EQUAL(7, hippopswf::select_periodic_hippo_esp_order(1e-5));
    ASSERT_EQUAL(7, hippopswf::select_periodic_hippo_esp_order(1e-4));
    ASSERT(hippopswf::select_periodic_hippo_esp_order(1e-8) >= 7);
}

void testTablesMatchReference() {
    const Entries entries = computeEntries();
    map<string, double> actual(entries.begin(), entries.end());
    const int numReference = sizeof(REFERENCE)/sizeof(REFERENCE[0]);
    ASSERT_EQUAL((int) entries.size(), numReference);
    int mismatches = 0;
    double maxRelative = 0.0;
    for (const Reference& ref : REFERENCE) {
        auto found = actual.find(ref.name);
        if (found == actual.end()) {
            cout << "missing entry: " << ref.name << endl;
            mismatches++;
            continue;
        }
        const double diff = fabs(found->second-ref.value);
        if (ref.value != 0.0)
            maxRelative = max(maxRelative, diff/fabs(ref.value));
        if (diff > RTOL*fabs(ref.value)+ATOL) {
            printf("%s: expected %.17g, actual %.17g\n", ref.name, ref.value, found->second);
            mismatches++;
        }
    }
    cout << numReference << " entries, max relative difference " << maxRelative << " (tolerance " << RTOL << ")" << endl;
    ASSERT_EQUAL(0, mismatches);
}

// The HIPPO window with a taper of 2: the fitted window and its first derivative vanish at the support
// ends, and the inverse moduli from quadrature match the Fourier transform of the fitted polynomials themselves.
void testTaperedHippoWindow() {
    for (double tol : TOLERANCES) {
        const int P = hippopswf::select_esp_order_from_tolerance(tol);
        const hippopswf::EspCoefficients esp = hippopswf::build_esp_coefficients(tol, P, 2);
        ASSERT_EQUAL(2, esp.window_taper);
        ASSERT_EQUAL_TOL(M_PI*P/2, esp.c_w, 1e-12);
        const int order = esp.spread_poly_order;
        // Coefficients ip evaluated at dr in [0, 1] give the window at t = dr + P/2 - 1 - ip in [-P/2, P/2].
        auto horner = [](const vector<float>& c, int offset, int n, double x) {
            double value = c[offset];
            for (int j = 1; j < n; j++)
                value = value*x+c[offset+j];
            return value;
        };
        double peak = 0.0;
        for (int ip = 0; ip < P; ip++)
            for (double dr : {0.0, 0.5, 1.0})
                peak = max(peak, fabs(horner(esp.spread_coeffs, ip*order, order, dr)));
        const int derOrder = esp.spread_der_poly_order;
        for (int ip : {0, P-1}) {
            const double dr = (ip == 0 ? 1.0 : 0.0);
            ASSERT(fabs(horner(esp.spread_coeffs, ip*order, order, dr)) < 1e-5*peak);
            ASSERT(fabs(horner(esp.spread_der_coeffs, ip*derOrder, derOrder, dr)) < 1e-4*peak);
        }
        const hippopswf::Prolate0Data pdata = hippopswf::prolate0_prepare(esp.c_w);
        vector<double> nodes(24), weights(24);
        hippopswf::legerts(24, nodes.data(), weights.data());
        for (int n : GRID_SIZES) {
            const vector<double> invModuli = hippopswf::compute_hippo_window_inv_moduli<double>(n, esp, pdata);
            for (int k = 0; k <= n/2; k++) {
                double transform = 0.0;
                for (int ip = 0; ip < P; ip++)
                    for (int i = 0; i < 24; i++) {
                        const double dr = 0.5*(nodes[i]+1);
                        transform += 0.5*weights[i]*horner(esp.spread_coeffs, ip*order, order, dr)*cos(2*M_PI*k*(dr+0.5*P-1-ip)/n);
                    }
                ASSERT_EQUAL_TOL(1.0/(transform*transform), invModuli[k], 1e-4);
                ASSERT_EQUAL_TOL(invModuli[k], invModuli[(n-k)%n], 1e-12);
            }
        }
    }
}

// The HIPPO tolerance-to-bandwidth lookup rejects inputs that would index outside its table.  The AMOEBA header does
// not check its argument (the AMOEBA kernel validates the tolerance before it calls the lookup, see
// TestCudaAmoebaEspMultipole), so only valid inputs are compared between the two headers.
void testToleranceLookupDomain() {
    const double invalid[] = {0.0, -1e-4, 1.0, 2.0, INFINITY, -INFINITY, NAN};
    for (double tol : invalid) {
        bool hippoThrew = false;
        try {
            hippopswf::get_prolate_c(tol);
        }
        catch (const invalid_argument&) {
            hippoThrew = true;
        }
        ASSERT(hippoThrew);
    }
    // Valid inputs over the range that the forces accept, and the tight end of the table.
    for (double tol : {0.1, 1e-2, 1e-4, 5e-7, 1e-18, 1e-30}) {
        const double c = pswf::get_prolate_c(tol);
        ASSERT(std::isfinite(c) && c >= 0.0);
        ASSERT_EQUAL(c, hippopswf::get_prolate_c(tol));
    }
    ASSERT_EQUAL_TOL(12.024, pswf::get_prolate_c(1e-4), 1e-12);
    ASSERT_EQUAL_TOL(45.278, pswf::get_prolate_c(1e-30), 1e-12);
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc > 1 && string(argv[1]) == "print") {
            printReference();
            return 0;
        }
        testTablesMatchReference();
        testPeriodicHippoPlainWindows();
        testTaperedHippoWindow();
        testToleranceLookupDomain();
    }
    catch (const exception& e) {
        cout << "exception: " << e.what() << endl;
        cout << "FAIL - ERROR.  Test failed." << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}

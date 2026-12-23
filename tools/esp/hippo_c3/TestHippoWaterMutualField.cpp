// Exercise the production radial table and both projections of its field on a CPU.
#include "HippoC3Coefficients.h"
#include "openmm/Vec3.h"
#include <iostream>

using std::min;
using real3 = OpenMM::Vec3;
struct float2 { float x, y; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline double dot(real3 a, real3 b) { return a.dot(b); }

#define KERNEL
#define DEVICE inline
#define GLOBAL
#define RESTRICT
#define GLOBAL_ID 0
#define GLOBAL_SIZE 1
#define __device__
#define __constant__
#define EXP expf
#define ESP_REAL_NUM_TABLE_POINTS 4096
#define ESP_REAL_INV_DX (4096.0/0.7)
#include "kernels/hippoPmeDamping.cc"
#include "kernels/hippoWaterMutualField.cc"

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    auto c = hippoC3::load(argv[1]);
    std::vector<float> direct[6], correction[6];
    hippoC3::buildNativeTables(*c, ESP_REAL_NUM_TABLE_POINTS, direct, correction);
    std::vector<float2> split(direct[1].size()), table(3*(ESP_REAL_NUM_TABLE_POINTS+2));
    for (size_t i = 0; i < split.size(); i++)
        split[i] = {direct[1][i], direct[2][i]};
    buildWaterMutualFieldTable(split.data(), table.data());

    // Perpendicular and longitudinal unit dipoles isolate both tensor coefficients.
    const real3 transverse(0, 1, 0), longitudinal(1, 0, 0);
    double worst = 0;
    for (float ai : {47.075f, 47.909f}) {
        for (float aj : {47.075f, 47.909f}) {
            for (int j = 0; j <= 8*ESP_REAL_NUM_TABLE_POINTS; j++) {
                const float r = j/(8*ESP_REAL_INV_DX);
                if (r < 5.0f/64) continue;
                real3 a, b;
                if (!computeWaterMutualField(ai, aj, r, 1/r, real3(r, 0, 0), longitudinal, transverse,
                                             table.data(), &a, &b)) return 2;
                const float x = r*(float) ESP_REAL_INV_DX;
                const int i = (int) x;
                const float t = x-i, ar = (0.5f*(ai+aj))*r, ex = expf(-ar);
                const float bn1 = (1-t)*split[i].x+t*split[i+1].x;
                const float bn2 = (1-t)*split[i].y+t*split[i+1].y;
                const float s3 = (1-hippoPmeDensity1(ai != aj, ar, ex))-bn1;
                const float s5 = bn2-3*(1-hippoPmeDensity2(ai != aj, ar, ex));
                const double r3 = (double) r*r*r;
                if (a[0] != 0 || a[2] != 0 || b[1] != 0 || b[2] != 0) return 3;
                for (double error : {std::abs(a[1]*r3-s3), std::abs(b[0]*r3-(s3+s5))}) {
                    if (!std::isfinite(error)) return 3;
                    worst = std::max(worst, error);
                }
            }
        }
    }
    // A modified exponent and a distance outside either damping bound must use the fallback.
    real3 a, b;
    for (float r : {std::nextafter(5.0f/64, 0.f), 46.0f/64})
        if (computeWaterMutualField(47.075f, 47.909f, r, 1/r, real3(r, 0, 0), longitudinal,
                                   transverse, nullptr, &a, &b)) return 4;
    if (computeWaterMutualField(47.075f, std::nextafter(47.909f, 0.f), 0.3f, 1/0.3f,
                               real3(0.3, 0, 0), longitudinal, transverse, nullptr, &a, &b)) return 5;
    std::cout << "Maximum change in dimensionless mutual-field projections: " << worst << std::endl;
    return worst <= 3e-6 ? 0 : 6;
}

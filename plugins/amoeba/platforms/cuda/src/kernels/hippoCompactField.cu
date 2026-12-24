// Kernels for computing the direct space field in HippoNonbondedForce with the method described in compactTiles.cu.

// The outputs have FIELD_BITS fractional bits.  An atom of a tile receives at most 32 values, so sums cannot overflow if
// every value is below the limit.  Permanent multipoles produce larger fields than induced dipoles.

#ifdef COMPUTE_MUTUAL_FIELD
#define FIELD_BITS 23
#define NUM_FIELD_INPUTS 2
#else
#define FIELD_BITS 20
#define NUM_FIELD_INPUTS 4
#define LOAD_FIELD_ATOM(N, index) \
    const float4 source##N = data.input[1][index], quadrupole##N = data.input[2][index], charge##N = data.input[3][index]; \
    const real3 dipole##N = make_real3(source##N.x, source##N.y, source##N.z); \
    const real qXX##N = quadrupole##N.x, qXY##N = quadrupole##N.y, qXZ##N = quadrupole##N.z, qYY##N = quadrupole##N.w, qYZ##N = source##N.w; \
    const real coreCharge##N = charge##N.x, valenceCharge##N = charge##N.y;
#endif
#define FIELD_LIMIT ((real) (1<<(26-FIELD_BITS)))

#ifdef USE_CUBIC_TABLES
// The functions of the distance are given by cubic polynomials.  These macros replace the functions that look them up in
// larger tables in the source code of the pair interactions.

#define EVALUATE_RADIAL_FUNCTIONS(r) \
    real radial[3]; \
    evaluateCubics((r)*(real) CUBIC_SEGMENTS_PER_NM, radialTable+1, NUM_RADIAL_FUNCTIONS, radial);
#define RADIAL_espBn1ScaleTable radial[0]
#define RADIAL_espBn2ScaleTable radial[1]
#define RADIAL_espBn3ScaleTable radial[2]
#define lookupEspScale(r, table) RADIAL_##table
#define lookupEspScaleBn12(r, table, f1, f2) {*(f1) = radial[0]; *(f2) = radial[1];}
#define lookupEspScaleBn123(r, table, f1, f2, f3) {*(f1) = radial[0]; *(f2) = radial[1]; *(f3) = radial[2];}
#else
#define EVALUATE_RADIAL_FUNCTIONS(r) const real radial[3] = {0, 0, 0};
#endif

/**
 * Collect the data for each atom into contiguous records.  This also prepares the tile counters for all kernels that will
 * be executed in this force evaluation.
 */
KERNEL void packHippoFieldAtoms(const real4* __restrict__ posq, const real* __restrict__ coreCharge, const real* __restrict__ valenceCharge,
        const real* __restrict__ alpha, const real* __restrict__ dipole, const real* __restrict__ qXX, const real* __restrict__ qXY,
        const real* __restrict__ qXZ, const real* __restrict__ qYY, const real* __restrict__ qYZ, float4* __restrict__ posAlpha,
        float4* __restrict__ moments, unsigned int* __restrict__ tileCounters) {
    for (int i = GLOBAL_ID; i < NUM_TILE_COUNTERS; i += GLOBAL_SIZE)
        tileCounters[i] = 0;
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const real4 pos = posq[atom];
        posAlpha[atom] = make_float4(pos.x, pos.y, pos.z, alpha[atom]);
        moments[3*atom] = make_float4(dipole[3*atom], dipole[3*atom+1], dipole[3*atom+2], qYZ[atom]);
        moments[3*atom+1] = make_float4(qXX[atom], qXY[atom], qXZ[atom], qYY[atom]);
        moments[3*atom+2] = make_float4(coreCharge[atom], valenceCharge[atom], 0, 0);
    }
}

/**
 * Compute the field at every atom produced by permanent multipoles or induced dipoles.
 */
KERNEL void computeCompactField(mm_ulong* __restrict__ fieldBuffers, const float4* __restrict__ posAlpha,
#ifdef COMPUTE_MUTUAL_FIELD
        const real* __restrict__ inducedDipole,
#else
        const float4* __restrict__ moments,
#endif
        TILE_PARAMETERS TABLE_PARAMETERS STORED_PAIR_PARAMETERS
#ifdef STORE_PAIRS
        , unsigned int maxStoredPairs
#endif
        ) {
    // The field that an induced dipole produces at another atom is x*dipole + y*dot(delta, dipole)*delta.  The coefficients
    // x and y can be obtained by computing the interaction for suitable values of the vectors.

    auto computeCoefficients = [&](real alpha1, real alpha2, real r, real invR, const real (&radial)[3]) {
        const real3 delta = make_real3(1, 1, 0);
        const real3 inducedDipole1 = make_real3(0, 0, 1);
        const real3 inducedDipole2 = make_real3(1, 0, 0);
        real3 tempField1, tempField2;
        {
            COMPUTE_MUTUAL_INTERACTION
        }
        return make_float2(tempField2.z, tempField1.y);
    };
#ifdef COMPUTE_MUTUAL_FIELD
    BEGIN_STORED_TILES(NUM_FIELD_INPUTS, 3, exclusions, [&](int index, int i) {
            if (i == 0)
                return posAlpha[index];
            return make_float4(inducedDipole[3*index], inducedDipole[3*index+1], inducedDipole[3*index+2], 0);
        })
    BEGIN_STORED_PAIRS([&](real r, real rInv) {
            EVALUATE_RADIAL_FUNCTIONS(r)
            return computeCoefficients(pos1.w, pos2.w, r, rInv, radial);
        })
            const real3 dipole1 = trimTo3(data.input[1][column]), dipole2 = trimTo3(data.input[1][row]);
            const real3 tempField1 = coefficients.x*dipole2 + (coefficients.y*dot(delta, dipole2))*delta;
            const real3 tempField2 = coefficients.x*dipole1 + (coefficients.y*dot(delta, dipole1))*delta;
#else
    BEGIN_TILES(NUM_FIELD_INPUTS, 3, exclusions, [&](int index, int i) {
            if (i == 0)
                return posAlpha[index];
            return moments[3*index+i-1];
        })
        const int firstPair = reservePairs(data, tile, pairs.count, &tileCounters[NUM_TILE_COUNTERS-1], storedTiles, maxStoredPairs);
    BEGIN_PAIRS(STORE_PAIR(make_float2(0, 0)))
            const real invR = rInv;
            const real alpha1 = pos1.w, alpha2 = pos2.w;
            EVALUATE_RADIAL_FUNCTIONS(r)
            STORE_PAIR(computeCoefficients(alpha1, alpha2, r, invR, radial))
            LOAD_FIELD_ATOM(1, column)
            LOAD_FIELD_ATOM(2, row)
            real3 tempField1, tempField2;
            {
                COMPUTE_FIELD
            }
#endif
            if (sumOfMagnitudes(tempField1)+sumOfMagnitudes(tempField2) < FIELD_LIMIT) {
                addToTile(data, 0, FIELD_BITS, column, tempField1);
                addToTile(data, 0, FIELD_BITS, row, tempField2);
            }
            else {
                storeVector(tempField1, data.atom[column], fieldBuffers);
                storeVector(tempField2, data.atom[row], fieldBuffers);
            }
        }
        __syncthreads();
        storeTile(data, 0, 0, 32-FIELD_BITS, atom, fieldBuffers);
    }
}

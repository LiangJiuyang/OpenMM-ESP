// Kernels for computing the direct space part of AmoebaMultipoleForce with the method described in compactTiles.cu.
//
// The atoms are described by the following arrays:
//
//     posDamp    {x, y, z, inverse damping parameter}
//     moments    {dipole, thole}  {qXX, qXY, qXZ, qYY}  {qYZ, charge, 0, 0}
//
// The outputs of a tile are fixed point numbers.  An atom of a tile receives at most 32 values, so sums cannot overflow
// if every value is below the corresponding limit.

#define FIXED_FIELD_BITS 20
#define INDUCED_FIELD_BITS 22
#define FORCE_BITS 13
#define TORQUE_BITS 16
#define OUTPUT_LIMIT(bits) ((real) (1<<(26-(bits))))

/**
 * Collect the data for each atom into contiguous records.  This also prepares the tile counters for all kernels that will
 * be executed in this force evaluation.
 */
KERNEL void packAmoebaAtoms(const real4* __restrict__ posq, const float2* __restrict__ dampingAndThole, const real* __restrict__ labDipole,
        const real* __restrict__ labQuadrupole, float4* __restrict__ posDamp, float4* __restrict__ moments, unsigned int* __restrict__ tileCounters) {
    for (int i = GLOBAL_ID; i < NUM_TILE_COUNTERS; i += GLOBAL_SIZE)
        tileCounters[i] = 0;
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const real4 pos = posq[atom];
        const float2 damping = dampingAndThole[atom];
        posDamp[atom] = make_float4(pos.x, pos.y, pos.z, damping.x == 0 ? 0 : 1/damping.x);
        moments[3*atom] = make_float4(labDipole[3*atom], labDipole[3*atom+1], labDipole[3*atom+2], damping.y);
        moments[3*atom+1] = make_float4(labQuadrupole[5*atom], labQuadrupole[5*atom+1], labQuadrupole[5*atom+2], labQuadrupole[5*atom+3]);
        moments[3*atom+2] = make_float4(labQuadrupole[5*atom+4], pos.w, 0, 0);
    }
}

/**
 * The direct space part of the Ewald split, evaluated at one distance.  f_n is r^(2n+1) times what replaces the n'th
 * function in the sequence 1/r, 1/r^3, 3/r^5, 15/r^7, ...
 */
struct RadialFunctions {
    real f0, f1, f2, f3, f4, f5;
};

#ifdef USE_ESP
__device__ inline void computeFieldFunctions(real r, const float4* __restrict__ radialTable, RadialFunctions& f) {
    real values[3];
    evaluateCubics(r*(CUBIC_SEGMENTS*ESP_REAL_INV_DX/ESP_REAL_NUM_TABLE_POINTS), radialTable, 6, values);
    f.f1 = values[0];
    f.f2 = values[1];
    f.f3 = values[2];
}

__device__ inline void computeForceFunctions(real r, const float4* __restrict__ radialTable, RadialFunctions& f) {
    real values[6];
    evaluateCubics(r*(CUBIC_SEGMENTS*ESP_REAL_INV_DX/ESP_REAL_NUM_TABLE_POINTS), radialTable, 6, values);
    f.f1 = values[0];
    f.f2 = values[1];
    f.f3 = values[2];
    f.f0 = values[3];
    f.f4 = values[4];
    f.f5 = values[5];
}
#define RADIAL_TABLE , const float4* __restrict__ radialTable
#define COMPUTE_FIELD_FUNCTIONS(r, f) computeFieldFunctions(r, radialTable, f)
#define COMPUTE_FORCE_FUNCTIONS(r, f) computeForceFunctions(r, radialTable, f)
#else
__device__ inline void computeForceFunctions(real r, RadialFunctions& f) {
    const real a = EWALD_ALPHA*r;
    const real a2 = 2*a*a;
    real scale = (2/SQRT_PI)*a*EXP(-a*a);
    f.f0 = erfc(a);
    f.f1 = f.f0 + scale;
    scale *= a2;
    f.f2 = 3*f.f1 + scale;
    scale *= a2;
    f.f3 = 5*f.f2 + scale;
    scale *= a2;
    f.f4 = 7*f.f3 + scale;
    scale *= a2;
    f.f5 = 9*f.f4 + scale;
}
#define RADIAL_TABLE
#define COMPUTE_FIELD_FUNCTIONS(r, f) computeForceFunctions(r, f)
#define COMPUTE_FORCE_FUNCTIONS(r, f) computeForceFunctions(r, f)
#endif

/**
 * Get the scale factors for a pair of atoms in a tile with exclusions.  See multipoleFixedField.cc and
 * pmeMultipoleElectrostatics.cc.
 */
__device__ inline void getScaleFactors(uint2 covalent, unsigned int polarizationGroup, int column, float& dScale, float& pScale, float& mScale) {
    const unsigned int bit = 1u<<column;
    const bool x = ((covalent.x&bit) != 0);
    const bool y = ((covalent.y&bit) != 0);
    const bool p = ((polarizationGroup&bit) != 0);
    dScale = (p ? 0.0f : 1.0f);
    pScale = (x && y ? 0.0f : (x && p ? 0.5f : 1.0f));
    mScale = (x ? (y ? 0.0f : 0.4f) : (y ? 0.8f : 1.0f));
}

__device__ inline MultipoleAtom getMultipoleAtom(float4 dipole, float4 quadrupole, real qYZ, real charge) {
    MultipoleAtom atom;
    atom.dipole = make_real3(dipole.x, dipole.y, dipole.z);
    atom.charge = charge;
    atom.qXX = quadrupole.x;
    atom.qXY = quadrupole.y;
    atom.qXZ = quadrupole.z;
    atom.qYY = quadrupole.w;
    atom.qYZ = qYZ;
    atom.qZZ = -quadrupole.x-quadrupole.w;
    return atom;
}

/**
 * Compute the field produced by the permanent multipoles.
 */
KERNEL void computeCompactFixedField(mm_ulong* __restrict__ fieldBuffers, mm_ulong* __restrict__ fieldPolarBuffers, const float4* __restrict__ posDamp,
        const float4* __restrict__ moments, const uint2* __restrict__ covalentFlags, const unsigned int* __restrict__ polarizationGroupFlags,
        TILE_PARAMETERS RADIAL_TABLE
#ifdef STORE_PAIRS
        STORED_PAIR_PARAMETERS, unsigned int maxStoredPairs
#endif
        ) {
    // The first three outputs are the field.  The other three are the difference between fieldPolar and field, which only
    // is nonzero if some pairs have different scale factors for them.  This only happens in tiles with exclusions.

    // Excluded pairs are included in all kernels, because the reciprocal space part includes them too.

    BEGIN_TILES(4, 6, NULL, [&](int index, int i) { return (i == 0 ? posDamp[index] : moments[3*index+i-1]); })
#ifdef STORE_PAIRS
        const int firstPair = reservePairs(data, tile, pairs.count, &tileCounters[NUM_TILE_COUNTERS-1], storedTiles, maxStoredPairs);
#endif
    BEGIN_PAIRS(STORE_PAIR(make_float2(0, 0)))
            const float4 dipole1 = data.input[1][column], dipole2 = data.input[1][row];
            const float4 charge1 = data.input[3][column], charge2 = data.input[3][row];
            const MultipoleAtom atom1 = getMultipoleAtom(dipole1, data.input[2][column], charge1.x, charge1.y);
            const MultipoleAtom atom2 = getMultipoleAtom(dipole2, data.input[2][row], charge2.x, charge2.y);
            float dScale = 1, pScale = 1, mScale;
            if (hasExclusions) {
                const int index = tile*TILE_SIZE+row-TILE_SIZE;
                getScaleFactors(covalentFlags[index], polarizationGroupFlags[index], column, dScale, pScale, mScale);
            }
            real x, expx;
            computeTholeDamping(r, pos1.w*pos2.w, min(dipole1.w, dipole2.w), x, expx);
            RadialFunctions f;
            COMPUTE_FIELD_FUNCTIONS(r, f);
            STORE_PAIR(computeInducedFieldCoefficients(rInv, f.f1, f.f2, x, expx))
            real3 field1, field2;
            computeFixedFieldInteraction(atom1, atom2, delta, rInv, f.f1, f.f2, f.f3, x, expx, dScale, field1, field2);
            if (sumOfMagnitudes(field1)+sumOfMagnitudes(field2) < OUTPUT_LIMIT(FIXED_FIELD_BITS)) {
                addToTile(data, 0, FIXED_FIELD_BITS, column, field1);
                addToTile(data, 0, FIXED_FIELD_BITS, row, field2);
            }
            else {
                const int index1 = data.atom[column];
                const int index2 = data.atom[row];
                storeVector(field1, index1, fieldBuffers);
                storeVector(field2, index2, fieldBuffers);
                storeVector(field1, index1, fieldPolarBuffers);
                storeVector(field2, index2, fieldPolarBuffers);
            }
            if (hasExclusions && pScale != dScale) {
                real3 fieldPolar1, fieldPolar2;
                computeFixedFieldInteraction(atom1, atom2, delta, rInv, f.f1, f.f2, f.f3, x, expx, pScale, fieldPolar1, fieldPolar2);
                fieldPolar1 -= field1;
                fieldPolar2 -= field2;
                if (sumOfMagnitudes(fieldPolar1)+sumOfMagnitudes(fieldPolar2) < OUTPUT_LIMIT(FIXED_FIELD_BITS)) {
                    addToTile(data, 3, FIXED_FIELD_BITS, column, fieldPolar1);
                    addToTile(data, 3, FIXED_FIELD_BITS, row, fieldPolar2);
                }
                else {
                    storeVector(fieldPolar1, data.atom[column], fieldPolarBuffers);
                    storeVector(fieldPolar2, data.atom[row], fieldPolarBuffers);
                }
            }
        }
        __syncthreads();
        storeTile(data, 0, 0, 32-FIXED_FIELD_BITS, atom, fieldBuffers);
        storeTile(data, 0, 1, 32-FIXED_FIELD_BITS, atom, fieldPolarBuffers);
        // Do not use __syncthreads_or() to skip tiles whose differences all are zero.  For compute capability 12.0 the compiler
        // of CUDA 12.8 duplicates it into a branch, and the kernel fails with CUDA_ERROR_ILLEGAL_INSTRUCTION.
        if (hasExclusions)
            storeTile(data, 3, 1, 32-FIXED_FIELD_BITS, atom, fieldPolarBuffers);
    }
}

/**
 * Compute the field produced by the induced dipoles.
 */
KERNEL void computeCompactInducedField(mm_ulong* __restrict__ fieldBuffers, mm_ulong* __restrict__ fieldPolarBuffers, const float4* __restrict__ posDamp,
        const float2* __restrict__ dampingAndThole, const real* __restrict__ inducedDipole, const real* __restrict__ inducedDipolePolar,
        TILE_PARAMETERS RADIAL_TABLE STORED_PAIR_PARAMETERS) {
    BEGIN_STORED_TILES(3, 6, NULL, [&](int index, int i) {
            if (i == 0)
                return posDamp[index];
            if (i == 1)
                return make_float4(inducedDipole[3*index], inducedDipole[3*index+1], inducedDipole[3*index+2], dampingAndThole[index].y);
            return make_float4(inducedDipolePolar[3*index], inducedDipolePolar[3*index+1], inducedDipolePolar[3*index+2], 0);
        })
    BEGIN_STORED_PAIRS([&](real r, real rInv) {
            real x, expx;
            computeTholeDamping(r, pos1.w*pos2.w, min(data.input[1][column].w, data.input[1][row].w), x, expx);
            RadialFunctions f;
            COMPUTE_FIELD_FUNCTIONS(r, f);
            return computeInducedFieldCoefficients(rInv, f.f1, f.f2, x, expx);
        })
            const real3 dipole1 = trimTo3(data.input[1][column]), dipole2 = trimTo3(data.input[1][row]);
            const real3 dipolePolar1 = trimTo3(data.input[2][column]), dipolePolar2 = trimTo3(data.input[2][row]);
            const real3 field1 = coefficients.x*dipole2 + (coefficients.y*dot(delta, dipole2))*delta;
            const real3 fieldPolar1 = coefficients.x*dipolePolar2 + (coefficients.y*dot(delta, dipolePolar2))*delta;
            const real3 field2 = coefficients.x*dipole1 + (coefficients.y*dot(delta, dipole1))*delta;
            const real3 fieldPolar2 = coefficients.x*dipolePolar1 + (coefficients.y*dot(delta, dipolePolar1))*delta;
            if (sumOfMagnitudes(field1)+sumOfMagnitudes(fieldPolar1)+sumOfMagnitudes(field2)+sumOfMagnitudes(fieldPolar2) < OUTPUT_LIMIT(INDUCED_FIELD_BITS)) {
                addToTile(data, 0, INDUCED_FIELD_BITS, column, field1);
                addToTile(data, 0, INDUCED_FIELD_BITS, row, field2);
                addToTile(data, 3, INDUCED_FIELD_BITS, column, fieldPolar1);
                addToTile(data, 3, INDUCED_FIELD_BITS, row, fieldPolar2);
            }
            else {
                const int atom1 = data.atom[column];
                const int atom2 = data.atom[row];
                storeVector(field1, atom1, fieldBuffers);
                storeVector(field2, atom2, fieldBuffers);
                storeVector(fieldPolar1, atom1, fieldPolarBuffers);
                storeVector(fieldPolar2, atom2, fieldPolarBuffers);
            }
        }
        __syncthreads();
        storeTile(data, 0, 0, 32-INDUCED_FIELD_BITS, atom, fieldBuffers);
        storeTile(data, 3, 1, 32-INDUCED_FIELD_BITS, atom, fieldPolarBuffers);
    }
}

/**
 * Compute the forces, torques, and energy.
 */
KERNEL void computeCompactElectrostatics(mm_ulong* __restrict__ forceBuffers, mm_ulong* __restrict__ torqueBuffers, mixed* __restrict__ energyBuffer,
        const float4* __restrict__ posDamp, const float4* __restrict__ moments, const real* __restrict__ inducedDipole,
        const real* __restrict__ inducedDipolePolar, const uint2* __restrict__ covalentFlags, const unsigned int* __restrict__ polarizationGroupFlags,
        TILE_PARAMETERS RADIAL_TABLE) {
#ifdef INCLUDE_ENERGY
    mixed energy = 0;
#endif
    BEGIN_TILES(5, 6, NULL, [&](int index, int i) {
            if (i == 0)
                return posDamp[index];
            if (i < 3)
                return moments[3*index+i-1];
            const float2 last = *((const float2*) &moments[3*index+2]);
            if (i == 3)
                return make_float4(inducedDipole[3*index], inducedDipole[3*index+1], inducedDipole[3*index+2], last.x);
            return make_float4(inducedDipolePolar[3*index], inducedDipolePolar[3*index+1], inducedDipolePolar[3*index+2], last.y);
        })
#if !defined(USE_ESP) || (defined(INCLUDE_ENERGY) && !defined(AMOEBA_ESP_SKIP_SELF))
        if (atom.isDiagonal && threadIdx.x < TILE_SIZE && atom.index < NUM_ATOMS) {
            // Every atom is in exactly one tile on the diagonal, so add the self interactions there.

            const float4 dipole = data.input[1][atom.slot], quadrupole = data.input[2][atom.slot];
            const float4 induced = data.input[3][atom.slot], inducedPolar = data.input[4][atom.slot];
            const real charge = inducedPolar.w;
#ifdef USE_ESP
            energy -= (ENERGY_SCALE_FACTOR*ESP_SELF_CHARGE_SCALE)*charge*charge;
#else
            const real3 totalInduced = trimTo3(induced)+trimTo3(inducedPolar);
            const real alpha2 = EWALD_ALPHA*EWALD_ALPHA;
#ifdef INCLUDE_ENERGY
            const real qZZ = quadrupole.x+quadrupole.w;
            const real quadrupole2 = 6*(quadrupole.x*quadrupole.x + quadrupole.w*quadrupole.w + qZZ*qZZ +
                    2*(quadrupole.y*quadrupole.y + quadrupole.z*quadrupole.z + induced.w*induced.w));
            energy -= (ENERGY_SCALE_FACTOR*EWALD_ALPHA/SQRT_PI)*(charge*charge +
                    (2/(real) 3)*alpha2*dot(trimTo3(dipole), trimTo3(dipole)+0.5f*totalInduced) + (4/(real) 15)*alpha2*alpha2*quadrupole2);
#endif
            storeVector((ENERGY_SCALE_FACTOR*(2/(real) 3)*EWALD_ALPHA/SQRT_PI)*alpha2*cross(trimTo3(dipole), totalInduced), atom.index, torqueBuffers);
#endif
        }
#endif
    BEGIN_PAIRS()
            const float4 dipole1 = data.input[1][column], dipole2 = data.input[1][row];
            const float4 induced1 = data.input[3][column], induced2 = data.input[3][row];
            const float4 inducedPolar1 = data.input[4][column], inducedPolar2 = data.input[4][row];
            const MultipoleAtom atom1 = getMultipoleAtom(dipole1, data.input[2][column], induced1.w, inducedPolar1.w);
            const MultipoleAtom atom2 = getMultipoleAtom(dipole2, data.input[2][row], induced2.w, inducedPolar2.w);
            real x, expx;
            computeTholeDamping(r, pos1.w*pos2.w, min(dipole1.w, dipole2.w), x, expx);
            RadialFunctions f;
            COMPUTE_FORCE_FUNCTIONS(r, f);
            real3 force, torque1, torque2;
            real pairEnergy = 0;
            if (hasExclusions) {
                const int index = tile*TILE_SIZE+row-TILE_SIZE;
                float dScale, pScale, mScale;
                getScaleFactors(covalentFlags[index], polarizationGroupFlags[index], column, dScale, pScale, mScale);
                computeMultipoleInteraction<true>(atom1, atom2, trimTo3(induced1), trimTo3(inducedPolar1), trimTo3(induced2), trimTo3(inducedPolar2),
                        delta, rInv, f.f0, f.f1, f.f2, f.f3, f.f4, f.f5, x, expx, dScale, pScale, mScale, force, torque1, torque2, pairEnergy);
            }
            else
                computeMultipoleInteraction<false>(atom1, atom2, trimTo3(induced1), trimTo3(inducedPolar1), trimTo3(induced2), trimTo3(inducedPolar2),
                        delta, rInv, f.f0, f.f1, f.f2, f.f3, f.f4, f.f5, x, expx, 1, 1, 1, force, torque1, torque2, pairEnergy);
            force *= ENERGY_SCALE_FACTOR;
            torque1 *= ENERGY_SCALE_FACTOR;
            torque2 *= ENERGY_SCALE_FACTOR;
#ifdef INCLUDE_ENERGY
            energy += ENERGY_SCALE_FACTOR*pairEnergy;
#endif
            if (sumOfMagnitudes(force) < OUTPUT_LIMIT(FORCE_BITS) && sumOfMagnitudes(torque1)+sumOfMagnitudes(torque2) < OUTPUT_LIMIT(TORQUE_BITS)) {
                addToTile(data, 0, FORCE_BITS, column, force);
                addToTile(data, 0, FORCE_BITS, row, -force);
                addToTile(data, 3, TORQUE_BITS, column, torque1);
                addToTile(data, 3, TORQUE_BITS, row, torque2);
            }
            else {
                const int index1 = data.atom[column];
                const int index2 = data.atom[row];
                storeVector(force, index1, forceBuffers);
                storeVector(-force, index2, forceBuffers);
                storeVector(torque1, index1, torqueBuffers);
                storeVector(torque2, index2, torqueBuffers);
            }
        }
        __syncthreads();
        storeTile(data, 0, 0, 32-FORCE_BITS, atom, forceBuffers);
        storeTile(data, 3, 1, 32-TORQUE_BITS, atom, torqueBuffers);
    }
#ifdef INCLUDE_ENERGY
    energyBuffer[GLOBAL_ID] += energy;
#endif
}

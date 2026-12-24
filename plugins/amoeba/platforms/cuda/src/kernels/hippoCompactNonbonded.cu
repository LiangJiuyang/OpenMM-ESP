// Kernels for computing HippoNonbondedForce's pair interactions with the method described in compactTiles.cu.

// The outputs have FORCE_BITS and TORQUE_BITS fractional bits.  An atom of a tile receives at most 32 values, so sums
// cannot overflow if every value is below the corresponding limit.

#define FORCE_BITS 13
#define TORQUE_BITS 16
#define FORCE_LIMIT ((real) (1<<(26-FORCE_BITS)))
#define TORQUE_LIMIT ((real) (1<<(26-TORQUE_BITS)))
#define NUM_EXTRAPOLATED (MAX_EXTRAPOLATION_ORDER-1)
#define FIRST_EXTRAPOLATED 23

// Declare the variables used by hippoPairInteraction.cu for one of the two atoms.

#define LOAD_ATOM(N, index, pos) \
    float4 record##N[HIPPO_RECORD_SIZE]; \
    for (int i = 1; i < HIPPO_RECORD_SIZE; i++) \
        record##N[i] = data.input[i][index]; \
    const real coreCharge##N = pos.w; \
    const real3 dipole##N = make_real3(record##N[1].x, record##N[1].y, record##N[1].z); \
    const real valenceCharge##N = record##N[1].w; \
    const real qXX##N = record##N[2].x, qXY##N = record##N[2].y, qXZ##N = record##N[2].z, qYY##N = record##N[2].w; \
    const real3 inducedDipole##N = make_real3(record##N[3].x, record##N[3].y, record##N[3].z); \
    const real qYZ##N = record##N[3].w; \
    const real alpha##N = record##N[4].x, epsilon##N = record##N[4].y, damping##N = record##N[4].z, c6##N = record##N[4].w; \
    const real pauliK##N = record##N[5].x, pauliQ##N = record##N[5].y, pauliAlpha##N = record##N[5].z; \
    real3 extrapolated##N[NUM_EXTRAPOLATED+1]; \
    for (int i = 0; i < NUM_EXTRAPOLATED; i++) { \
        const int k = FIRST_EXTRAPOLATED+3*i; \
        extrapolated##N[i] = make_real3(((float*) &record##N[k/4])[k%4], ((float*) &record##N[(k+1)/4])[(k+1)%4], ((float*) &record##N[(k+2)/4])[(k+2)%4]); \
    }

/**
 * Collect everything the pair interaction depends on into one contiguous record per atom.
 */
KERNEL void packHippoAtoms(const real4* __restrict__ posq, const real* __restrict__ coreCharge, const real* __restrict__ valenceCharge,
        const real* __restrict__ alpha, const real* __restrict__ epsilon, const real* __restrict__ damping, const real* __restrict__ c6,
        const real* __restrict__ pauliK, const real* __restrict__ pauliQ, const real* __restrict__ pauliAlpha, const real* __restrict__ dipole,
        const real* __restrict__ inducedDipole, const real* __restrict__ qXX, const real* __restrict__ qXY, const real* __restrict__ qXZ,
        const real* __restrict__ qYY, const real* __restrict__ qYZ, const real* __restrict__ extrapolatedDipole,
        float4* __restrict__ atomData) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const real4 pos = posq[atom];
        float4 record[HIPPO_RECORD_SIZE];
        record[0] = make_float4(pos.x, pos.y, pos.z, coreCharge[atom]);
        record[1] = make_float4(dipole[3*atom], dipole[3*atom+1], dipole[3*atom+2], valenceCharge[atom]);
        record[2] = make_float4(qXX[atom], qXY[atom], qXZ[atom], qYY[atom]);
        record[3] = make_float4(inducedDipole[3*atom], inducedDipole[3*atom+1], inducedDipole[3*atom+2], qYZ[atom]);
        record[4] = make_float4(alpha[atom], epsilon[atom], damping[atom], c6[atom]);
        record[5] = make_float4(pauliK[atom], pauliQ[atom], pauliAlpha[atom], 0);
        #pragma unroll
        for (int i = 6; i < HIPPO_RECORD_SIZE; i++)
            record[i] = make_float4(0);
        #pragma unroll
        for (int i = 0; i < 3*NUM_EXTRAPOLATED; i++)
            ((float*) record)[FIRST_EXTRAPOLATED+i] = extrapolatedDipole[3*(i/3*NUM_ATOMS+atom)+i%3];
        #pragma unroll
        for (int i = 0; i < HIPPO_RECORD_SIZE; i++)
            atomData[atom*HIPPO_RECORD_SIZE+i] = record[i];
    }
}

/**
 * Compute the interactions.
 */
KERNEL MIN_CONCURRENT_BLOCKS(3) void computeCompactNonbonded(mm_ulong* __restrict__ forceBuffers, mm_ulong* __restrict__ torqueBuffers,
        mixed* __restrict__ energyBuffer, const float4* __restrict__ atomData, TILE_PARAMETERS TABLE_PARAMETERS) {
    mixed energy = 0;
    BEGIN_TILES(HIPPO_RECORD_SIZE, 6, exclusions, [&](int index, int i) { return atomData[index*HIPPO_RECORD_SIZE+i]; })
    BEGIN_PAIRS()
            LOAD_ATOM(1, column, pos1)
            LOAD_ATOM(2, row, pos2)
            real3 tempForce = make_real3(0);
            real3 tempTorque1 = make_real3(0);
            real3 tempTorque2 = make_real3(0);
            real tempEnergy = 0;
            {
                COMPUTE_INTERACTION
            }
#ifdef INCLUDE_ENERGY
            energy += tempEnergy;
#endif
            if (sumOfMagnitudes(tempForce) < FORCE_LIMIT && sumOfMagnitudes(tempTorque1)+sumOfMagnitudes(tempTorque2) < TORQUE_LIMIT) {
                addToTile(data, 0, FORCE_BITS, column, tempForce);
                addToTile(data, 0, FORCE_BITS, row, -tempForce);
                addToTile(data, 3, TORQUE_BITS, column, tempTorque1);
                addToTile(data, 3, TORQUE_BITS, row, tempTorque2);
            }
            else {
                const int atom1 = data.atom[column];
                const int atom2 = data.atom[row];
                storeVector(tempForce, atom1, forceBuffers);
                storeVector(-tempForce, atom2, forceBuffers);
                storeVector(tempTorque1, atom1, torqueBuffers);
                storeVector(tempTorque2, atom2, torqueBuffers);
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

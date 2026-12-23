#define WARPS_PER_GROUP (THREAD_BLOCK_SIZE/TILE_SIZE)

#if defined(USE_HIP)
    #define ALIGN alignas(16)
#else
    #define ALIGN
#endif

#ifndef AMOEBA_DEBUG_DIRECT_KEEP_PERM
    #define AMOEBA_DEBUG_DIRECT_KEEP_PERM 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_INDUCED
    #define AMOEBA_DEBUG_DIRECT_KEEP_INDUCED 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_CC
    #define AMOEBA_DEBUG_DIRECT_KEEP_CC 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_CD
    #define AMOEBA_DEBUG_DIRECT_KEEP_CD 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_DD
    #define AMOEBA_DEBUG_DIRECT_KEEP_DD 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_CQ
    #define AMOEBA_DEBUG_DIRECT_KEEP_CQ 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_DQ
    #define AMOEBA_DEBUG_DIRECT_KEEP_DQ 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_QQ
    #define AMOEBA_DEBUG_DIRECT_KEEP_QQ 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_TARGET_CHARGE
    #define AMOEBA_DEBUG_DIRECT_KEEP_TARGET_CHARGE 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_TARGET_DIPOLE
    #define AMOEBA_DEBUG_DIRECT_KEEP_TARGET_DIPOLE 1
#endif
#ifndef AMOEBA_DEBUG_DIRECT_KEEP_TARGET_QUAD
    #define AMOEBA_DEBUG_DIRECT_KEEP_TARGET_QUAD 1
#endif
#if defined(AMOEBA_DEBUG_DIRECT_DECOMP) || defined(AMOEBA_DEBUG_DIRECT_FORCE_DECOMP)
    #define AMOEBA_DEBUG_DIRECT_DECOMP_CC 0
    #define AMOEBA_DEBUG_DIRECT_DECOMP_CD 1
    #define AMOEBA_DEBUG_DIRECT_DECOMP_DD 2
    #define AMOEBA_DEBUG_DIRECT_DECOMP_CQ 3
    #define AMOEBA_DEBUG_DIRECT_DECOMP_DQ 4
    #define AMOEBA_DEBUG_DIRECT_DECOMP_QQ 5
    #define AMOEBA_DEBUG_DIRECT_DECOMP_SELF 6
    #define AMOEBA_DEBUG_DIRECT_DECOMP_CHANNELS 7
#endif

typedef struct ALIGN {
    real3 pos;
    real q;
    real3 force, torque, inducedDipole, inducedDipolePolar, sphericalDipole;
    float thole, damp;
#ifdef INCLUDE_QUADRUPOLES
    real sphericalQuadrupole[5];
#endif
} AtomData;

#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
DEVICE mixed computeDirectEnergyFromFields(real q1, const real3& dipole1, const real* quadrupole1, const real* Vij,
        real q2, const real3& dipole2, const real* quadrupole2, const real* Vji) {
    return q1*Vij[0] + dipole1.x*Vij[1] + dipole1.y*Vij[2] + dipole1.z*Vij[3] +
            quadrupole1[0]*Vij[4] + quadrupole1[1]*Vij[5] + quadrupole1[2]*Vij[6] + quadrupole1[3]*Vij[7] + quadrupole1[4]*Vij[8] +
            q2*Vji[0] + dipole2.x*Vji[1] + dipole2.y*Vji[2] + dipole2.z*Vji[3] +
            quadrupole2[0]*Vji[4] + quadrupole2[1]*Vji[5] + quadrupole2[2]*Vji[6] + quadrupole2[3]*Vji[7] + quadrupole2[4]*Vji[8];
}

DEVICE void accumulateDirectEnergyDelta(mixed* RESTRICT debugDirectEnergy, int channel, mixed* runningEnergy,
        float forceFactor, real q1, const real3& dipole1, const real* quadrupole1, const real* Vij,
        real q2, const real3& dipole2, const real* quadrupole2, const real* Vji) {
    mixed current = (mixed) (0.5f*forceFactor*computeDirectEnergyFromFields(q1, dipole1, quadrupole1, Vij, q2, dipole2, quadrupole2, Vji));
    debugDirectEnergy[channel] += current-*runningEnergy;
    *runningEnergy = current;
}
#endif

#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
DEVICE real3 computeDirectForceFromFields(real q1, const real3& rotatedDipole1, const real* rotatedQuadrupole1,
        real q2, const real3& rotatedDipole2, const real* rotatedQuadrupole2,
        real rInv,
        const real3& qiUindI, const real3& qiUinpI, const real3& qiUindJ, const real3& qiUinpJ,
        const real* Vij, const real* Vji, const real* VijR, const real* VjiR,
        const real* Vijp, const real* Vijd, const real* Vjip, const real* Vjid,
        const real qiRotationMatrix[3][3]) {
    const real sqrtThree = SQRT((real) 3);
    real fIZ = q1*VijR[0] + rotatedDipole1.x*VijR[1] + rotatedDipole1.y*VijR[2] + rotatedDipole1.z*VijR[3] +
            rotatedQuadrupole1[0]*VijR[4] + rotatedQuadrupole1[1]*VijR[5] + rotatedQuadrupole1[2]*VijR[6] +
            rotatedQuadrupole1[3]*VijR[7] + rotatedQuadrupole1[4]*VijR[8];
    real fJZ = q2*VjiR[0] + rotatedDipole2.x*VjiR[1] + rotatedDipole2.y*VjiR[2] + rotatedDipole2.z*VjiR[3] +
            rotatedQuadrupole2[0]*VjiR[4] + rotatedQuadrupole2[1]*VjiR[5] + rotatedQuadrupole2[2]*VjiR[6] +
            rotatedQuadrupole2[3]*VjiR[7] + rotatedQuadrupole2[4]*VjiR[8];
    real EIX = rotatedDipole1.z*Vij[1] - rotatedDipole1.x*Vij[3] + sqrtThree*rotatedQuadrupole1[2]*Vij[4] + rotatedQuadrupole1[4]*Vij[5] - (sqrtThree*rotatedQuadrupole1[0]+rotatedQuadrupole1[3])*Vij[6] + rotatedQuadrupole1[2]*Vij[7] - rotatedQuadrupole1[1]*Vij[8];
    real EIY = -rotatedDipole1.y*Vij[1] + rotatedDipole1.x*Vij[2] - sqrtThree*rotatedQuadrupole1[1]*Vij[4] + (sqrtThree*rotatedQuadrupole1[0]-rotatedQuadrupole1[3])*Vij[5] - rotatedQuadrupole1[4]*Vij[6] + rotatedQuadrupole1[1]*Vij[7] + rotatedQuadrupole1[2]*Vij[8];
    real EJX = rotatedDipole2.z*Vji[1] - rotatedDipole2.x*Vji[3] + sqrtThree*rotatedQuadrupole2[2]*Vji[4] + rotatedQuadrupole2[4]*Vji[5] - (sqrtThree*rotatedQuadrupole2[0]+rotatedQuadrupole2[3])*Vji[6] + rotatedQuadrupole2[2]*Vji[7] - rotatedQuadrupole2[1]*Vji[8];
    real EJY = -rotatedDipole2.y*Vji[1] + rotatedDipole2.x*Vji[2] - sqrtThree*rotatedQuadrupole2[1]*Vji[4] + (sqrtThree*rotatedQuadrupole2[0]-rotatedQuadrupole2[3])*Vji[5] - rotatedQuadrupole2[4]*Vji[6] + rotatedQuadrupole2[1]*Vji[7] + rotatedQuadrupole2[2]*Vji[8];
    real iEIX = qiUinpI.z*Vijp[0] + qiUindI.z*Vijd[0] - qiUinpI.x*Vijp[2] - qiUindI.x*Vijd[2];
    real iEJX = qiUinpJ.z*Vjip[0] + qiUindJ.z*Vjid[0] - qiUinpJ.x*Vjip[2] - qiUindJ.x*Vjid[2];
    real iEIY = qiUinpI.x*Vijp[1] + qiUindI.x*Vijd[1] - qiUinpI.y*Vijp[0] - qiUindI.y*Vijd[0];
    real iEJY = qiUinpJ.x*Vjip[1] + qiUindJ.x*Vjid[1] - qiUinpJ.y*Vjip[0] - qiUindJ.y*Vjid[0];
    real qiForce[3] = {rInv*(EIY+EJY+iEIY+iEJY), -rInv*(EIX+EJX+iEIX+iEJX), -(fJZ+fIZ)};
    return make_real3(qiRotationMatrix[1][1]*qiForce[0] + qiRotationMatrix[2][1]*qiForce[1] + qiRotationMatrix[0][1]*qiForce[2],
                      qiRotationMatrix[1][2]*qiForce[0] + qiRotationMatrix[2][2]*qiForce[1] + qiRotationMatrix[0][2]*qiForce[2],
                      qiRotationMatrix[1][0]*qiForce[0] + qiRotationMatrix[2][0]*qiForce[1] + qiRotationMatrix[0][0]*qiForce[2]);
}

DEVICE void accumulateDirectForceDelta(GLOBAL mm_ulong* RESTRICT debugDirectForce, int channel, int atom1, int atom2,
        float forceFactor, const real3& currentForce, real3* runningForce) {
    real3 delta = make_real3(-(real) ENERGY_SCALE_FACTOR*(currentForce.x-runningForce->x),
                             -(real) ENERGY_SCALE_FACTOR*(currentForce.y-runningForce->y),
                             -(real) ENERGY_SCALE_FACTOR*(currentForce.z-runningForce->z));
    *runningForce = currentForce;
    int base = channel*3*PADDED_NUM_ATOMS;
    ATOMIC_ADD(&debugDirectForce[base+atom1], (mm_ulong) realToFixedPoint(delta.x));
    ATOMIC_ADD(&debugDirectForce[base+PADDED_NUM_ATOMS+atom1], (mm_ulong) realToFixedPoint(delta.y));
    ATOMIC_ADD(&debugDirectForce[base+2*PADDED_NUM_ATOMS+atom1], (mm_ulong) realToFixedPoint(delta.z));
    if (forceFactor == 1 && atom2 >= 0) {
        ATOMIC_ADD(&debugDirectForce[base+atom2], (mm_ulong) realToFixedPoint(-delta.x));
        ATOMIC_ADD(&debugDirectForce[base+PADDED_NUM_ATOMS+atom2], (mm_ulong) realToFixedPoint(-delta.y));
        ATOMIC_ADD(&debugDirectForce[base+2*PADDED_NUM_ATOMS+atom2], (mm_ulong) realToFixedPoint(-delta.z));
    }
}
#endif

inline DEVICE AtomData loadAtomData(int atom, GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT sphericalDipole,
            GLOBAL const real* RESTRICT sphericalQuadrupole, GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT inducedDipolePolar,
            GLOBAL const float2* RESTRICT dampingAndThole) {
    AtomData data;
    real4 atomPosq = posq[atom];
    data.pos = make_real3(atomPosq.x, atomPosq.y, atomPosq.z);
    data.q = atomPosq.w;
    data.sphericalDipole.x = sphericalDipole[atom*3];
    data.sphericalDipole.y = sphericalDipole[atom*3+1];
    data.sphericalDipole.z = sphericalDipole[atom*3+2];
#ifdef INCLUDE_QUADRUPOLES
    data.sphericalQuadrupole[0] = sphericalQuadrupole[atom*5];
    data.sphericalQuadrupole[1] = sphericalQuadrupole[atom*5+1];
    data.sphericalQuadrupole[2] = sphericalQuadrupole[atom*5+2];
    data.sphericalQuadrupole[3] = sphericalQuadrupole[atom*5+3];
    data.sphericalQuadrupole[4] = sphericalQuadrupole[atom*5+4];
#endif
    data.inducedDipole = make_real3(inducedDipole[3*atom], inducedDipole[3*atom+1], inducedDipole[3*atom+2]);
    data.inducedDipolePolar = make_real3(inducedDipolePolar[3*atom], inducedDipolePolar[3*atom+1], inducedDipolePolar[3*atom+2]);
    float2 temp = dampingAndThole[atom];
    data.damp = temp.x;
    data.thole = temp.y;
    return data;
}

DEVICE real computeDScaleFactor(unsigned int polarizationGroup, int index) {
    return (polarizationGroup & 1<<index ? 0 : 1);
}

DEVICE float computeMScaleFactor(uint2 covalent, int index) {
    int mask = 1<<index;
    bool x = (covalent.x & mask);
    bool y = (covalent.y & mask);
    return (x ? (y ? 0.0f : 0.4f) : (y ? 0.8f : 1.0f));
}

DEVICE float computePScaleFactor(uint2 covalent, unsigned int polarizationGroup, int index) {
    int mask = 1<<index;
    bool x = (covalent.x & mask);
    bool y = (covalent.y & mask);
    bool p = (polarizationGroup & mask);
    return (x && y ? 0.0f : (x && p ? 0.5f : 1.0f));
}

#ifdef USE_ESP
inline DEVICE real lookupEspScale(real r, GLOBAL const float* RESTRICT table) {
    if (!(r >= 0))
        return 0;
    real x = r*(real) ESP_REAL_INV_DX;
    int index = (int) floor(x);
    index = max(0, min(ESP_REAL_NUM_TABLE_POINTS-1, index));
    real t = x-index;
    real y0 = table[index];
    real y1 = table[index+1];
    return y0 + t*(y1-y0);
}
#ifdef AMOEBA_ESP_DIRECT_POLY_BN123
inline DEVICE real evalEspDirectPolyScale(real r, GLOBAL const real* RESTRICT coeffs) {
    if (!(r >= 0))
        return 0;
    real x = r*(real) ESP_DIRECT_POLY_INV_CUTOFF;
    if (x >= 1)
        return 0;
#if ESP_DIRECT_POLY_NUM_SEGMENTS == 1
    real t = x;
    GLOBAL const real* RESTRICT segmentCoeffs = coeffs;
#else
    real scaled = x*(real) ESP_DIRECT_POLY_NUM_SEGMENTS;
    int segment = (int) floor(scaled);
    segment = max(0, min(ESP_DIRECT_POLY_NUM_SEGMENTS-1, segment));
    real t = scaled-segment;
    GLOBAL const real* RESTRICT segmentCoeffs = coeffs + segment*ESP_DIRECT_POLY_ORDER;
#endif
#ifdef AMOEBA_ESP_DIRECT_POLY_CHEBYSHEV
    real u = 2*t-1;
    real b1 = 0;
    real b2 = 0;
    for (int i = ESP_DIRECT_POLY_ORDER-1; i >= 1; --i) {
        real b0 = 2*u*b1 - b2 + segmentCoeffs[i];
        b2 = b1;
        b1 = b0;
    }
    return u*b1 - b2 + segmentCoeffs[0];
#else
    real value = segmentCoeffs[0];
    for (int i = 1; i < ESP_DIRECT_POLY_ORDER; i++)
        value = value*t + segmentCoeffs[i];
    return value;
#endif
}
#endif
#ifdef AMOEBA_ESP_DIRECT_POLY_BN123_PACKED
#ifdef AMOEBA_ESP_DIRECT_POLY_INLINE_PACKED_BN123
static const real espDirectPolyInlinePackedCoeffs[ESP_DIRECT_POLY_ORDER*3] = {ESP_DIRECT_POLY_INLINE_PACKED_BN123_VALUES};
#endif
inline DEVICE void evalEspDirectPolyScaleBn123(real r, GLOBAL const real* RESTRICT coeffs, real* RESTRICT bn1, real* RESTRICT bn2, real* RESTRICT bn3) {
    if (!(r >= 0)) {
        *bn1 = 0;
        *bn2 = 0;
        *bn3 = 0;
        return;
    }
    real x = r*(real) ESP_DIRECT_POLY_INV_CUTOFF;
    if (x >= 1) {
        *bn1 = 0;
        *bn2 = 0;
        *bn3 = 0;
        return;
    }
#if ESP_DIRECT_POLY_NUM_SEGMENTS == 1
    real t = x;
    #ifdef AMOEBA_ESP_DIRECT_POLY_INLINE_PACKED_BN123
    const real* RESTRICT segmentCoeffs = espDirectPolyInlinePackedCoeffs;
    #else
    GLOBAL const real* RESTRICT segmentCoeffs = coeffs;
    #endif
#else
    real scaled = x*(real) ESP_DIRECT_POLY_NUM_SEGMENTS;
    int segment = (int) floor(scaled);
    segment = max(0, min(ESP_DIRECT_POLY_NUM_SEGMENTS-1, segment));
    real t = scaled-segment;
    GLOBAL const real* RESTRICT segmentCoeffs = coeffs + segment*ESP_DIRECT_POLY_ORDER*3;
#endif
#ifdef AMOEBA_ESP_DIRECT_POLY_CHEBYSHEV
    real u = 2*t-1;
    real b11 = 0, b12 = 0;
    real b21 = 0, b22 = 0;
    real b31 = 0, b32 = 0;
    real c10 = segmentCoeffs[0];
    real c20 = segmentCoeffs[1];
    real c30 = segmentCoeffs[2];
    const real* RESTRICT ck = segmentCoeffs + (ESP_DIRECT_POLY_ORDER-1)*3;
    for (int i = ESP_DIRECT_POLY_ORDER-1; i >= 1; --i) {
        real nb1 = 2*u*b11 - b12 + ck[0];
        real nb2 = 2*u*b21 - b22 + ck[1];
        real nb3 = 2*u*b31 - b32 + ck[2];
        b12 = b11; b11 = nb1;
        b22 = b21; b21 = nb2;
        b32 = b31; b31 = nb3;
        ck -= 3;
    }
    *bn1 = u*b11 - b12 + c10;
    *bn2 = u*b21 - b22 + c20;
    *bn3 = u*b31 - b32 + c30;
#else
    real v1 = segmentCoeffs[0];
    real v2 = segmentCoeffs[1];
    real v3 = segmentCoeffs[2];
    for (int i = 1; i < ESP_DIRECT_POLY_ORDER; i++) {
        segmentCoeffs += 3;
        v1 = v1*t + segmentCoeffs[0];
        v2 = v2*t + segmentCoeffs[1];
        v3 = v3*t + segmentCoeffs[2];
    }
    *bn1 = v1;
    *bn2 = v2;
    *bn3 = v3;
#endif
}
#endif
#endif

DEVICE void computeOneInteraction(AtomData* atom1, LOCAL_ARG AtomData* atom2, bool hasExclusions, float dScale, float pScale, float mScale, float forceFactor,
                                      mixed* energy, real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
                                      , mixed* RESTRICT debugDirectEnergy
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
                                      , GLOBAL mm_ulong* RESTRICT debugDirectForce, int atom1Index, int atom2Index
#endif
#ifdef USE_ESP
                                      , GLOBAL const float* RESTRICT espBn0EnergyTable, GLOBAL const float* RESTRICT espBn1ScaleTable,
                                      GLOBAL const float* RESTRICT espBn2ScaleTable, GLOBAL const float* RESTRICT espBn3ScaleTable,
                                      GLOBAL const float* RESTRICT espBn4ScaleTable, GLOBAL const float* RESTRICT espBn5ScaleTable
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123_PACKED
                                      , GLOBAL const real* RESTRICT espBn123DirectPolyPackedCoeffs
    #else
                                      , GLOBAL const real* RESTRICT espBn1DirectPolyCoeffs, GLOBAL const real* RESTRICT espBn2DirectPolyCoeffs,
                                      GLOBAL const real* RESTRICT espBn3DirectPolyCoeffs
    #endif
    #endif
#endif
                                      ) {
    // Compute the displacement.
    
    real3 delta;
    delta.x = atom2->pos.x - atom1->pos.x;
    delta.y = atom2->pos.y - atom1->pos.y;
    delta.z = atom2->pos.z - atom1->pos.z;
    APPLY_PERIODIC_TO_DELTA(delta)
    real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
    if (r2 > CUTOFF_SQUARED)
        return;

#ifdef AMOEBA_ESP_ANALYTIC_COULOMB
    real r = SQRT(r2);
    real rInv = RECIP(r);
#else
    real rInv = RSQRT(r2);
    real r = r2*rInv;
#endif

    // Rotate the various dipoles and quadrupoles.

    real qiRotationMatrix[3][3];
    buildQIRotationMatrix(delta, rInv, qiRotationMatrix);

    
    real3 qiUindI = 0.5f*make_real3(qiRotationMatrix[0][1]*atom1->inducedDipole.x + qiRotationMatrix[0][2]*atom1->inducedDipole.y + qiRotationMatrix[0][0]*atom1->inducedDipole.z,
                                    qiRotationMatrix[1][1]*atom1->inducedDipole.x + qiRotationMatrix[1][2]*atom1->inducedDipole.y + qiRotationMatrix[1][0]*atom1->inducedDipole.z,
                                    qiRotationMatrix[2][1]*atom1->inducedDipole.x + qiRotationMatrix[2][2]*atom1->inducedDipole.y + qiRotationMatrix[2][0]*atom1->inducedDipole.z);
    real3 qiUindJ = 0.5f*make_real3(qiRotationMatrix[0][1]*atom2->inducedDipole.x + qiRotationMatrix[0][2]*atom2->inducedDipole.y + qiRotationMatrix[0][0]*atom2->inducedDipole.z,
                                    qiRotationMatrix[1][1]*atom2->inducedDipole.x + qiRotationMatrix[1][2]*atom2->inducedDipole.y + qiRotationMatrix[1][0]*atom2->inducedDipole.z,
                                    qiRotationMatrix[2][1]*atom2->inducedDipole.x + qiRotationMatrix[2][2]*atom2->inducedDipole.y + qiRotationMatrix[2][0]*atom2->inducedDipole.z);
    real3 qiUinpI = 0.5f*make_real3(qiRotationMatrix[0][1]*atom1->inducedDipolePolar.x + qiRotationMatrix[0][2]*atom1->inducedDipolePolar.y + qiRotationMatrix[0][0]*atom1->inducedDipolePolar.z,
                                    qiRotationMatrix[1][1]*atom1->inducedDipolePolar.x + qiRotationMatrix[1][2]*atom1->inducedDipolePolar.y + qiRotationMatrix[1][0]*atom1->inducedDipolePolar.z,
                                    qiRotationMatrix[2][1]*atom1->inducedDipolePolar.x + qiRotationMatrix[2][2]*atom1->inducedDipolePolar.y + qiRotationMatrix[2][0]*atom1->inducedDipolePolar.z);
    real3 qiUinpJ = 0.5f*make_real3(qiRotationMatrix[0][1]*atom2->inducedDipolePolar.x + qiRotationMatrix[0][2]*atom2->inducedDipolePolar.y + qiRotationMatrix[0][0]*atom2->inducedDipolePolar.z,
                                    qiRotationMatrix[1][1]*atom2->inducedDipolePolar.x + qiRotationMatrix[1][2]*atom2->inducedDipolePolar.y + qiRotationMatrix[1][0]*atom2->inducedDipolePolar.z,
                                    qiRotationMatrix[2][1]*atom2->inducedDipolePolar.x + qiRotationMatrix[2][2]*atom2->inducedDipolePolar.y + qiRotationMatrix[2][0]*atom2->inducedDipolePolar.z);
    
    real3 rotatedDipole1 = rotateDipole(atom1->sphericalDipole, qiRotationMatrix);
    real3 rotatedDipole2 = rotateDipole(atom2->sphericalDipole, qiRotationMatrix);
    real rotatedQuadrupole1[] = {0, 0, 0, 0, 0};
    real rotatedQuadrupole2[] = {0, 0, 0, 0, 0};
#ifdef INCLUDE_QUADRUPOLES
    rotateQuadrupoles(qiRotationMatrix, atom1->sphericalQuadrupole, atom2->sphericalQuadrupole, rotatedQuadrupole1, rotatedQuadrupole2);
#endif    
    
    // The field derivatives at I due to permanent and induced moments on J, and vice-versa.
    // Also, their derivatives w.r.t. R, which are needed for force calculations
    real Vij[9], Vji[9], VjiR[9], VijR[9];
    // The field derivatives at I due to only permanent moments on J, and vice-versa.
    real Vijp[3], Vijd[3], Vjip[3], Vjid[3];
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    mixed debugDirectEnergyRunning = 0;
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
    real3 debugDirectForceRunning = make_real3(0);
#endif
    for (int i = 0; i < 9; i++) {
        Vij[i] = 0;
        Vji[i] = 0;
        VijR[i] = 0;
        VjiR[i] = 0;
    }
    for (int i = 0; i < 3; i++) {
        Vijp[i] = 0;
        Vijd[i] = 0;
        Vjip[i] = 0;
        Vjid[i] = 0;
    }
    real rInvVec[7];
#ifndef USE_ESP
    real alphaRVec[8], bVec[5];
#endif

    // The rInvVec array is defined such that the ith element is R^-i, with the
    // dieleectric constant folded in, to avoid conversions later.
    rInvVec[1] = rInv;
    for (int i = 2; i < 7; ++i)
        rInvVec[i] = rInvVec[i-1] * rInv;

    // (B) Optimization: skip the entire Ewald bVec / erf / EXP block in ESP
    // mode -- the ESP path uses the espS* values from precomputed tables and
    // never reads bVec/alphaRVec/X. Pre-B this block ran on every pair even in
    // ESP mode, costing ~2 transcendentals (EXP, erf) per pair plus the bVec
    // recurrence.
#ifndef USE_ESP
    // The alpharVec array is defined such that the ith element is (alpha R)^i,
    // where kappa (alpha in OpenMM parlance) is the Ewald attenuation parameter.
    real ralpha = EWALD_ALPHA*r;
    real exp2a = EXP(-(ralpha*ralpha));
#ifdef USE_DOUBLE_PRECISION
    const real erfAlphaR = erf(ralpha);
#else
    // This approximation for erfc is from Abramowitz and Stegun (1964) p. 299.  They cite the following as
    // the original source: C. Hastings, Jr., Approximations for Digital Computers (1955).  It has a maximum
    // error of 1.5e-7.

    const real t = RECIP(1.0f+0.3275911f*ralpha);
    const real erfAlphaR = 1-(0.254829592f+(-0.284496736f+(1.421413741f+(-1.453152027f+1.061405429f*t)*t)*t)*t)*t*exp2a;
#endif
    alphaRVec[1] = ralpha;
    for (int i = 2; i < 8; ++i)
        alphaRVec[i] = alphaRVec[i-1]*ralpha;
    real X = 2*exp2a/SQRT_PI;
    int doubleFactorial = 1, facCount = 1;
    real tmp = alphaRVec[1];
    bVec[1] = -erfAlphaR;
    for (int i = 2; i < 5; ++i) {
        bVec[i] = bVec[i-1] + tmp * X / (real)(doubleFactorial);
        facCount = facCount + 2;
        doubleFactorial = doubleFactorial * facCount;
        tmp *= 2*alphaRVec[2];
    }
#endif // !USE_ESP

    real dmp = atom1->damp*atom2->damp;
    real a = min(atom1->thole, atom2->thole);
    real u = r/dmp;
    real au3 = fabs(dmp) > 1.0e-5f ? a*u*u*u : 0;
    real expau3 = fabs(dmp) > 1.0e-5f ? EXP(-au3) : 0;
    real a2u6 = au3*au3;
    real a3u9 = a2u6*au3;
    // Thole damping factors for energies
    real thole_c  = 1 - expau3;
    real thole_d0 = 1 - expau3*(1 + 1.5f*au3);
    real thole_d1 = 1 - expau3;
    real thole_q0 = 1 - expau3*(1 + au3 + a2u6);
    real thole_q1 = 1 - expau3*(1 + au3);
    // Thole damping factors for derivatives
    real dthole_c  = 1 - expau3*(1 + 1.5f*au3);
    real dthole_d0 = 1 - expau3*(1 + au3 + 1.5f*a2u6);
    real dthole_d1 = 1 - expau3*(1 + au3);
    real dthole_q0 = 1 - expau3*(1 + au3 + 0.25f*a2u6 + 0.75f*a3u9);
    real dthole_q1 = 1 - expau3*(1 + au3 + 0.75f*a2u6);

    // Now we compute the (attenuated) Coulomb operator and its derivatives, contracted with
    // permanent moments and induced dipoles.  Note that the coefficient of the permanent force
    // terms is half of the expected value; this is because we compute the interaction of I with
    // the sum of induced and permanent moments on J, as well as the interaction of J with I's
    // permanent and induced moments; doing so double counts the permanent-permanent interaction.
    real ePermCoef, dPermCoef, eUIndCoef, dUIndCoef, eUInpCoef, dUInpCoef;

    // C-C terms (m=0)
#ifdef USE_ESP
    #ifdef AMOEBA_ESP_ANALYTIC_COULOMB
    #ifdef AMOEBA_ESP_COULOMB_SPLINE8
        mixed splineFar[6];
        hippoC5FarJets5(r, espBn1ScaleTable, splineFar);
        #define AMOEBA_C5_FAR(M) splineFar[M]
    #else
        #define AMOEBA_C5_FAR(M) hippoC3Far##M(r)
    #endif
    mixed power = r;
    const mixed radius2 = power*power;
    real espF0 = (real) ((mixed) 1-power*AMOEBA_C5_FAR(0));
    power *= radius2;
    real espF1 = (real) ((mixed) 1-power*AMOEBA_C5_FAR(1));
    power *= radius2;
    real espF2 = (real) ((mixed) 3-power*AMOEBA_C5_FAR(2));
    power *= radius2;
    real espF3 = (real) ((mixed) 15-power*AMOEBA_C5_FAR(3));
    power *= radius2;
    real espF4 = (real) ((mixed) 105-power*AMOEBA_C5_FAR(4));
    power *= radius2;
    real espF5 = (real) ((mixed) 945-power*AMOEBA_C5_FAR(5));
    #undef AMOEBA_C5_FAR
    #else
    real espF0 = lookupEspScale(r, espBn0EnergyTable);
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123_PACKED
    real espF1, espF2, espF3;
    evalEspDirectPolyScaleBn123(r, espBn123DirectPolyPackedCoeffs, &espF1, &espF2, &espF3);
    #else
    real espF1 = evalEspDirectPolyScale(r, espBn1DirectPolyCoeffs);
    real espF2 = evalEspDirectPolyScale(r, espBn2DirectPolyCoeffs);
    real espF3 = evalEspDirectPolyScale(r, espBn3DirectPolyCoeffs);
    #endif
    #else
    real espF1 = lookupEspScale(r, espBn1ScaleTable);
    real espF2 = lookupEspScale(r, espBn2ScaleTable);
    real espF3 = lookupEspScale(r, espBn3ScaleTable);
    #endif
    real espF4 = lookupEspScale(r, espBn4ScaleTable);
    real espF5 = lookupEspScale(r, espBn5ScaleTable);
    #endif
    // The radial scales include the full recurrence prefactors:
    // f2(0)=3, f3(0)=15, f4(0)=105, f5(0)=945.
    // The energy/force kernel expects the normalized radial scales whose
    // unsplit limits are all 1.
    real espS0 = espF0;
    real espS1 = espF1;
    real espS2 = espF2/(real) 3;
    real espS3 = espF3/(real) 15;
    real espS4 = espF4/(real) 105;
    real espS5 = espF5/(real) 945;
    real mScaleMinusOne = mScale-(real) 1;
    ePermCoef = rInvVec[1]*(mScale-(real) 1 + espS0);
    dPermCoef = -0.5f*(mScaleMinusOne + espS1)*rInvVec[2];
#else
    ePermCoef = rInvVec[1]*(mScale + bVec[2] - alphaRVec[1]*X);
    dPermCoef = -0.5f*(mScale + bVec[2])*rInvVec[2];
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_CC && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
    Vij[0]  = ePermCoef*atom2->q;
    Vji[0]  = ePermCoef*atom1->q;
    VijR[0] = dPermCoef*atom2->q;
    VjiR[0] = dPermCoef*atom1->q;
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_CC, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
    accumulateDirectForceDelta(debugDirectForce, AMOEBA_DEBUG_DIRECT_DECOMP_CC, atom1Index, atom2Index, forceFactor,
            computeDirectForceFromFields(atom1->q, rotatedDipole1, rotatedQuadrupole1, atom2->q, rotatedDipole2, rotatedQuadrupole2,
                    rInv, qiUindI, qiUinpI, qiUindJ, qiUinpJ, Vij, Vji, VijR, VjiR, Vijp, Vijd, Vjip, Vjid, qiRotationMatrix),
            &debugDirectForceRunning);
#endif

    // C-D and C-Uind terms (m=0)
#ifdef USE_ESP
    ePermCoef = rInvVec[2]*(mScaleMinusOne + espS1);
    eUIndCoef = rInvVec[2]*(pScale*thole_c-(real) 1 + espS1);
    eUInpCoef = rInvVec[2]*(dScale*thole_c-(real) 1 + espS1);
    dPermCoef = rInvVec[3]*((real) 0.5*(espS1-(real) 3*espS2) - mScaleMinusOne);
    dUIndCoef = rInvVec[3]*(espS1-(real) 3*espS2 - (real) 2*(pScale*dthole_c-(real) 1));
    dUInpCoef = rInvVec[3]*(espS1-(real) 3*espS2 - (real) 2*(dScale*dthole_c-(real) 1));
#else
    ePermCoef = rInvVec[2]*(mScale + bVec[2]);
    eUIndCoef = rInvVec[2]*(pScale*thole_c + bVec[2]);
    eUInpCoef = rInvVec[2]*(dScale*thole_c + bVec[2]);
    dPermCoef = -rInvVec[3]*(mScale + bVec[2] + alphaRVec[3]*X);
    dUIndCoef = -2*rInvVec[3]*(pScale*dthole_c + bVec[2] + alphaRVec[3]*X);
    dUInpCoef = -2*rInvVec[3]*(dScale*dthole_c + bVec[2] + alphaRVec[3]*X);
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_CD && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_CD && AMOEBA_DEBUG_DIRECT_KEEP_INDUCED)
    eUIndCoef = 0;
    dUIndCoef = 0;
    eUInpCoef = 0;
    dUInpCoef = 0;
#endif
    Vij[0]  += -(ePermCoef*rotatedDipole2.x + eUIndCoef*qiUindJ.x + eUInpCoef*qiUinpJ.x);
    Vji[1]   = -(ePermCoef*atom1->q);
    VijR[0] += -(dPermCoef*rotatedDipole2.x + dUIndCoef*qiUindJ.x + dUInpCoef*qiUinpJ.x);
    VjiR[1]  = -(dPermCoef*atom1->q);
    Vjip[0]  = -(eUInpCoef*atom1->q);
    Vjid[0]  = -(eUIndCoef*atom1->q);
    // D-C and Uind-C terms (m=0)
    Vij[1]   = ePermCoef*atom2->q;
    Vji[0]  += ePermCoef*rotatedDipole1.x + eUIndCoef*qiUindI.x + eUInpCoef*qiUinpI.x;
    VijR[1]  = dPermCoef*atom2->q;
    VjiR[0] += dPermCoef*rotatedDipole1.x + dUIndCoef*qiUindI.x + dUInpCoef*qiUinpI.x;
    Vijp[0]  = eUInpCoef*atom2->q;
    Vijd[0]  = eUIndCoef*atom2->q;
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_CD, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
    accumulateDirectForceDelta(debugDirectForce, AMOEBA_DEBUG_DIRECT_DECOMP_CD, atom1Index, atom2Index, forceFactor,
            computeDirectForceFromFields(atom1->q, rotatedDipole1, rotatedQuadrupole1, atom2->q, rotatedDipole2, rotatedQuadrupole2,
                    rInv, qiUindI, qiUinpI, qiUindJ, qiUinpJ, Vij, Vji, VijR, VjiR, Vijp, Vijd, Vjip, Vjid, qiRotationMatrix),
            &debugDirectForceRunning);
#endif

    // D-D and D-Uind terms (m=0)
    const real twoThirds = (real) 2/3;

#ifdef USE_ESP
    real ddLongScale = (real) 2*mScaleMinusOne + espF2 - espF1;
    real ddLongScaleUind = (real) 2*(pScale*thole_d0-(real) 1) + espF2 - espF1;
    real ddLongScaleUinp = (real) 2*(dScale*thole_d0-(real) 1) + espF2 - espF1;
    real ddLongDerScale = (real) 3*mScaleMinusOne + (real) 0.5*(espF3-(real) 3*espF2);
    real ddLongDerScaleUind = (real) 3*(pScale*dthole_d0-(real) 1) + (real) 0.5*(espF3-(real) 3*espF2);
    real ddLongDerScaleUinp = (real) 3*(dScale*dthole_d0-(real) 1) + (real) 0.5*(espF3-(real) 3*espF2);
    ePermCoef = -rInvVec[3]*ddLongScale;
    eUIndCoef = -rInvVec[3]*ddLongScaleUind;
    eUInpCoef = -rInvVec[3]*ddLongScaleUinp;
    dPermCoef = rInvVec[4]*ddLongDerScale;
    dUIndCoef = (real) 2*rInvVec[4]*ddLongDerScaleUind;
    dUInpCoef = (real) 2*rInvVec[4]*ddLongDerScaleUinp;
#else
    ePermCoef = -twoThirds*rInvVec[3]*(3*(mScale + bVec[3]) + alphaRVec[3]*X);
    eUIndCoef = -twoThirds*rInvVec[3]*(3*(pScale*thole_d0 + bVec[3]) + alphaRVec[3]*X);
    eUInpCoef = -twoThirds*rInvVec[3]*(3*(dScale*thole_d0 + bVec[3]) + alphaRVec[3]*X);
    dPermCoef = rInvVec[4]*(3*(mScale + bVec[3]) + 2*alphaRVec[5]*X);
    dUIndCoef = rInvVec[4]*(6*(pScale*dthole_d0 + bVec[3]) + 4*alphaRVec[5]*X);
    dUInpCoef = rInvVec[4]*(6*(dScale*dthole_d0 + bVec[3]) + 4*alphaRVec[5]*X);
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DD && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DD && AMOEBA_DEBUG_DIRECT_KEEP_INDUCED)
    eUIndCoef = 0;
    dUIndCoef = 0;
    eUInpCoef = 0;
    dUInpCoef = 0;
#endif
    Vij[1]  += ePermCoef*rotatedDipole2.x + eUIndCoef*qiUindJ.x + eUInpCoef*qiUinpJ.x;
    Vji[1]  += ePermCoef*rotatedDipole1.x + eUIndCoef*qiUindI.x + eUInpCoef*qiUinpI.x;
    VijR[1] += dPermCoef*rotatedDipole2.x + dUIndCoef*qiUindJ.x + dUInpCoef*qiUinpJ.x;
    VjiR[1] += dPermCoef*rotatedDipole1.x + dUIndCoef*qiUindI.x + dUInpCoef*qiUinpI.x;
    Vijp[0] += eUInpCoef*rotatedDipole2.x;
    Vijd[0] += eUIndCoef*rotatedDipole2.x;
    Vjip[0] += eUInpCoef*rotatedDipole1.x;
    Vjid[0] += eUIndCoef*rotatedDipole1.x;
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_DD, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
    accumulateDirectForceDelta(debugDirectForce, AMOEBA_DEBUG_DIRECT_DECOMP_DD, atom1Index, atom2Index, forceFactor,
            computeDirectForceFromFields(atom1->q, rotatedDipole1, rotatedQuadrupole1, atom2->q, rotatedDipole2, rotatedQuadrupole2,
                    rInv, qiUindI, qiUinpI, qiUindJ, qiUinpJ, Vij, Vji, VijR, VjiR, Vijp, Vijd, Vjip, Vjid, qiRotationMatrix),
            &debugDirectForceRunning);
#endif
    // D-D and D-Uind terms (m=1)

#ifdef USE_ESP
    ePermCoef = rInvVec[3]*(mScaleMinusOne + espS1);
    eUIndCoef = rInvVec[3]*(pScale*thole_d1-(real) 1 + espS1);
    eUInpCoef = rInvVec[3]*(dScale*thole_d1-(real) 1 + espS1);
    dPermCoef = -1.5f*rInvVec[4]*(mScaleMinusOne + espS2);
    dUIndCoef = -3*rInvVec[4]*(pScale*dthole_d1-(real) 1 + espS2);
    dUInpCoef = -3*rInvVec[4]*(dScale*dthole_d1-(real) 1 + espS2);
#else
    ePermCoef = rInvVec[3]*(mScale + bVec[3] - twoThirds*alphaRVec[3]*X);
    eUIndCoef = rInvVec[3]*(pScale*thole_d1 + bVec[3] - twoThirds*alphaRVec[3]*X);
    eUInpCoef = rInvVec[3]*(dScale*thole_d1 + bVec[3] - twoThirds*alphaRVec[3]*X);
    dPermCoef = -1.5f*rInvVec[4]*(mScale + bVec[3]);
    dUIndCoef = -3*rInvVec[4]*(pScale*dthole_d1 + bVec[3]);
    dUInpCoef = -3*rInvVec[4]*(dScale*dthole_d1 + bVec[3]);
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DD && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DD && AMOEBA_DEBUG_DIRECT_KEEP_INDUCED)
    eUIndCoef = 0;
    dUIndCoef = 0;
    eUInpCoef = 0;
    dUInpCoef = 0;
#endif
    Vij[2]  = ePermCoef*rotatedDipole2.y + eUIndCoef*qiUindJ.y + eUInpCoef*qiUinpJ.y;
    Vji[2]  = ePermCoef*rotatedDipole1.y + eUIndCoef*qiUindI.y + eUInpCoef*qiUinpI.y;
    VijR[2] = dPermCoef*rotatedDipole2.y + dUIndCoef*qiUindJ.y + dUInpCoef*qiUinpJ.y;
    VjiR[2] = dPermCoef*rotatedDipole1.y + dUIndCoef*qiUindI.y + dUInpCoef*qiUinpI.y;
    Vij[3]  = ePermCoef*rotatedDipole2.z + eUIndCoef*qiUindJ.z + eUInpCoef*qiUinpJ.z;
    Vji[3]  = ePermCoef*rotatedDipole1.z + eUIndCoef*qiUindI.z + eUInpCoef*qiUinpI.z;
    VijR[3] = dPermCoef*rotatedDipole2.z + dUIndCoef*qiUindJ.z + dUInpCoef*qiUinpJ.z;
    VjiR[3] = dPermCoef*rotatedDipole1.z + dUIndCoef*qiUindI.z + dUInpCoef*qiUinpI.z;
    Vijp[1] = eUInpCoef*rotatedDipole2.y;
    Vijd[1] = eUIndCoef*rotatedDipole2.y;
    Vjip[1] = eUInpCoef*rotatedDipole1.y;
    Vjid[1] = eUIndCoef*rotatedDipole1.y;
    Vijp[2] = eUInpCoef*rotatedDipole2.z;
    Vijd[2] = eUIndCoef*rotatedDipole2.z;
    Vjip[2] = eUInpCoef*rotatedDipole1.z;
    Vjid[2] = eUIndCoef*rotatedDipole1.z;
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_DD, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif

    // C-Q terms (m=0)

#ifdef USE_ESP
    ePermCoef = rInvVec[3]*(mScaleMinusOne + espS2);
    dPermCoef = rInvVec[4]*(espS2 - 2.5f*espS3 - 1.5f*mScaleMinusOne);
#else
    ePermCoef = (mScale + bVec[3])*rInvVec[3];
    dPermCoef = -((real) 1/3)*rInvVec[4]*(4.5f*(mScale + bVec[3]) + 2*alphaRVec[5]*X);
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_CQ && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
    Vij[0]  += ePermCoef*rotatedQuadrupole2[0];
    Vji[4]   = ePermCoef*atom1->q;
    VijR[0] += dPermCoef*rotatedQuadrupole2[0];
    VjiR[4]  = dPermCoef*atom1->q;
    // Q-C terms (m=0)
    Vij[4]   = ePermCoef*atom2->q;
    Vji[0]  += ePermCoef*rotatedQuadrupole1[0];
    VijR[4]  = dPermCoef*atom2->q;
    VjiR[0] += dPermCoef*rotatedQuadrupole1[0];
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_CQ, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
    accumulateDirectForceDelta(debugDirectForce, AMOEBA_DEBUG_DIRECT_DECOMP_CQ, atom1Index, atom2Index, forceFactor,
            computeDirectForceFromFields(atom1->q, rotatedDipole1, rotatedQuadrupole1, atom2->q, rotatedDipole2, rotatedQuadrupole2,
                    rInv, qiUindI, qiUinpI, qiUindJ, qiUinpJ, Vij, Vji, VijR, VjiR, Vijp, Vijd, Vjip, Vjid, qiRotationMatrix),
            &debugDirectForceRunning);
#endif

    // D-Q and Uind-Q terms (m=0)
    const real fourThirds = (real) 4/3;

#ifdef USE_ESP
    // Exact Cartesian 3rd-derivative audit shows the permanent m=0 D-Q channel
    // uses (5*S3-2*S2)/3, not the generic S3 coefficient.
    ePermCoef = rInvVec[4]*((real) 3*mScaleMinusOne + (real) 5*espS3 - (real) 2*espS2);
    // The induced m=0 D-Q channel shares the same ESP radial operator as the
    // permanent one; only the unsplit near-field term changes to the
    // Thole-damped pScale/dScale path.
    eUIndCoef = rInvVec[4]*((real) 3*(pScale*thole_q0-(real) 1) + (real) 5*espS3 - (real) 2*espS2);
    eUInpCoef = rInvVec[4]*((real) 3*(dScale*thole_q0-(real) 1) + (real) 5*espS3 - (real) 2*espS2);
    // The radial partner must stay algebraically consistent with the corrected
    // Q20 energy coefficient rather than the older generic S3-only channel.
    dPermCoef = rInvVec[5]*(-(real) 6*mScaleMinusOne - espS2 + (real) 12.5*espS3 - (real) 17.5*espS4);
    dUIndCoef = rInvVec[5]*(-(real) 12*(pScale*dthole_q0-(real) 1) - (real) 2*espS2 + (real) 25*espS3 - (real) 35*espS4);
    dUInpCoef = rInvVec[5]*(-(real) 12*(dScale*dthole_q0-(real) 1) - (real) 2*espS2 + (real) 25*espS3 - (real) 35*espS4);
#else
    ePermCoef = rInvVec[4]*(3*(mScale + bVec[3]) + fourThirds*alphaRVec[5]*X);
    eUIndCoef = rInvVec[4]*(3*(pScale*thole_q0 + bVec[3]) + fourThirds*alphaRVec[5]*X);
    eUInpCoef = rInvVec[4]*(3*(dScale*thole_q0 + bVec[3]) + fourThirds*alphaRVec[5]*X);
    dPermCoef = -fourThirds*rInvVec[5]*(4.5f*(mScale + bVec[3]) + (1 + alphaRVec[2])*alphaRVec[5]*X);
    dUIndCoef = -fourThirds*rInvVec[5]*(9*(pScale*dthole_q0 + bVec[3]) + 2*(1 + alphaRVec[2])*alphaRVec[5]*X);
    dUInpCoef = -fourThirds*rInvVec[5]*(9*(dScale*dthole_q0 + bVec[3]) + 2*(1 + alphaRVec[2])*alphaRVec[5]*X);
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DQ && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DQ && AMOEBA_DEBUG_DIRECT_KEEP_INDUCED)
    eUIndCoef = 0;
    dUIndCoef = 0;
    eUInpCoef = 0;
    dUInpCoef = 0;
#endif
    Vij[1]  += ePermCoef*rotatedQuadrupole2[0];
    Vji[4]  += ePermCoef*rotatedDipole1.x + eUIndCoef*qiUindI.x + eUInpCoef*qiUinpI.x;
    VijR[1] += dPermCoef*rotatedQuadrupole2[0];
    VjiR[4] += dPermCoef*rotatedDipole1.x + dUIndCoef*qiUindI.x + dUInpCoef*qiUinpI.x;
    Vijp[0] += eUInpCoef*rotatedQuadrupole2[0];
    Vijd[0] += eUIndCoef*rotatedQuadrupole2[0];
    // Q-D and Q-Uind terms (m=0)
    Vij[4]  += -(ePermCoef*rotatedDipole2.x + eUIndCoef*qiUindJ.x + eUInpCoef*qiUinpJ.x);
    Vji[1]  += -(ePermCoef*rotatedQuadrupole1[0]);
    VijR[4] += -(dPermCoef*rotatedDipole2.x + dUIndCoef*qiUindJ.x + dUInpCoef*qiUinpJ.x);
    VjiR[1] += -(dPermCoef*rotatedQuadrupole1[0]);
    Vjip[0] += -(eUInpCoef*rotatedQuadrupole1[0]);
    Vjid[0] += -(eUIndCoef*rotatedQuadrupole1[0]);
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_DQ, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
    accumulateDirectForceDelta(debugDirectForce, AMOEBA_DEBUG_DIRECT_DECOMP_DQ, atom1Index, atom2Index, forceFactor,
            computeDirectForceFromFields(atom1->q, rotatedDipole1, rotatedQuadrupole1, atom2->q, rotatedDipole2, rotatedQuadrupole2,
                    rInv, qiUindI, qiUinpI, qiUindJ, qiUinpJ, Vij, Vji, VijR, VjiR, Vijp, Vijd, Vjip, Vjid, qiRotationMatrix),
            &debugDirectForceRunning);
#endif

    // D-Q and Uind-Q terms (m=1)
    const real sqrtThree = SQRT((real) 3);

#ifdef USE_ESP
    // Exact Cartesian 3rd-derivative audit shows the permanent m=1 D-Q channel
    // uses S2, so its radial partner must follow that corrected energy channel.
    ePermCoef = -sqrtThree*rInvVec[4]*(mScaleMinusOne + espS2);
    eUIndCoef = -sqrtThree*rInvVec[4]*(pScale*thole_q1-(real) 1 + espS2);
    eUInpCoef = -sqrtThree*rInvVec[4]*(dScale*thole_q1-(real) 1 + espS2);
    dPermCoef = sqrtThree*rInvVec[5]*((real) 2*mScaleMinusOne - (real) 0.5*espS2 + (real) 2.5*espS3);
    dUIndCoef = sqrtThree*rInvVec[5]*((real) 4*(pScale*dthole_q1-(real) 1) - espS2 + (real) 5*espS3);
    dUInpCoef = sqrtThree*rInvVec[5]*((real) 4*(dScale*dthole_q1-(real) 1) - espS2 + (real) 5*espS3);
#else
    ePermCoef = -sqrtThree*rInvVec[4]*(mScale + bVec[3]);
    eUIndCoef = -sqrtThree*rInvVec[4]*(pScale*thole_q1 + bVec[3]);
    eUInpCoef = -sqrtThree*rInvVec[4]*(dScale*thole_q1 + bVec[3]);
    const real fourSqrtOneThird = 4/sqrt((real) 3);
    dPermCoef = fourSqrtOneThird*rInvVec[5]*(1.5f*(mScale + bVec[3]) + 0.5f*alphaRVec[5]*X);
    dUIndCoef = fourSqrtOneThird*rInvVec[5]*(3*(pScale*dthole_q1 + bVec[3]) + alphaRVec[5]*X);
    dUInpCoef = fourSqrtOneThird*rInvVec[5]*(3*(dScale*dthole_q1 + bVec[3]) + alphaRVec[5]*X);
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DQ && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_DQ && AMOEBA_DEBUG_DIRECT_KEEP_INDUCED)
    eUIndCoef = 0;
    dUIndCoef = 0;
    eUInpCoef = 0;
    dUInpCoef = 0;
#endif
    Vij[2]  += ePermCoef*rotatedQuadrupole2[1];
    Vji[5]   = ePermCoef*rotatedDipole1.y + eUIndCoef*qiUindI.y + eUInpCoef*qiUinpI.y;
    VijR[2] += dPermCoef*rotatedQuadrupole2[1];
    VjiR[5]  = dPermCoef*rotatedDipole1.y + dUIndCoef*qiUindI.y + dUInpCoef*qiUinpI.y;
    Vij[3]  += ePermCoef*rotatedQuadrupole2[2];
    Vji[6]   = ePermCoef*rotatedDipole1.z + eUIndCoef*qiUindI.z + eUInpCoef*qiUinpI.z;
    VijR[3] += dPermCoef*rotatedQuadrupole2[2];
    VjiR[6]  = dPermCoef*rotatedDipole1.z + dUIndCoef*qiUindI.z + dUInpCoef*qiUinpI.z;
    Vijp[1] += eUInpCoef*rotatedQuadrupole2[1];
    Vijd[1] += eUIndCoef*rotatedQuadrupole2[1];
    Vijp[2] += eUInpCoef*rotatedQuadrupole2[2];
    Vijd[2] += eUIndCoef*rotatedQuadrupole2[2];
    // D-Q and Uind-Q terms (m=1)
    Vij[5]   = -(ePermCoef*rotatedDipole2.y + eUIndCoef*qiUindJ.y + eUInpCoef*qiUinpJ.y);
    Vji[2]  += -(ePermCoef*rotatedQuadrupole1[1]);
    VijR[5]  = -(dPermCoef*rotatedDipole2.y + dUIndCoef*qiUindJ.y + dUInpCoef*qiUinpJ.y);
    VjiR[2] += -(dPermCoef*rotatedQuadrupole1[1]);
    Vij[6]   = -(ePermCoef*rotatedDipole2.z + eUIndCoef*qiUindJ.z + eUInpCoef*qiUinpJ.z);
    Vji[3]  += -(ePermCoef*rotatedQuadrupole1[2]);
    VijR[6]  = -(dPermCoef*rotatedDipole2.z + dUIndCoef*qiUindJ.z + dUInpCoef*qiUinpJ.z);
    VjiR[3] += -(dPermCoef*rotatedQuadrupole1[2]);
    Vjip[1] += -(eUInpCoef*rotatedQuadrupole1[1]);
    Vjid[1] += -(eUIndCoef*rotatedQuadrupole1[1]);
    Vjip[2] += -(eUInpCoef*rotatedQuadrupole1[2]);
    Vjid[2] += -(eUIndCoef*rotatedQuadrupole1[2]);
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_DQ, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif

    // Q-Q terms (m=0)

#ifdef USE_ESP
    // Exact Cartesian 4th-derivative reduction for the real Q20 channel gives
    // (3*S2 - 20*S3 + 35*S4)/18, not the generic S4-only coefficient.
    ePermCoef = 6*rInvVec[5]*(mScaleMinusOne + ((real) 3*espS2 - (real) 20*espS3 + (real) 35*espS4)/(real) 18);
    // The radial coefficient must be the derivative-consistent partner of the corrected
    // Q20 energy channel, i.e. g(x)=(x*f'(x)-5*f(x))/2 for f(x)=6[(mScale-1)+A0(x)].
    dPermCoef = rInvVec[6]*(((real) -55*espS3 + (real) 280*espS4 - (real) 315*espS5)/(real) 6 -
                            (real) 15*mScaleMinusOne);
#else
    ePermCoef = rInvVec[5]*(6*(mScale + bVec[4]) + ((real) 4/45)*(-3 + 10*alphaRVec[2])*alphaRVec[5]*X);
    dPermCoef = -rInvVec[6]*(135*(mScale + bVec[4]) + 4*(1 + 2*alphaRVec[2])*alphaRVec[7]*X)/9;
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_QQ && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
    Vij[4]  += ePermCoef*rotatedQuadrupole2[0];
    Vji[4]  += ePermCoef*rotatedQuadrupole1[0];
    VijR[4] += dPermCoef*rotatedQuadrupole2[0];
    VjiR[4] += dPermCoef*rotatedQuadrupole1[0];
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_QQ, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
    accumulateDirectForceDelta(debugDirectForce, AMOEBA_DEBUG_DIRECT_DECOMP_QQ, atom1Index, atom2Index, forceFactor,
            computeDirectForceFromFields(atom1->q, rotatedDipole1, rotatedQuadrupole1, atom2->q, rotatedDipole2, rotatedQuadrupole2,
                    rInv, qiUindI, qiUinpI, qiUindJ, qiUinpJ, Vij, Vji, VijR, VjiR, Vijp, Vijd, Vjip, Vjid, qiRotationMatrix),
            &debugDirectForceRunning);
#endif
    // Q-Q terms (m=1)
    const real fourOverFifteen = (real) 4/15;

#ifdef USE_ESP
    // Exact Cartesian 4th-derivative reduction for the real Q21 channel gives
    // (5*S3 - S2)/4, not the generic S4-only coefficient.
    ePermCoef = -4*rInvVec[5]*(mScaleMinusOne + ((real) 5*espS3 - espS2)/(real) 4);
    // Likewise, the Q21 force channel is the derivative-consistent partner of the corrected
    // energy coefficient, not the older S4/S5 generic form.
    dPermCoef = rInvVec[6]*((real) 10*mScaleMinusOne + ((real) -15*espS3 + (real) 35*espS4)/(real) 2);
#else
    ePermCoef = -fourOverFifteen*rInvVec[5]*(15*(mScale + bVec[4]) + alphaRVec[5]*X);
    dPermCoef = rInvVec[6]*(10*(mScale + bVec[4]) + fourThirds*alphaRVec[7]*X);
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_QQ && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
    Vij[5]  += ePermCoef*rotatedQuadrupole2[1];
    Vji[5]  += ePermCoef*rotatedQuadrupole1[1];
    VijR[5] += dPermCoef*rotatedQuadrupole2[1];
    VjiR[5] += dPermCoef*rotatedQuadrupole1[1];
    Vij[6]  += ePermCoef*rotatedQuadrupole2[2];
    Vji[6]  += ePermCoef*rotatedQuadrupole1[2];
    VijR[6] += dPermCoef*rotatedQuadrupole2[2];
    VjiR[6] += dPermCoef*rotatedQuadrupole1[2];
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_QQ, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif
    // Q-Q terms (m=2)

#ifdef USE_ESP
    // For the real m=2 channel (Q22c/Q22s), the exact Cartesian 4th derivative of the ESP
    // direct kernel uses the second recurrence factor for energy and the third for the radial
    // derivative.  Exclusion-scaled paths also need the unscreened (mScale-1)/r contribution.
    ePermCoef = rInvVec[5]*(mScaleMinusOne + espS2);
    dPermCoef = (real) -2.5*rInvVec[6]*(mScaleMinusOne + espS3);
#else
    ePermCoef = rInvVec[5]*(mScale + bVec[4] - fourOverFifteen*alphaRVec[5]*X);
    dPermCoef = -2.5f*(mScale + bVec[4])*rInvVec[6];
#endif
#if !(AMOEBA_DEBUG_DIRECT_KEEP_QQ && AMOEBA_DEBUG_DIRECT_KEEP_PERM)
    ePermCoef = 0;
    dPermCoef = 0;
#endif
    Vij[7]  = ePermCoef*rotatedQuadrupole2[3];
    Vji[7]  = ePermCoef*rotatedQuadrupole1[3];
    VijR[7] = dPermCoef*rotatedQuadrupole2[3];
    VjiR[7] = dPermCoef*rotatedQuadrupole1[3];
    Vij[8]  = ePermCoef*rotatedQuadrupole2[4];
    Vji[8]  = ePermCoef*rotatedQuadrupole1[4];
    VijR[8] = dPermCoef*rotatedQuadrupole2[4];
    VjiR[8] = dPermCoef*rotatedQuadrupole1[4];
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    accumulateDirectEnergyDelta(debugDirectEnergy, AMOEBA_DEBUG_DIRECT_DECOMP_QQ, &debugDirectEnergyRunning,
            forceFactor, atom1->q, rotatedDipole1, rotatedQuadrupole1, Vij, atom2->q, rotatedDipole2, rotatedQuadrupole2, Vji);
#endif

#if !AMOEBA_DEBUG_DIRECT_KEEP_TARGET_CHARGE
    Vij[0] = 0;
    Vji[0] = 0;
    VijR[0] = 0;
    VjiR[0] = 0;
#endif
#if !AMOEBA_DEBUG_DIRECT_KEEP_TARGET_DIPOLE
    Vij[1] = Vij[2] = Vij[3] = 0;
    Vji[1] = Vji[2] = Vji[3] = 0;
    VijR[1] = VijR[2] = VijR[3] = 0;
    VjiR[1] = VjiR[2] = VjiR[3] = 0;
    Vijp[0] = Vijp[1] = Vijp[2] = 0;
    Vijd[0] = Vijd[1] = Vijd[2] = 0;
    Vjip[0] = Vjip[1] = Vjip[2] = 0;
    Vjid[0] = Vjid[1] = Vjid[2] = 0;
#endif
#if !AMOEBA_DEBUG_DIRECT_KEEP_TARGET_QUAD
    Vij[4] = Vij[5] = Vij[6] = Vij[7] = Vij[8] = 0;
    Vji[4] = Vji[5] = Vji[6] = Vji[7] = Vji[8] = 0;
    VijR[4] = VijR[5] = VijR[6] = VijR[7] = VijR[8] = 0;
    VjiR[4] = VjiR[5] = VjiR[6] = VjiR[7] = VjiR[8] = 0;
#endif

    // Evaluate the energies, forces and torques due to permanent+induced moments
    // interacting with just the permanent moments.
    *energy += forceFactor*0.5f*(
        atom1->q*Vij[0] + rotatedDipole1.x*Vij[1] + rotatedDipole1.y*Vij[2] + rotatedDipole1.z*Vij[3] + rotatedQuadrupole1[0]*Vij[4] + rotatedQuadrupole1[1]*Vij[5] + rotatedQuadrupole1[2]*Vij[6] + rotatedQuadrupole1[3]*Vij[7] + rotatedQuadrupole1[4]*Vij[8] +
        atom2->q*Vji[0] + rotatedDipole2.x*Vji[1] + rotatedDipole2.y*Vji[2] + rotatedDipole2.z*Vji[3] + rotatedQuadrupole2[0]*Vji[4] + rotatedQuadrupole2[1]*Vji[5] + rotatedQuadrupole2[2]*Vji[6] + rotatedQuadrupole2[3]*Vji[7] + rotatedQuadrupole2[4]*Vji[8]);
    real fIZ = atom1->q*VijR[0] + rotatedDipole1.x*VijR[1] + rotatedDipole1.y*VijR[2] + rotatedDipole1.z*VijR[3] + rotatedQuadrupole1[0]*VijR[4] + rotatedQuadrupole1[1]*VijR[5] + rotatedQuadrupole1[2]*VijR[6] + rotatedQuadrupole1[3]*VijR[7] + rotatedQuadrupole1[4]*VijR[8];
    real fJZ = atom2->q*VjiR[0] + rotatedDipole2.x*VjiR[1] + rotatedDipole2.y*VjiR[2] + rotatedDipole2.z*VjiR[3] + rotatedQuadrupole2[0]*VjiR[4] + rotatedQuadrupole2[1]*VjiR[5] + rotatedQuadrupole2[2]*VjiR[6] + rotatedQuadrupole2[3]*VjiR[7] + rotatedQuadrupole2[4]*VjiR[8];
    real EIX = rotatedDipole1.z*Vij[1] - rotatedDipole1.x*Vij[3] + sqrtThree*rotatedQuadrupole1[2]*Vij[4] + rotatedQuadrupole1[4]*Vij[5] - (sqrtThree*rotatedQuadrupole1[0]+rotatedQuadrupole1[3])*Vij[6] + rotatedQuadrupole1[2]*Vij[7] - rotatedQuadrupole1[1]*Vij[8];
    real EIY = -rotatedDipole1.y*Vij[1] + rotatedDipole1.x*Vij[2] - sqrtThree*rotatedQuadrupole1[1]*Vij[4] + (sqrtThree*rotatedQuadrupole1[0]-rotatedQuadrupole1[3])*Vij[5] - rotatedQuadrupole1[4]*Vij[6] + rotatedQuadrupole1[1]*Vij[7] + rotatedQuadrupole1[2]*Vij[8];
    real EIZ = -rotatedDipole1.z*Vij[2] + rotatedDipole1.y*Vij[3] - rotatedQuadrupole1[2]*Vij[5] + rotatedQuadrupole1[1]*Vij[6] - 2*rotatedQuadrupole1[4]*Vij[7] + 2*rotatedQuadrupole1[3]*Vij[8];
    real EJX = rotatedDipole2.z*Vji[1] - rotatedDipole2.x*Vji[3] + sqrtThree*rotatedQuadrupole2[2]*Vji[4] + rotatedQuadrupole2[4]*Vji[5] - (sqrtThree*rotatedQuadrupole2[0]+rotatedQuadrupole2[3])*Vji[6] + rotatedQuadrupole2[2]*Vji[7] - rotatedQuadrupole2[1]*Vji[8];
    real EJY = -rotatedDipole2.y*Vji[1] + rotatedDipole2.x*Vji[2] - sqrtThree*rotatedQuadrupole2[1]*Vji[4] + (sqrtThree*rotatedQuadrupole2[0]-rotatedQuadrupole2[3])*Vji[5] - rotatedQuadrupole2[4]*Vji[6] + rotatedQuadrupole2[1]*Vji[7] + rotatedQuadrupole2[2]*Vji[8];
    real EJZ = -rotatedDipole2.z*Vji[2] + rotatedDipole2.y*Vji[3] - rotatedQuadrupole2[2]*Vji[5] + rotatedQuadrupole2[1]*Vji[6] - 2*rotatedQuadrupole2[4]*Vji[7] + 2*rotatedQuadrupole2[3]*Vji[8];

    // Define the torque intermediates for the induced dipoles. These are simply the induced dipole torque
    // intermediates dotted with the field due to permanent moments only, at each center. We inline the
    // induced dipole torque intermediates here, for simplicity. N.B. There are no torques on the dipoles
    // themselves, so we accumulate the torque intermediates into separate variables to allow them to be
    // used only in the force calculation.
    //
    // The torque about the x axis (needed to obtain the y force on the induced dipoles, below)
    //    qiUindIx[0] = qiQUindI[2];    qiUindIx[1] = 0;    qiUindIx[2] = -qiQUindI[0]
    real iEIX = qiUinpI.z*Vijp[0] + qiUindI.z*Vijd[0] - qiUinpI.x*Vijp[2] - qiUindI.x*Vijd[2];
    real iEJX = qiUinpJ.z*Vjip[0] + qiUindJ.z*Vjid[0] - qiUinpJ.x*Vjip[2] - qiUindJ.x*Vjid[2];
    // The torque about the y axis (needed to obtain the x force on the induced dipoles, below)
    //    qiUindIy[0] = -qiQUindI[1];   qiUindIy[1] = qiQUindI[0];    qiUindIy[2] = 0
    real iEIY = qiUinpI.x*Vijp[1] + qiUindI.x*Vijd[1] - qiUinpI.y*Vijp[0] - qiUindI.y*Vijd[0];
    real iEJY = qiUinpJ.x*Vjip[1] + qiUindJ.x*Vjid[1] - qiUinpJ.y*Vjip[0] - qiUindJ.y*Vjid[0];

#ifdef MUTUAL_POLARIZATION
    // Uind-Uind terms (m=0)
#ifdef USE_ESP
    // Amoeba reference uses a dedicated uScale for induced-induced direct terms, but its
    // scale map is identically 1 for all covalent classes.  Reuse the ESP D-D induced
    // radial factors with that same uScale=1 convention.
    real uiLongScale = (real) 2*(thole_d0-(real) 1) + espF2 - espF1;
    real uiLongDerScale = (real) 3*(dthole_d0-(real) 1) + (real) 0.5*(espF3-(real) 3*espF2);
    real eCoef = -(real) 2*rInvVec[3]*uiLongScale;
    real dCoef = (real) 2*rInvVec[4]*uiLongDerScale;
#else
    real eCoef = -fourThirds*rInvVec[3]*(3*(thole_d0 + bVec[3]) + alphaRVec[3]*X);
    real dCoef = rInvVec[4]*(6*(dthole_d0 + bVec[3]) + 4*alphaRVec[5]*X);
#endif
    iEIX += eCoef*(qiUinpI.z*qiUindJ.x + qiUindI.z*qiUinpJ.x);
    iEJX += eCoef*(qiUinpJ.z*qiUindI.x + qiUindJ.z*qiUinpI.x);
    iEIY -= eCoef*(qiUinpI.y*qiUindJ.x + qiUindI.y*qiUinpJ.x);
    iEJY -= eCoef*(qiUinpJ.y*qiUindI.x + qiUindJ.y*qiUinpI.x);
    fIZ += dCoef*(qiUinpI.x*qiUindJ.x + qiUindI.x*qiUinpJ.x);
    fIZ += dCoef*(qiUinpJ.x*qiUindI.x + qiUindJ.x*qiUinpI.x);
    // Uind-Uind terms (m=1)
#ifdef USE_ESP
    eCoef = (real) 2*rInvVec[3]*(thole_d1-(real) 1 + espS1);
    dCoef = -(real) 3*rInvVec[4]*(dthole_d1-(real) 1 + espS2);
#else
    eCoef = 2*rInvVec[3]*(thole_d1 + bVec[3] - twoThirds*alphaRVec[3]*X);
    dCoef = -3*rInvVec[4]*(dthole_d1 + bVec[3]);
#endif
    iEIX -= eCoef*(qiUinpI.x*qiUindJ.z + qiUindI.x*qiUinpJ.z);
    iEJX -= eCoef*(qiUinpJ.x*qiUindI.z + qiUindJ.x*qiUinpI.z);
    iEIY += eCoef*(qiUinpI.x*qiUindJ.y + qiUindI.x*qiUinpJ.y);
    iEJY += eCoef*(qiUinpJ.x*qiUindI.y + qiUindJ.x*qiUinpI.y);
    fIZ += dCoef*(qiUinpI.y*qiUindJ.y + qiUindI.y*qiUinpJ.y + qiUinpI.z*qiUindJ.z + qiUindI.z*qiUinpJ.z);
    fIZ += dCoef*(qiUinpJ.y*qiUindI.y + qiUindJ.y*qiUinpI.y + qiUinpJ.z*qiUindI.z + qiUindJ.z*qiUinpI.z);
#endif

    // The quasi-internal frame forces and torques.  Note that the induced torque intermediates are
    // used in the force expression, but not in the torques; the induced dipoles are isotropic.
    real qiForce[3] = {rInv*(EIY+EJY+iEIY+iEJY), -rInv*(EIX+EJX+iEIX+iEJX), -(fJZ+fIZ)};
    real qiTorqueI[3] = {-EIX, -EIY, -EIZ};
    real qiTorqueJ[3] = {-EJX, -EJY, -EJZ};


    real3 force = make_real3(qiRotationMatrix[1][1]*qiForce[0] + qiRotationMatrix[2][1]*qiForce[1] + qiRotationMatrix[0][1]*qiForce[2],
                             qiRotationMatrix[1][2]*qiForce[0] + qiRotationMatrix[2][2]*qiForce[1] + qiRotationMatrix[0][2]*qiForce[2],
                             qiRotationMatrix[1][0]*qiForce[0] + qiRotationMatrix[2][0]*qiForce[1] + qiRotationMatrix[0][0]*qiForce[2]);
    atom1->force += force;
    atom1->torque += make_real3(qiRotationMatrix[1][1]*qiTorqueI[0] + qiRotationMatrix[2][1]*qiTorqueI[1] + qiRotationMatrix[0][1]*qiTorqueI[2],
                               qiRotationMatrix[1][2]*qiTorqueI[0] + qiRotationMatrix[2][2]*qiTorqueI[1] + qiRotationMatrix[0][2]*qiTorqueI[2],
                               qiRotationMatrix[1][0]*qiTorqueI[0] + qiRotationMatrix[2][0]*qiTorqueI[1] + qiRotationMatrix[0][0]*qiTorqueI[2]);
    if (forceFactor == 1) {
        atom2->force -= force;
        atom2->torque += make_real3(qiRotationMatrix[1][1]*qiTorqueJ[0] + qiRotationMatrix[2][1]*qiTorqueJ[1] + qiRotationMatrix[0][1]*qiTorqueJ[2],
                                   qiRotationMatrix[1][2]*qiTorqueJ[0] + qiRotationMatrix[2][2]*qiTorqueJ[1] + qiRotationMatrix[0][2]*qiTorqueJ[2],
                                   qiRotationMatrix[1][0]*qiTorqueJ[0] + qiRotationMatrix[2][0]*qiTorqueJ[1] + qiRotationMatrix[0][0]*qiTorqueJ[2]);
    }
}

/**
 * Compute the self energy and self torque.
 */
DEVICE void computeSelfEnergyAndTorque(AtomData* atom1, mixed* energy
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
        , mixed* RESTRICT debugDirectEnergy
#endif
        ) {
    real cii = atom1->q*atom1->q;
    real3 dipole = make_real3(atom1->sphericalDipole.y, atom1->sphericalDipole.z, atom1->sphericalDipole.x);
    real dii = dot(dipole, dipole+(atom1->inducedDipole+atom1->inducedDipolePolar)*0.5f);
#ifdef INCLUDE_QUADRUPOLES
    real qii = (atom1->sphericalQuadrupole[0]*atom1->sphericalQuadrupole[0] +
                atom1->sphericalQuadrupole[1]*atom1->sphericalQuadrupole[1] +
                atom1->sphericalQuadrupole[2]*atom1->sphericalQuadrupole[2] +
                atom1->sphericalQuadrupole[3]*atom1->sphericalQuadrupole[3] +
                atom1->sphericalQuadrupole[4]*atom1->sphericalQuadrupole[4]);
#else
    real qii = 0;
#endif
#ifdef USE_ESP
#ifndef AMOEBA_ESP_SKIP_SELF
    *energy -= ESP_SELF_CHARGE_SCALE*cii;
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    debugDirectEnergy[AMOEBA_DEBUG_DIRECT_DECOMP_SELF] -= ESP_SELF_CHARGE_SCALE*cii;
#endif
#endif
#else
    real prefac = -EWALD_ALPHA/SQRT_PI;
    real a2 = EWALD_ALPHA*EWALD_ALPHA;
    real a4 = a2*a2;
    *energy += prefac*(cii + ((real)2/3)*a2*dii + ((real) 4/15)*a4*qii);
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    debugDirectEnergy[AMOEBA_DEBUG_DIRECT_DECOMP_SELF] += prefac*(cii + ((real)2/3)*a2*dii + ((real) 4/15)*a4*qii);
#endif
#endif

    // self-torque for PME

    real3 ui = atom1->inducedDipole+atom1->inducedDipolePolar;
#ifndef USE_ESP
    atom1->torque += ((2/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI)*cross(dipole, ui);
#endif
}

/**
 * Compute electrostatic interactions.
 *
 * The CUDA ESP path is register-pressure sensitive.  Give nvcc/NVRTC an
 * explicit occupancy target without affecting OpenCL/HIP or non-ESP builds.
 */
#if defined(__CUDACC__) && defined(USE_ESP)
KERNEL __launch_bounds__(THREAD_BLOCK_SIZE, 2) void computeElectrostatics(
#else
KERNEL void computeElectrostatics(
#endif
        GLOBAL mm_ulong* RESTRICT forceBuffers, GLOBAL mm_ulong* RESTRICT torqueBuffers, GLOBAL mixed* RESTRICT energyBuffer,
        GLOBAL const real4* RESTRICT posq, GLOBAL const uint2* RESTRICT covalentFlags, GLOBAL const unsigned int* RESTRICT polarizationGroupFlags,
        GLOBAL const int2* RESTRICT exclusionTiles, unsigned int startTileIndex, unsigned int numTileIndices,
#ifdef USE_CUTOFF
        GLOBAL const int* RESTRICT tiles, GLOBAL const unsigned int* RESTRICT interactionCount, real4 periodicBoxSize, real4 invPeriodicBoxSize,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, unsigned int maxTiles, GLOBAL const real4* RESTRICT blockCenter,
        GLOBAL const unsigned int* RESTRICT interactingAtoms,
#endif
        GLOBAL const real* RESTRICT sphericalDipole, GLOBAL const real* RESTRICT sphericalQuadrupole, GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const real* RESTRICT inducedDipolePolar, GLOBAL const float2* RESTRICT dampingAndThole
#ifdef USE_ESP
        , GLOBAL const float* RESTRICT espBn0EnergyTable, GLOBAL const float* RESTRICT espBn1ScaleTable,
        GLOBAL const float* RESTRICT espBn2ScaleTable, GLOBAL const float* RESTRICT espBn3ScaleTable,
        GLOBAL const float* RESTRICT espBn4ScaleTable, GLOBAL const float* RESTRICT espBn5ScaleTable
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123_PACKED
        , GLOBAL const real* RESTRICT espBn123DirectPolyPackedCoeffs
    #else
        , GLOBAL const real* RESTRICT espBn1DirectPolyCoeffs, GLOBAL const real* RESTRICT espBn2DirectPolyCoeffs,
        GLOBAL const real* RESTRICT espBn3DirectPolyCoeffs
    #endif
    #endif
#endif
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
        , GLOBAL mixed* RESTRICT debugDirectEnergyBuffer
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
        , GLOBAL mm_ulong* RESTRICT debugDirectForceBuffer
#endif
        ) {
    const unsigned int totalWarps = (GLOBAL_SIZE)/TILE_SIZE;
    const unsigned int warp = (GLOBAL_ID)/TILE_SIZE;
    const unsigned int tgx = LOCAL_ID & (TILE_SIZE-1);
    const unsigned int tbx = LOCAL_ID - tgx;
    mixed energy = 0;
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    mixed debugDirectEnergy[AMOEBA_DEBUG_DIRECT_DECOMP_CHANNELS];
    for (int i = 0; i < AMOEBA_DEBUG_DIRECT_DECOMP_CHANNELS; i++)
        debugDirectEnergy[i] = 0;
#endif
    LOCAL AtomData localData[THREAD_BLOCK_SIZE];

    // First loop: process tiles that contain exclusions.
    
    const unsigned int firstExclusionTile = FIRST_EXCLUSION_TILE+warp*(LAST_EXCLUSION_TILE-FIRST_EXCLUSION_TILE)/totalWarps;
    const unsigned int lastExclusionTile = FIRST_EXCLUSION_TILE+(warp+1)*(LAST_EXCLUSION_TILE-FIRST_EXCLUSION_TILE)/totalWarps;
    for (int pos = firstExclusionTile; pos < lastExclusionTile; pos++) {
        const int2 tileIndices = exclusionTiles[pos];
        const unsigned int x = tileIndices.x;
        const unsigned int y = tileIndices.y;
        unsigned int atom1 = x*TILE_SIZE + tgx;
        AtomData data = loadAtomData(atom1, posq, sphericalDipole, sphericalQuadrupole, inducedDipole, inducedDipolePolar, dampingAndThole);
        data.force = make_real3(0);
        data.torque = make_real3(0);
        uint2 covalent = covalentFlags[pos*TILE_SIZE+tgx];
        unsigned int polarizationGroup = polarizationGroupFlags[pos*TILE_SIZE+tgx];
        if (x == y) {
            // This tile is on the diagonal.

            localData[LOCAL_ID].pos = data.pos;
            localData[LOCAL_ID].q = data.q;
            localData[LOCAL_ID].sphericalDipole = data.sphericalDipole;
#ifdef INCLUDE_QUADRUPOLES
            localData[LOCAL_ID].sphericalQuadrupole[0] = data.sphericalQuadrupole[0];
            localData[LOCAL_ID].sphericalQuadrupole[1] = data.sphericalQuadrupole[1];
            localData[LOCAL_ID].sphericalQuadrupole[2] = data.sphericalQuadrupole[2];
            localData[LOCAL_ID].sphericalQuadrupole[3] = data.sphericalQuadrupole[3];
            localData[LOCAL_ID].sphericalQuadrupole[4] = data.sphericalQuadrupole[4];
#endif
            localData[LOCAL_ID].inducedDipole = data.inducedDipole;
            localData[LOCAL_ID].inducedDipolePolar = data.inducedDipolePolar;
            localData[LOCAL_ID].thole = data.thole;
            localData[LOCAL_ID].damp = data.damp;

            // Compute forces.

            SYNC_WARPS;
            for (unsigned int j = 0; j < TILE_SIZE; j++) {
                int atom2 = y*TILE_SIZE+j;
                if (atom1 != atom2 && atom1 < NUM_ATOMS && atom2 < NUM_ATOMS) {
                    float d = computeDScaleFactor(polarizationGroup, j);
                    float p = computePScaleFactor(covalent, polarizationGroup, j);
                    float m = computeMScaleFactor(covalent, j);
                    computeOneInteraction(&data, &localData[tbx+j], true, d, p, m, 0.5f, &energy, periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
                            , debugDirectEnergy
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
                            , debugDirectForceBuffer, atom1, atom2
#endif
#ifdef USE_ESP
                            , espBn0EnergyTable, espBn1ScaleTable, espBn2ScaleTable, espBn3ScaleTable, espBn4ScaleTable, espBn5ScaleTable
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123_PACKED
                            , espBn123DirectPolyPackedCoeffs
    #else
                            , espBn1DirectPolyCoeffs, espBn2DirectPolyCoeffs, espBn3DirectPolyCoeffs
    #endif
    #endif
#endif
                            );
                }
            }
            if (atom1 < NUM_ATOMS)
                computeSelfEnergyAndTorque(&data, &energy
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
                        , debugDirectEnergy
#endif
                        );
            data.force *= -ENERGY_SCALE_FACTOR;
            data.torque *= ENERGY_SCALE_FACTOR;
            ATOMIC_ADD(&forceBuffers[atom1], (mm_ulong) realToFixedPoint(data.force.x));
            ATOMIC_ADD(&forceBuffers[atom1+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.force.y));
            ATOMIC_ADD(&forceBuffers[atom1+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.force.z));
            ATOMIC_ADD(&torqueBuffers[atom1], (mm_ulong) realToFixedPoint(data.torque.x));
            ATOMIC_ADD(&torqueBuffers[atom1+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.torque.y));
            ATOMIC_ADD(&torqueBuffers[atom1+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.torque.z));
            SYNC_WARPS;
        }
        else {
            // This is an off-diagonal tile.

            unsigned int j = y*TILE_SIZE + tgx;
            localData[LOCAL_ID] = loadAtomData(j, posq, sphericalDipole, sphericalQuadrupole, inducedDipole, inducedDipolePolar, dampingAndThole);
            localData[LOCAL_ID].force = make_real3(0);
            localData[LOCAL_ID].torque = make_real3(0);
            unsigned int tj = tgx;
            SYNC_WARPS;
            for (j = 0; j < TILE_SIZE; j++) {
                int atom2 = y*TILE_SIZE+tj;
                if (atom1 < NUM_ATOMS && atom2 < NUM_ATOMS) {
                    float d = computeDScaleFactor(polarizationGroup, tj);
                    float p = computePScaleFactor(covalent, polarizationGroup, tj);
                    float m = computeMScaleFactor(covalent, tj);
                    computeOneInteraction(&data, &localData[tbx+tj], true, d, p, m, 1, &energy, periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
                            , debugDirectEnergy
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
                            , debugDirectForceBuffer, atom1, atom2
#endif
#ifdef USE_ESP
                            , espBn0EnergyTable, espBn1ScaleTable, espBn2ScaleTable, espBn3ScaleTable, espBn4ScaleTable, espBn5ScaleTable
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123_PACKED
                            , espBn123DirectPolyPackedCoeffs
    #else
                            , espBn1DirectPolyCoeffs, espBn2DirectPolyCoeffs, espBn3DirectPolyCoeffs
    #endif
    #endif
#endif
                            );
                }
                tj = (tj + 1) & (TILE_SIZE - 1);
            }
            SYNC_WARPS;
            data.force *= -ENERGY_SCALE_FACTOR;
            data.torque *= ENERGY_SCALE_FACTOR;
            localData[LOCAL_ID].force *= -ENERGY_SCALE_FACTOR;
            localData[LOCAL_ID].torque *= ENERGY_SCALE_FACTOR;
            unsigned int offset = x*TILE_SIZE + tgx;
            ATOMIC_ADD(&forceBuffers[offset], (mm_ulong) realToFixedPoint(data.force.x));
            ATOMIC_ADD(&forceBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.force.y));
            ATOMIC_ADD(&forceBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.force.z));
            ATOMIC_ADD(&torqueBuffers[offset], (mm_ulong) realToFixedPoint(data.torque.x));
            ATOMIC_ADD(&torqueBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.torque.y));
            ATOMIC_ADD(&torqueBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.torque.z));
            offset = y*TILE_SIZE + tgx;
            ATOMIC_ADD(&forceBuffers[offset], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].force.x));
            ATOMIC_ADD(&forceBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].force.y));
            ATOMIC_ADD(&forceBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].force.z));
            ATOMIC_ADD(&torqueBuffers[offset], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].torque.x));
            ATOMIC_ADD(&torqueBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].torque.y));
            ATOMIC_ADD(&torqueBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].torque.z));
            SYNC_WARPS;
        }
    }

    // Second loop: tiles without exclusions, either from the neighbor list (with cutoff) or just enumerating all
    // of them (no cutoff).

#ifdef USE_CUTOFF
    const unsigned int numTiles = interactionCount[0];
    if (numTiles > maxTiles)
        return; // There wasn't enough memory for the neighbor list.
    int pos = (int) (numTiles > maxTiles ? startTileIndex+warp*(mm_long)numTileIndices/totalWarps : warp*(mm_long)numTiles/totalWarps);
    int end = (int) (numTiles > maxTiles ? startTileIndex+(warp+1)*(mm_long)numTileIndices/totalWarps : (warp+1)*(mm_long)numTiles/totalWarps);
#else
    const unsigned int numTiles = numTileIndices;
    int pos = (int) (startTileIndex+warp*(mm_long)numTiles/totalWarps);
    int end = (int) (startTileIndex+(warp+1)*(mm_long)numTiles/totalWarps);
#endif
    int skipBase = 0;
    int currentSkipIndex = tbx;
    LOCAL int atomIndices[THREAD_BLOCK_SIZE];
    LOCAL volatile int skipTiles[THREAD_BLOCK_SIZE];
    skipTiles[LOCAL_ID] = -1;
    
    while (pos < end) {
        bool includeTile = true;

        // Extract the coordinates of this tile.
        
        int x, y;
#ifdef USE_CUTOFF
        x = tiles[pos];
#else
        y = (int) floor(NUM_BLOCKS+0.5f-SQRT((NUM_BLOCKS+0.5f)*(NUM_BLOCKS+0.5f)-2*pos));
        x = (pos-y*NUM_BLOCKS+y*(y+1)/2);
        if (x < y || x >= NUM_BLOCKS) { // Occasionally happens due to roundoff error.
            y += (x < y ? -1 : 1);
            x = (pos-y*NUM_BLOCKS+y*(y+1)/2);
        }

        // Skip over tiles that have exclusions, since they were already processed.

        SYNC_WARPS;
        while (skipTiles[tbx+TILE_SIZE-1] < pos) {
            SYNC_WARPS;
            if (skipBase+tgx < NUM_TILES_WITH_EXCLUSIONS) {
                int2 tile = exclusionTiles[skipBase+tgx];
                skipTiles[LOCAL_ID] = tile.x + tile.y*NUM_BLOCKS - tile.y*(tile.y+1)/2;
            }
            else
                skipTiles[LOCAL_ID] = end;
            skipBase += TILE_SIZE;            
            currentSkipIndex = tbx;
            SYNC_WARPS;
        }
        while (skipTiles[currentSkipIndex] < pos)
            currentSkipIndex++;
        includeTile = (skipTiles[currentSkipIndex] != pos);
#endif
        if (includeTile) {
            unsigned int atom1 = x*TILE_SIZE + tgx;

            // Load atom data for this tile.

            AtomData data = loadAtomData(atom1, posq, sphericalDipole, sphericalQuadrupole, inducedDipole, inducedDipolePolar, dampingAndThole);
            data.force = make_real3(0);
            data.torque = make_real3(0);
#ifdef USE_CUTOFF
            unsigned int j = interactingAtoms[pos*TILE_SIZE+tgx];
#else
            unsigned int j = y*TILE_SIZE + tgx;
#endif
            atomIndices[LOCAL_ID] = j;
            localData[LOCAL_ID] = loadAtomData(j, posq, sphericalDipole, sphericalQuadrupole, inducedDipole, inducedDipolePolar, dampingAndThole);
            localData[LOCAL_ID].force = make_real3(0);
            localData[LOCAL_ID].torque = make_real3(0);
            SYNC_WARPS;

            // Compute forces.

            unsigned int tj = tgx;
            for (j = 0; j < TILE_SIZE; j++) {
                int atom2 = atomIndices[tbx+tj];
                if (atom1 < NUM_ATOMS && atom2 < NUM_ATOMS) {
                    computeOneInteraction(&data, &localData[tbx+tj], false, 1, 1, 1, 1, &energy, periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
                            , debugDirectEnergy
#endif
#ifdef AMOEBA_DEBUG_DIRECT_FORCE_DECOMP
                            , debugDirectForceBuffer, atom1, atom2
#endif
#ifdef USE_ESP
                            , espBn0EnergyTable, espBn1ScaleTable, espBn2ScaleTable, espBn3ScaleTable, espBn4ScaleTable, espBn5ScaleTable
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123
    #ifdef AMOEBA_ESP_DIRECT_POLY_BN123_PACKED
                            , espBn123DirectPolyPackedCoeffs
    #else
                            , espBn1DirectPolyCoeffs, espBn2DirectPolyCoeffs, espBn3DirectPolyCoeffs
    #endif
    #endif
#endif
                            );
                }
                tj = (tj + 1) & (TILE_SIZE - 1);
                SYNC_WARPS;
            }
            data.force *= -ENERGY_SCALE_FACTOR;
            data.torque *= ENERGY_SCALE_FACTOR;
            localData[LOCAL_ID].force *= -ENERGY_SCALE_FACTOR;
            localData[LOCAL_ID].torque *= ENERGY_SCALE_FACTOR;

            // Write results.

            unsigned int offset = x*TILE_SIZE + tgx;
            ATOMIC_ADD(&forceBuffers[offset], (mm_ulong) realToFixedPoint(data.force.x));
            ATOMIC_ADD(&forceBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.force.y));
            ATOMIC_ADD(&forceBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.force.z));
            ATOMIC_ADD(&torqueBuffers[offset], (mm_ulong) realToFixedPoint(data.torque.x));
            ATOMIC_ADD(&torqueBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.torque.y));
            ATOMIC_ADD(&torqueBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(data.torque.z));
#ifdef USE_CUTOFF
            offset = atomIndices[LOCAL_ID];
#else
            offset = y*TILE_SIZE + tgx;
#endif
            ATOMIC_ADD(&forceBuffers[offset], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].force.x));
            ATOMIC_ADD(&forceBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].force.y));
            ATOMIC_ADD(&forceBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].force.z));
            ATOMIC_ADD(&torqueBuffers[offset], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].torque.x));
            ATOMIC_ADD(&torqueBuffers[offset+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].torque.y));
            ATOMIC_ADD(&torqueBuffers[offset+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(localData[LOCAL_ID].torque.z));
        }
        pos++;
    }
    energyBuffer[GLOBAL_ID] += energy*ENERGY_SCALE_FACTOR;
#ifdef AMOEBA_DEBUG_DIRECT_DECOMP
    for (int channel = 0; channel < AMOEBA_DEBUG_DIRECT_DECOMP_CHANNELS; channel++)
        ATOMIC_ADD(&debugDirectEnergyBuffer[channel], debugDirectEnergy[channel]*ENERGY_SCALE_FACTOR);
#endif
}

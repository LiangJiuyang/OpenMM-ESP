// HIPPO spreads onto a real grid and uses real-to-complex FFTs (half-complex spectrum), except the ESP Fourier
// recovery path, which needs a full complex grid.  HIPPO_ESP_REAL_GRID selects the real layout for HIPPO ESP too.
#if defined(HIPPO) && (!defined(USE_HIPPO_ESP) || defined(HIPPO_ESP_REAL_GRID))
#define HIPPO_REAL_GRID
#endif

#define ARRAY(x,y) array[(x)-1+((y)-1)*PME_ORDER]

/**
 * Calculate the spline coefficients for a single atom along a single axis.
 */
#if defined(USE_ESP) || defined(USE_HIPPO_ESP)
// ESP polynomial helpers shared by AMOEBA (USE_ESP) and HIPPO (USE_HIPPO_ESP).
DEVICE inline real espHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {
    real value = (real) coeffs[offset];
    for (int i = 1; i < order; i++)
        value = value*x + (real) coeffs[offset+i];
    return value;
}

DEVICE inline real espEvaluateChebyshev(GLOBAL const real* RESTRICT coeffs, real x) {
    const real t = (real) 2*x - (real) 1;
    real b1 = 0;
    real b2 = 0;
    for (int i = ESP_CHEB_ORDER-1; i >= 1; --i) {
        real tmp = (real) 2*t*b1 - b2 + (real) coeffs[i];
        b2 = b1;
        b1 = tmp;
    }
    return (real) coeffs[0] + t*b1 - b2;
}

DEVICE inline real2 complexMul(real2 a, real2 b) {
    return make_real2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}

DEVICE void computeEspPoint(real4* thetai, real w, GLOBAL const real* RESTRICT coeffs,
        GLOBAL const real* RESTRICT derCoeffs, GLOBAL const real* RESTRICT der2Coeffs,
        GLOBAL const real* RESTRICT der3Coeffs) {
    for (int i = 0; i < PME_ORDER; i++) {
        const int offset = i*ESP_POLY_ORDER;
        const int doffset = i*ESP_DER_POLY_ORDER;
        const int d2offset = i*ESP_DER2_POLY_ORDER;
        const int d3offset = i*ESP_DER3_POLY_ORDER;
        thetai[i] = make_real4(
            espHorner(coeffs, offset, ESP_POLY_ORDER, w),
            espHorner(derCoeffs, doffset, ESP_DER_POLY_ORDER, w),
            espHorner(der2Coeffs, d2offset, ESP_DER2_POLY_ORDER, w),
            espHorner(der3Coeffs, d3offset, ESP_DER3_POLY_ORDER, w)
        );
    }
}

DEVICE void computeEspPointFirstDerivatives(real2* thetai, real w, GLOBAL const real* RESTRICT coeffs,
        GLOBAL const real* RESTRICT derCoeffs) {
    for (int i = 0; i < PME_ORDER; i++) {
        const int offset = i*ESP_POLY_ORDER;
        const int doffset = i*ESP_DER_POLY_ORDER;
        thetai[i] = make_real2(
            espHorner(coeffs, offset, ESP_POLY_ORDER, w),
            espHorner(derCoeffs, doffset, ESP_DER_POLY_ORDER, w)
        );
    }
}

DEVICE void computeEspValues(real* thetai, real w, GLOBAL const real* RESTRICT coeffs) {
    for (int i = 0; i < PME_ORDER; i++) {
        const int offset = i*ESP_POLY_ORDER;
        thetai[i] = espHorner(coeffs, offset, ESP_POLY_ORDER, w);
    }
}
#endif

#ifdef USE_HIPPO_ESP
// HIPPO keeps its pointer-argument grid index helper (AMOEBA's computeEspGridIndex takes a reference).
DEVICE inline int hippoComputeEspGridIndex(real* w, int gridSize) {
    real fr = (*w-floor(*w))*(real) gridSize;
    int ifrBase = (int) floor(fr);
    *w = fr-ifrBase;
    if (*w >= (real) 1) {
        *w -= (real) 1;
        ifrBase++;
    }
    else if (*w < (real) 0) {
        *w += (real) 1;
        ifrBase--;
    }
    int ifr = ifrBase%gridSize;
    return (ifr < 0 ? ifr+gridSize : ifr);
}

DEVICE inline real2 complexIkmPower(real scale, int order) {
    if (order == 0)
        return make_real2(1, 0);
    if (order == 1)
        return make_real2(0, scale);
    if (order == 2)
        return make_real2(-scale*scale, 0);
    return make_real2(0, -scale*scale*scale);
}
#endif


#if (!defined(USE_ESP) || defined(AMOEBA_ESP_BSPLINE_BASIS)) && !defined(USE_HIPPO_ESP)
DEVICE void computeBSplinePoint(real4* thetai, real w, real* array) {
    // initialization to get to 2nd order recursion

    ARRAY(2,2) = w;
    ARRAY(2,1) = 1 - w;

    // perform one pass to get to 3rd order recursion

    ARRAY(3,3) = 0.5f * w * ARRAY(2,2);
    ARRAY(3,2) = 0.5f * ((1+w)*ARRAY(2,1)+(2-w)*ARRAY(2,2));
    ARRAY(3,1) = 0.5f * (1-w) * ARRAY(2,1);

    // compute standard B-spline recursion to desired order

    for (int i = 4; i <= PME_ORDER; i++)
    {
        int k = i - 1;
        real denom = RECIP((real) k);
        ARRAY(i,i) = denom * w * ARRAY(k,k);
        for (int j = 1; j <= i-2; j++)
            ARRAY(i,i-j) = denom * ((w+j)*ARRAY(k,i-j-1)+(i-j-w)*ARRAY(k,i-j));
        ARRAY(i,1) = denom * (1-w) * ARRAY(k,1);
    }

    // get coefficients for the B-spline first derivative

    int k = PME_ORDER - 1;
    ARRAY(k,PME_ORDER) = ARRAY(k,PME_ORDER-1);
    for (int i = PME_ORDER-1; i >= 2; i--)
        ARRAY(k,i) = ARRAY(k,i-1) - ARRAY(k,i);
    ARRAY(k,1) = -ARRAY(k,1);

    // get coefficients for the B-spline second derivative

    k = PME_ORDER - 2;
    ARRAY(k,PME_ORDER-1) = ARRAY(k,PME_ORDER-2);
    for (int i = PME_ORDER-2; i >= 2; i--)
        ARRAY(k,i) = ARRAY(k,i-1) - ARRAY(k,i);
    ARRAY(k,1) = -ARRAY(k,1);
    ARRAY(k,PME_ORDER) = ARRAY(k,PME_ORDER-1);
    for (int i = PME_ORDER-1; i >= 2; i--)
        ARRAY(k,i) = ARRAY(k,i-1) - ARRAY(k,i);
    ARRAY(k,1) = -ARRAY(k,1);

    // get coefficients for the B-spline third derivative

    k = PME_ORDER - 3;
    ARRAY(k,PME_ORDER-2) = ARRAY(k,PME_ORDER-3);
    for (int i = PME_ORDER-3; i >= 2; i--)
        ARRAY(k,i) = ARRAY(k,i-1) - ARRAY(k,i);
    ARRAY(k,1) = -ARRAY(k,1);
    ARRAY(k,PME_ORDER-1) = ARRAY(k,PME_ORDER-2);
    for (int i = PME_ORDER-2; i >= 2; i--)
        ARRAY(k,i) = ARRAY(k,i-1) - ARRAY(k,i);
    ARRAY(k,1) = -ARRAY(k,1);
    ARRAY(k,PME_ORDER) = ARRAY(k,PME_ORDER-1);
    for (int i = PME_ORDER-1; i >= 2; i--)
        ARRAY(k,i) = ARRAY(k,i-1) - ARRAY(k,i);
    ARRAY(k,1) = -ARRAY(k,1);

    // copy coefficients from temporary to permanent storage

    for (int i = 1; i <= PME_ORDER; i++)
        thetai[i-1] = make_real4(ARRAY(PME_ORDER,i), ARRAY(PME_ORDER-1,i), ARRAY(PME_ORDER-2,i), ARRAY(PME_ORDER-3,i));
}
#endif


/**
 * Convert the fixed multipoles from Cartesian to fractional coordinates.
 */
KERNEL void transformMultipolesToFractionalCoordinates(GLOBAL const real* RESTRICT labDipole,
        GLOBAL const real* RESTRICT labQXX, GLOBAL const real* RESTRICT labQXY, GLOBAL const real* RESTRICT labQXZ, GLOBAL const real* RESTRICT labQYY, GLOBAL const real* RESTRICT labQYZ,
        GLOBAL real* RESTRICT fracDipole, GLOBAL real* RESTRICT fracQuadrupole, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    // Build matrices for transforming the dipoles and quadrupoles.

    LOCAL real a[3][3];
    if (LOCAL_ID == 0) {
        a[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        a[0][1] = GRID_SIZE_X*recipBoxVecY.x;
        a[0][2] = GRID_SIZE_X*recipBoxVecZ.x;
        a[1][0] = GRID_SIZE_Y*recipBoxVecX.y;
        a[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        a[1][2] = GRID_SIZE_Y*recipBoxVecZ.y;
        a[2][0] = GRID_SIZE_Z*recipBoxVecX.z;
        a[2][1] = GRID_SIZE_Z*recipBoxVecY.z;
        a[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;
    int index1[] = {0, 0, 0, 1, 1, 2};
    int index2[] = {0, 1, 2, 1, 2, 2};
    LOCAL real b[6][6];
    if (LOCAL_ID < 36) {
        int i = LOCAL_ID/6;
        int j = LOCAL_ID-6*i;
        b[i][j] = a[index1[i]][index1[j]]*a[index2[i]][index2[j]];
        if (index1[i] != index2[i])
            b[i][j] += a[index1[i]][index2[j]]*a[index2[i]][index1[j]];
    }
    SYNC_THREADS;

    // Transform the multipoles.

    real quadScale[] = {1, 2, 2, 1, 2, 1};
    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
        for (int j = 0; j < 3; j++) {
            real dipole = 0;
            for (int k = 0; k < 3; k++)
                dipole += a[j][k]*labDipole[3*i+k];
            fracDipole[3*i+j] = dipole;
        }
        for (int j = 0; j < 6; j++) {
            real quadrupole = quadScale[0]*b[j][0]*labQXX[i] +
                              quadScale[1]*b[j][1]*labQXY[i] +
                              quadScale[2]*b[j][2]*labQXZ[i] +
                              quadScale[3]*b[j][3]*labQYY[i] +
                              quadScale[4]*b[j][4]*labQYZ[i] -
                              quadScale[5]*b[j][5]*(labQXX[i]+labQYY[i]);
            fracQuadrupole[6*i+j] = quadrupole;
        }
    }
}

/**
 * Convert the potential from fractional to Cartesian coordinates.
 */
KERNEL void transformPotentialToCartesianCoordinates(GLOBAL const real* RESTRICT fphi, GLOBAL real* RESTRICT cphi, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    // Build matrices for transforming the potential.

    LOCAL real a[3][3];
    if (LOCAL_ID == 0) {
        a[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        a[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        a[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        a[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        a[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        a[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        a[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        a[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        a[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;
    int index1[] = {0, 1, 2, 0, 0, 1};
    int index2[] = {0, 1, 2, 1, 2, 2};
    LOCAL real b[6][6];
    if (LOCAL_ID < 36) {
        int i = LOCAL_ID/6;
        int j = LOCAL_ID-6*i;
        b[i][j] = a[index1[i]][index1[j]]*a[index2[i]][index2[j]];
        if (index1[j] != index2[j])
            b[i][j] += (i < 3 ? b[i][j] : a[index1[i]][index2[j]]*a[index2[i]][index1[j]]);
    }
    SYNC_THREADS;

    // Transform the potential.

    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
        cphi[10*i] = fphi[i];
        cphi[10*i+1] = a[0][0]*fphi[i+NUM_ATOMS*1] + a[0][1]*fphi[i+NUM_ATOMS*2] + a[0][2]*fphi[i+NUM_ATOMS*3];
        cphi[10*i+2] = a[1][0]*fphi[i+NUM_ATOMS*1] + a[1][1]*fphi[i+NUM_ATOMS*2] + a[1][2]*fphi[i+NUM_ATOMS*3];
        cphi[10*i+3] = a[2][0]*fphi[i+NUM_ATOMS*1] + a[2][1]*fphi[i+NUM_ATOMS*2] + a[2][2]*fphi[i+NUM_ATOMS*3];
        for (int j = 0; j < 6; j++) {
            cphi[10*i+4+j] = 0;
            for (int k = 0; k < 6; k++)
                cphi[10*i+4+j] += b[j][k]*fphi[i+NUM_ATOMS*(4+k)];
        }
    }
}

KERNEL void transformPotentialThirdDerivativesToCartesian(GLOBAL real* RESTRICT phi, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    LOCAL real a[3][3];
    if (LOCAL_ID == 0) {
        a[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        a[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        a[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        a[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        a[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        a[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        a[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        a[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        a[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;

    LOCAL real c[10][10];
    if (LOCAL_ID < 100) {
        const int row = LOCAL_ID/10;
        const int col = LOCAL_ID-row*10;
        const int cartSlots[10][3] = {
            {0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {0, 0, 1}, {0, 0, 2},
            {0, 1, 1}, {1, 1, 2}, {0, 2, 2}, {1, 2, 2}, {0, 1, 2}
        };
        real coeff = 0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 3; k++) {
                    int count0 = (i == 0) + (j == 0) + (k == 0);
                    int count1 = (i == 1) + (j == 1) + (k == 1);
                    int mappedCol = -1;
                    if (count0 == 3)
                        mappedCol = 0;
                    else if (count1 == 3)
                        mappedCol = 1;
                    else if (count0 == 0 && count1 == 0)
                        mappedCol = 2;
                    else if (count0 == 2 && count1 == 1)
                        mappedCol = 3;
                    else if (count0 == 2 && count1 == 0)
                        mappedCol = 4;
                    else if (count0 == 1 && count1 == 2)
                        mappedCol = 5;
                    else if (count0 == 0 && count1 == 2)
                        mappedCol = 6;
                    else if (count0 == 1 && count1 == 0)
                        mappedCol = 7;
                    else if (count0 == 0 && count1 == 1)
                        mappedCol = 8;
                    else
                        mappedCol = 9;
                    if (mappedCol == col) {
                        coeff += a[cartSlots[row][0]][i]*a[cartSlots[row][1]][j]*a[cartSlots[row][2]][k];
                    }
                }
            }
        }
        c[row][col] = coeff;
    }
    SYNC_THREADS;

    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        real f[10];
        real out[10];
        for (int component = 0; component < 10; component++)
            f[component] = phi[atom+NUM_ATOMS*(10+component)];
        for (int row = 0; row < 10; row++) {
            out[row] = 0;
            for (int col = 0; col < 10; col++)
                out[row] += c[row][col]*f[col];
        }
        for (int component = 0; component < 10; component++)
            phi[atom+NUM_ATOMS*(10+component)] = out[component];
    }
}

// (D) __launch_bounds__(64, 8) attempt to force higher occupancy by trading
// register spills for parallelism. Default compile = 254 reg/thread, 1 block/SM,
// Occ 11% (theoretical 12.5%, register-bound). Forcing 8 blocks/SM tells nvcc
// to fit under 32 regs/thread budget, which forces spilling theta1/theta2/theta3
// arrays (PME_ORDER * real4 each) to local memory backed by L1. The tradeoff
// trades 254-reg fast access for 32-reg + L1 spill access; result is measured.
#ifdef __CUDACC__
KERNEL __launch_bounds__(64, 8) void gridSpreadFixedMultipoles(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT fracDipole,
#else
KERNEL void gridSpreadFixedMultipoles(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT fracDipole,
#endif
        GLOBAL const real* RESTRICT fracQuadrupole,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#elif defined(HIPPO_REAL_GRID)
        GLOBAL real* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#if defined(USE_ESP) || defined(USE_HIPPO_ESP)
        , GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs,
        GLOBAL const real* RESTRICT espSpreadDer2Coeffs, GLOBAL const real* RESTRICT espSpreadDer3Coeffs
#endif
        , int atomStart, int atomCount
        ) {
#if (!defined(USE_ESP) || defined(AMOEBA_ESP_BSPLINE_BASIS)) && !defined(USE_HIPPO_ESP)
#if __CUDA_ARCH__ < 500
    real array[PME_ORDER*PME_ORDER];
#else
    // We have shared memory to spare, and putting the workspace array there reduces the load on L2 cache.
    LOCAL real sharedArray[PME_ORDER*PME_ORDER*64];
    real* array = &sharedArray[PME_ORDER*PME_ORDER*LOCAL_ID];
#endif
#endif
    real4 theta1[PME_ORDER];
    real4 theta2[PME_ORDER];
    real4 theta3[PME_ORDER];

    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);
        real atomCharge = coreCharge[m]+valenceCharge[m];
        real atomDipoleX = fracDipole[m*3];
        real atomDipoleY = fracDipole[m*3+1];
        real atomDipoleZ = fracDipole[m*3+2];
#ifdef AMOEBA_ESP_NEGATE_ODD_RANK_SOURCE
        atomDipoleX = -atomDipoleX;
        atomDipoleY = -atomDipoleY;
        atomDipoleZ = -atomDipoleZ;
#endif
        real atomQuadrupoleXX = fracQuadrupole[m*6];
        real atomQuadrupoleXY = fracQuadrupole[m*6+1];
        real atomQuadrupoleXZ = fracQuadrupole[m*6+2];
        real atomQuadrupoleYY = fracQuadrupole[m*6+3];
        real atomQuadrupoleYZ = fracQuadrupole[m*6+4];
        real atomQuadrupoleZZ = fracQuadrupole[m*6+5];
#ifdef AMOEBA_ESP_DEBUG_KEEP_QUAD_DIAG_ONLY
        atomQuadrupoleXY = 0;
        atomQuadrupoleXZ = 0;
        atomQuadrupoleYZ = 0;
#endif
#ifdef AMOEBA_ESP_DEBUG_KEEP_QUAD_MIXED_ONLY
        atomQuadrupoleXX = 0;
        atomQuadrupoleYY = 0;
        atomQuadrupoleZZ = 0;
#endif

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
#if   defined(USE_HIPPO_ESP)
        int ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_X);
        int igrid1 = ifr;
#else
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
#endif
#if   defined(USE_HIPPO_ESP)
        computeEspPoint(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#else
        computeBSplinePoint(theta1, w, array);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
#if   defined(USE_HIPPO_ESP)
        ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_Y);
        int igrid2 = ifr;
#else
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
#endif
#if   defined(USE_HIPPO_ESP)
        computeEspPoint(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#else
        computeBSplinePoint(theta2, w, array);
#endif
        w = pos.z*recipBoxVecZ.z;
#if   defined(USE_HIPPO_ESP)
        ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_Z);
        int igrid3 = ifr;
#else
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
#endif
#if   defined(USE_HIPPO_ESP)
        computeEspPoint(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#else
        computeBSplinePoint(theta3, w, array);
#endif
        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);

        // Spread the charge from this atom onto each grid point.

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int xbase = igrid1+ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
            real4 t = theta1[ix];

            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real4 u = theta2[
#ifdef AMOEBA_ESP_GATHER_REVERSE_Y
                    PME_ORDER-1-iy
#else
                    iy
#endif
                ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Y
                u.y = -u.y;
                u.w = -u.w;
#endif
                real term0 = atomCharge*t.x*u.x + atomDipoleY*t.x*u.y + atomQuadrupoleYY*t.x*u.z + atomDipoleX*t.y*u.x + atomQuadrupoleXY*t.y*u.y + atomQuadrupoleXX*t.z*u.x;
                real term1 = atomDipoleZ*t.x*u.x + atomQuadrupoleYZ*t.x*u.y + atomQuadrupoleXZ*t.y*u.x;
                real term2 = atomQuadrupoleZZ*t.x*u.x;

                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = igrid3+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = ybase + zindex;
                    real4 v = theta3[iz];
                    real add = term0*v.x + term1*v.y + term2*v.z;
#if defined(HIPPO_REAL_GRID)
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[index], (mm_ulong) realToFixedPoint(add));
    #else
                    ATOMIC_ADD(&pmeGrid[index], add);
    #endif
#else
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add));
    #else
                    ATOMIC_ADD(&pmeGrid[index].x, add);
    #endif
#endif
                }
            }
        }
    }
}


KERNEL void gridSpreadInducedDipoles(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#elif defined(HIPPO_REAL_GRID)
        GLOBAL real* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#if defined(USE_ESP) || defined(USE_HIPPO_ESP)
        , GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs
#endif
        , int atomStart, int atomCount
        ) {
#if !defined(USE_ESP) && !defined(USE_HIPPO_ESP)
#if __CUDA_ARCH__ < 500
    real array[PME_ORDER*PME_ORDER];
#else
    // We have shared memory to spare, and putting the workspace array there reduces the load on L2 cache.
    LOCAL real sharedArray[PME_ORDER*PME_ORDER*64];
    real* array = &sharedArray[PME_ORDER*PME_ORDER*LOCAL_ID];
#endif
#else
    // Induced spreading only uses W and W', so avoid evaluating unused higher derivatives on the ESP path.
    real2 theta1[PME_ORDER];
    real2 theta2[PME_ORDER];
    real2 theta3[PME_ORDER];
#endif
#if !defined(USE_ESP) && !defined(USE_HIPPO_ESP)
    real4 theta1[PME_ORDER];
    real4 theta2[PME_ORDER];
    real4 theta3[PME_ORDER];
#endif
    LOCAL real cartToFrac[3][3];
    if (LOCAL_ID == 0) {
        cartToFrac[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        cartToFrac[0][1] = GRID_SIZE_X*recipBoxVecY.x;
        cartToFrac[0][2] = GRID_SIZE_X*recipBoxVecZ.x;
        cartToFrac[1][0] = GRID_SIZE_Y*recipBoxVecX.y;
        cartToFrac[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        cartToFrac[1][2] = GRID_SIZE_Y*recipBoxVecZ.y;
        cartToFrac[2][0] = GRID_SIZE_Z*recipBoxVecX.z;
        cartToFrac[2][1] = GRID_SIZE_Z*recipBoxVecY.z;
        cartToFrac[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;

    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);
        real3 cinducedDipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
        real3 finducedDipole = make_real3(cinducedDipole.x*cartToFrac[0][0] + cinducedDipole.y*cartToFrac[0][1] + cinducedDipole.z*cartToFrac[0][2],
                                          cinducedDipole.x*cartToFrac[1][0] + cinducedDipole.y*cartToFrac[1][1] + cinducedDipole.z*cartToFrac[1][2],
                                          cinducedDipole.x*cartToFrac[2][0] + cinducedDipole.y*cartToFrac[2][1] + cinducedDipole.z*cartToFrac[2][2]);

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
#if   defined(USE_HIPPO_ESP)
        int ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_X);
        int igrid1 = ifr;
#else
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
#endif
#if   defined(USE_HIPPO_ESP)
        computeEspPointFirstDerivatives(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs);
#else
        computeBSplinePoint(theta1, w, array);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
#if   defined(USE_HIPPO_ESP)
        ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_Y);
        int igrid2 = ifr;
#else
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
#endif
#if   defined(USE_HIPPO_ESP)
        computeEspPointFirstDerivatives(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs);
#else
        computeBSplinePoint(theta2, w, array);
#endif
        w = pos.z*recipBoxVecZ.z;
#if   defined(USE_HIPPO_ESP)
        ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_Z);
        int igrid3 = ifr;
#else
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
#endif
#if   defined(USE_HIPPO_ESP)
        computeEspPointFirstDerivatives(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs);
#else
        computeBSplinePoint(theta3, w, array);
#endif
        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);

        // Spread the charge from this atom onto each grid point.

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int xbase = igrid1+ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
#if   defined(USE_HIPPO_ESP)
            real2 t = theta1[ix];
#else
            real4 t = theta1[ix];
#endif

            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
#if defined(USE_ESP) || defined(USE_HIPPO_ESP)
                real2 u = theta2[iy];
#else
                real4 u = theta2[
#ifdef AMOEBA_ESP_GATHER_REVERSE_Y
                    PME_ORDER-1-iy
#else
                    iy
#endif
                ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Y
                u.y = -u.y;
                u.w = -u.w;
#endif
#endif
                real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                real term11 = finducedDipole.z*t.x*u.x;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = igrid3+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = ybase + zindex;
#if   defined(USE_HIPPO_ESP)
                    real2 v = theta3[iz];
#else
                    real4 v = theta3[iz];
#endif

                    real add1 = term01*v.x + term11*v.y;
#if defined(HIPPO_REAL_GRID)
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[index], (mm_ulong) realToFixedPoint(add1));
    #else
                    ATOMIC_ADD(&pmeGrid[index], add1);
    #endif
#else
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
    #else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
    #endif
#endif
                }
            }
        }
    }
}

#ifdef USE_HIPPO_ESP
KERNEL void updateHippoEspReciprocalGeometryCache(GLOBAL const real4* RESTRICT posq,
        GLOBAL int4* RESTRICT gridIndexCache, GLOBAL real* RESTRICT theta1Cache,
        GLOBAL real* RESTRICT theta2Cache, GLOBAL real* RESTRICT theta3Cache,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs
#ifdef HIPPO_ESP_CACHE_DERIVATIVES
        , GLOBAL real* RESTRICT thetaDer1Cache, GLOBAL real* RESTRICT thetaDer2Cache,
        GLOBAL real* RESTRICT thetaDer3Cache, GLOBAL const real* RESTRICT espSpreadDerCoeffs
#endif
        ) {
#ifdef HIPPO_ESP_CACHE_DERIVATIVES
    real2 theta1[PME_ORDER];
    real2 theta2[PME_ORDER];
    real2 theta3[PME_ORDER];
#else
    real theta1[PME_ORDER];
    real theta2[PME_ORDER];
    real theta3[PME_ORDER];
#endif
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int igrid1 = hippoComputeEspGridIndex(&w, GRID_SIZE_X);
#ifdef HIPPO_ESP_CACHE_DERIVATIVES
        computeEspPointFirstDerivatives(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs);
#else
        computeEspValues(theta1, w, espSpreadCoeffs);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        int igrid2 = hippoComputeEspGridIndex(&w, GRID_SIZE_Y);
#ifdef HIPPO_ESP_CACHE_DERIVATIVES
        computeEspPointFirstDerivatives(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs);
#else
        computeEspValues(theta2, w, espSpreadCoeffs);
#endif
        w = pos.z*recipBoxVecZ.z;
        int igrid3 = hippoComputeEspGridIndex(&w, GRID_SIZE_Z);
#ifdef HIPPO_ESP_CACHE_DERIVATIVES
        computeEspPointFirstDerivatives(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs);
#else
        computeEspValues(theta3, w, espSpreadCoeffs);
#endif

        gridIndexCache[m] = make_int4(igrid1, igrid2, igrid3, 0);
        for (int i = 0; i < PME_ORDER; i++) {
            const int index = i*NUM_ATOMS+m;
#ifdef HIPPO_ESP_CACHE_DERIVATIVES
            theta1Cache[index] = theta1[i].x;
            theta2Cache[index] = theta2[i].x;
            theta3Cache[index] = theta3[i].x;
            thetaDer1Cache[index] = theta1[i].y;
            thetaDer2Cache[index] = theta2[i].y;
            thetaDer3Cache[index] = theta3[i].y;
#else
            theta1Cache[index] = theta1[i];
            theta2Cache[index] = theta2[i];
            theta3Cache[index] = theta3[i];
#endif
        }
    }
}

#ifdef HIPPO_ESP_CACHE_DERIVATIVES
KERNEL void gridSpreadInducedDipolesCachedHippo(GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL const real* RESTRICT theta1Cache,
        GLOBAL const real* RESTRICT theta2Cache, GLOBAL const real* RESTRICT theta3Cache,
        GLOBAL const real* RESTRICT thetaDer1Cache, GLOBAL const real* RESTRICT thetaDer2Cache,
        GLOBAL const real* RESTRICT thetaDer3Cache,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#elif defined(HIPPO_REAL_GRID)
        GLOBAL real* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    LOCAL real cartToFrac[3][3];
    LOCAL int4 grid[HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK];
    LOCAL real3 fractionalDipole[HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK];
    LOCAL real2 theta1[HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 theta2[HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 theta3[HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK][PME_ORDER];
    const int atomSlot = LOCAL_ID/HIPPO_ESP_CACHED_SPREAD_THREADS_PER_ATOM;
    const int atomThread = LOCAL_ID-atomSlot*HIPPO_ESP_CACHED_SPREAD_THREADS_PER_ATOM;
    if (LOCAL_ID == 0) {
        cartToFrac[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        cartToFrac[0][1] = GRID_SIZE_X*recipBoxVecY.x;
        cartToFrac[0][2] = GRID_SIZE_X*recipBoxVecZ.x;
        cartToFrac[1][0] = GRID_SIZE_Y*recipBoxVecX.y;
        cartToFrac[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        cartToFrac[1][2] = GRID_SIZE_Y*recipBoxVecZ.y;
        cartToFrac[2][0] = GRID_SIZE_Z*recipBoxVecX.z;
        cartToFrac[2][1] = GRID_SIZE_Z*recipBoxVecY.z;
        cartToFrac[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;

    const int numAtomBatches = (NUM_ATOMS+HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK-1)/HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomBatch*HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK+atomSlot;
        const bool hasAtom = (m < NUM_ATOMS);
        if (hasAtom) {
            if (atomThread == 0) {
                real3 dipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
                fractionalDipole[atomSlot] = make_real3(
                        dipole.x*cartToFrac[0][0]+dipole.y*cartToFrac[0][1]+dipole.z*cartToFrac[0][2],
                        dipole.x*cartToFrac[1][0]+dipole.y*cartToFrac[1][1]+dipole.z*cartToFrac[1][2],
                        dipole.x*cartToFrac[2][0]+dipole.y*cartToFrac[2][1]+dipole.z*cartToFrac[2][2]);
                grid[atomSlot] = gridIndexCache[m];
            }
            if (atomThread < PME_ORDER) {
                const int index = atomThread*NUM_ATOMS+m;
                theta1[atomSlot][atomThread] = make_real2(theta1Cache[index], thetaDer1Cache[index]);
                theta2[atomSlot][atomThread] = make_real2(theta2Cache[index], thetaDer2Cache[index]);
                theta3[atomSlot][atomThread] = make_real2(theta3Cache[index], thetaDer3Cache[index]);
            }
        }
        SYNC_THREADS;

#if PME_ORDER == 5
        if (hasAtom && atomThread < PME_ORDER*PME_ORDER) {
            const int iy = atomThread/PME_ORDER;
            const int iz = atomThread-iy*PME_ORDER;
#else
        if (hasAtom) {
            const int iz = atomThread;
#endif
            const int4 atomGrid = grid[atomSlot];
            const real3 dipole = fractionalDipole[atomSlot];
            int zindex = atomGrid.z+iz;
            zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            const real2 tz = theta3[atomSlot][iz];
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int xindex = atomGrid.x+ix;
                xindex -= (xindex >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                const int xbase = xindex*GRID_SIZE_Y*GRID_SIZE_Z;
                const real2 tx = theta1[atomSlot][ix];
#if PME_ORDER == 5
                int yindex = atomGrid.y+iy;
                yindex -= (yindex >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                const real2 ty = theta2[atomSlot][iy];
                const real term0 = dipole.y*tx.x*ty.y+dipole.x*tx.y*ty.x;
                const real term1 = dipole.z*tx.x*ty.x;
                const int index = xbase+yindex*GRID_SIZE_Z+zindex;
                const real value = term0*tz.x+term1*tz.y;
#if defined(USE_FIXED_POINT_CHARGE_SPREADING) && defined(HIPPO_REAL_GRID)
                ATOMIC_ADD(&pmeGrid[index], (mm_ulong) realToFixedPoint(value));
#elif defined(USE_FIXED_POINT_CHARGE_SPREADING)
                ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(value));
#elif defined(HIPPO_REAL_GRID)
                ATOMIC_ADD(&pmeGrid[index], value);
#else
                ATOMIC_ADD(&pmeGrid[index].x, value);
#endif
#else
                for (int iy = 0; iy < PME_ORDER; iy++) {
                    int yindex = atomGrid.y+iy;
                    yindex -= (yindex >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    const real2 ty = theta2[atomSlot][iy];
                    const real term0 = dipole.y*tx.x*ty.y+dipole.x*tx.y*ty.x;
                    const real term1 = dipole.z*tx.x*ty.x;
                    const int index = xbase+yindex*GRID_SIZE_Z+zindex;
                    const real value = term0*tz.x+term1*tz.y;
#if defined(USE_FIXED_POINT_CHARGE_SPREADING) && defined(HIPPO_REAL_GRID)
                    ATOMIC_ADD(&pmeGrid[index], (mm_ulong) realToFixedPoint(value));
#elif defined(USE_FIXED_POINT_CHARGE_SPREADING)
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(value));
#elif defined(HIPPO_REAL_GRID)
                    ATOMIC_ADD(&pmeGrid[index], value);
#else
                    ATOMIC_ADD(&pmeGrid[index].x, value);
#endif
                }
#endif
            }
        }
        SYNC_THREADS;
    }
}
#endif
#endif

KERNEL void finishSpreadCharge(GLOBAL const mm_long* RESTRICT pmeGridLong, GLOBAL real* RESTRICT pmeGrid) {
#if defined(HIPPO_REAL_GRID)
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#else
    const unsigned int gridSize = 2*GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    real scale = 1/(real) 0x100000000;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        pmeGrid[index] = scale*pmeGridLong[index];
}

KERNEL void reciprocalConvolution(GLOBAL real2* RESTRICT pmeGrid,
#ifndef USE_HIPPO_ESP
        GLOBAL const real* RESTRICT pmeBsplineModuliX, GLOBAL const real* RESTRICT pmeBsplineModuliY,
        GLOBAL const real* RESTRICT pmeBsplineModuliZ,
#endif
        real4 periodicBoxSize,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#if defined(USE_ESP) || defined(USE_HIPPO_ESP)
        , GLOBAL const real* RESTRICT espInvModuliX, GLOBAL const real* RESTRICT espInvModuliY,
        GLOBAL const real* RESTRICT espInvModuliZ, GLOBAL const real* RESTRICT espSplitChebCoeffs
#endif
        ) {
#if defined(HIPPO_REAL_GRID)
    // R2C stores into a half complex matrix where the last dimension is cut by half
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
#ifndef USE_HIPPO_ESP
    real expFactor = M_PI*M_PI/(EWALD_ALPHA*EWALD_ALPHA);
#endif
#if defined(USE_ESP) || defined(USE_HIPPO_ESP)
    real scaleFactor = (real) 0.5f*RECIP(M_PI*periodicBoxSize.x*periodicBoxSize.y*periodicBoxSize.z);
#else
    real scaleFactor = RECIP(M_PI*periodicBoxSize.x*periodicBoxSize.y*periodicBoxSize.z);
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
#if defined(HIPPO_REAL_GRID)
        int kx = index/(GRID_SIZE_Y*(GRID_SIZE_Z/2+1));
        int remainder = index-kx*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
        int ky = remainder/(GRID_SIZE_Z/2+1);
        int kz = remainder-ky*(GRID_SIZE_Z/2+1);
#else
        int kx = index/(GRID_SIZE_Y*GRID_SIZE_Z);
        int remainder = index-kx*GRID_SIZE_Y*GRID_SIZE_Z;
        int ky = remainder/GRID_SIZE_Z;
        int kz = remainder-ky*GRID_SIZE_Z;
#endif
        if (kx == 0 && ky == 0 && kz == 0) {
            pmeGrid[index] = make_real2(0, 0);
            continue;
        }
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        real mhx = mx*recipBoxVecX.x;
        real mhy = mx*recipBoxVecY.x+my*recipBoxVecY.y;
        real mhz = mx*recipBoxVecZ.x+my*recipBoxVecZ.y+mz*recipBoxVecZ.z;
#ifndef USE_HIPPO_ESP
        real bx = pmeBsplineModuliX[kx];
        real by = pmeBsplineModuliY[ky];
        real bz = pmeBsplineModuliZ[kz];
#endif
        real2 grid = pmeGrid[index];
        real m2 = mhx*mhx+mhy*mhy+mhz*mhz;
#if   defined(USE_HIPPO_ESP)
        real arg = SQRT(m2)*(real) ESP_ARG_SCALE;
        real splitVal = (arg > (real) 1 ? (real) 0 : espEvaluateChebyshev(espSplitChebCoeffs, arg));
        real eterm = scaleFactor*splitVal*((real) espInvModuliX[kx])*((real) espInvModuliY[ky])*((real) espInvModuliZ[kz])/m2;
#else
        real denom = m2*bx*by*bz;
        real eterm = scaleFactor*EXP(-expFactor*m2)/denom;
#endif
        pmeGrid[index] = make_real2(grid.x*eterm, grid.y*eterm);
    }
}

#ifdef USE_HIPPO_ESP
KERNEL void copyComplexGrid(GLOBAL const real2* RESTRICT src, GLOBAL real2* RESTRICT dst) {
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        dst[index] = src[index];
}

KERNEL void applyFractionalDerivativeToGrid(GLOBAL real2* RESTRICT pmeGrid, int derivX, int derivY, int derivZ) {
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        int kx = index/(GRID_SIZE_Y*GRID_SIZE_Z);
        int remainder = index-kx*GRID_SIZE_Y*GRID_SIZE_Z;
        int ky = remainder/GRID_SIZE_Z;
        int kz = remainder-ky*GRID_SIZE_Z;
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        const real scaleX = (real) (2*M_PI*mx/(real) GRID_SIZE_X);
        const real scaleY = (real) (2*M_PI*my/(real) GRID_SIZE_Y);
        const real scaleZ = (real) (2*M_PI*mz/(real) GRID_SIZE_Z);
        real2 factor = complexMul(complexMul(complexIkmPower(scaleX, derivX),
                                             complexIkmPower(scaleY, derivY)),
                                  complexIkmPower(scaleZ, derivZ));
        pmeGrid[index] = complexMul(pmeGrid[index], factor);
    }
}

KERNEL void prepareFractionalDerivativePair(GLOBAL const real2* RESTRICT source, GLOBAL real2* RESTRICT target,
        int deriv1X, int deriv1Y, int deriv1Z, int deriv2X, int deriv2Y, int deriv2Z) {
    // Pack two Hermitian derivative spectra A and B as A+iB, so one complex inverse FFT
    // returns their real fields in separate output components.
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        int kx = index/(GRID_SIZE_Y*GRID_SIZE_Z);
        int remainder = index-kx*GRID_SIZE_Y*GRID_SIZE_Z;
        int ky = remainder/GRID_SIZE_Z;
        int kz = remainder-ky*GRID_SIZE_Z;
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        const real scaleX = (real) (2*M_PI*mx/(real) GRID_SIZE_X);
        const real scaleY = (real) (2*M_PI*my/(real) GRID_SIZE_Y);
        const real scaleZ = (real) (2*M_PI*mz/(real) GRID_SIZE_Z);
        real2 factor1 = complexMul(complexMul(complexIkmPower(scaleX, deriv1X),
                                              complexIkmPower(scaleY, deriv1Y)),
                                   complexIkmPower(scaleZ, deriv1Z));
        real2 factor2 = complexMul(complexMul(complexIkmPower(scaleX, deriv2X),
                                              complexIkmPower(scaleY, deriv2Y)),
                                   complexIkmPower(scaleZ, deriv2Z));
        // Odd derivatives at an even-grid Nyquist frequency violate Hermitian symmetry.  The
        // scalar path discarded that imaginary result, so project those modes to zero here.
        int nyquistParity1 = 0;
        int nyquistParity2 = 0;
#if GRID_SIZE_X%2 == 0
        if (kx == GRID_SIZE_X/2) {
            nyquistParity1 += deriv1X;
            nyquistParity2 += deriv2X;
        }
#endif
#if GRID_SIZE_Y%2 == 0
        if (ky == GRID_SIZE_Y/2) {
            nyquistParity1 += deriv1Y;
            nyquistParity2 += deriv2Y;
        }
#endif
#if GRID_SIZE_Z%2 == 0
        if (kz == GRID_SIZE_Z/2) {
            nyquistParity1 += deriv1Z;
            nyquistParity2 += deriv2Z;
        }
#endif
        if ((nyquistParity1 & 1) != 0)
            factor1 = make_real2(0, 0);
        if ((nyquistParity2 & 1) != 0)
            factor2 = make_real2(0, 0);
        real2 value1 = complexMul(source[index], factor1);
        real2 value2 = complexMul(source[index], factor2);
        target[index] = make_real2(value1.x-value2.y, value1.y+value2.x);
    }
}

KERNEL void interpolateGridToPhiComponent(
        GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT phi, int component,
        GLOBAL const real4* RESTRICT posq, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs) {
    real theta1[PME_ORDER];
    real theta2[PME_ORDER];
    real theta3[PME_ORDER];
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_X);
        int igrid1 = ifr;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_Y);
        int igrid2 = ifr;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = hippoComputeEspGridIndex(&w, GRID_SIZE_Z);
        int igrid3 = ifr;
        computeEspValues(theta3, w, espSpreadCoeffs);

        real value = 0;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real tx = theta1[ix];
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real txy = tx*theta2[iy];
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    value += txy*theta3[iz]*pmeGrid[gridIndex].x;
                }
            }
        }
        phi[m+NUM_ATOMS*component] = value;
    }
}

KERNEL void interpolateGridToPhiPair(
        GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT phi, int component1, int component2,
        GLOBAL const real4* RESTRICT posq, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs) {
    real theta1[PME_ORDER];
    real theta2[PME_ORDER];
    real theta3[PME_ORDER];
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int igrid1 = hippoComputeEspGridIndex(&w, GRID_SIZE_X);
        computeEspValues(theta1, w, espSpreadCoeffs);
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        int igrid2 = hippoComputeEspGridIndex(&w, GRID_SIZE_Y);
        computeEspValues(theta2, w, espSpreadCoeffs);
        w = pos.z*recipBoxVecZ.z;
        int igrid3 = hippoComputeEspGridIndex(&w, GRID_SIZE_Z);
        computeEspValues(theta3, w, espSpreadCoeffs);

        real2 value = make_real2(0, 0);
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real tx = theta1[ix];
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real txy = tx*theta2[iy];
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real weight = txy*theta3[iz];
                    real2 gridValue = pmeGrid[gridIndex];
                    value.x += weight*gridValue.x;
                    value.y += weight*gridValue.y;
                }
            }
        }
        phi[m+NUM_ATOMS*component1] = value.x;
        phi[m+NUM_ATOMS*component2] = value.y;
    }
}

#ifdef USE_HIPPO_ESP
#ifndef HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK
#define HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK 8
#endif
KERNEL void interpolateGridToPhiPairCached(
        GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT phi, int component1, int component2,
        GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL const real* RESTRICT theta1Cache,
        GLOBAL const real* RESTRICT theta2Cache, GLOBAL const real* RESTRICT theta3Cache) {
    LOCAL real2 partial[HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK][PME_ORDER];
    const int atomSlot = LOCAL_ID/PME_ORDER;
    const int zlane = LOCAL_ID-atomSlot*PME_ORDER;
    const int numAtomBatches = (NUM_ATOMS+HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK-1)/HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomBatch*HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK+atomSlot;
        real2 value = make_real2(0, 0);
        if (m < NUM_ATOMS) {
            int4 grid = gridIndexCache[m];
            int k = grid.z+zlane;
            k -= (k >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            const real tz = theta3Cache[zlane*NUM_ATOMS+m];
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int i = grid.x+ix-(grid.x+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                real tx = theta1Cache[ix*NUM_ATOMS+m];
                for (int iy = 0; iy < PME_ORDER; iy++) {
                    int j = grid.y+iy-(grid.y+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    const int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z+j*GRID_SIZE_Z+k;
                    const real weight = tx*theta2Cache[iy*NUM_ATOMS+m]*tz;
                    const real2 gridValue = pmeGrid[gridIndex];
                    value.x += weight*gridValue.x;
                    value.y += weight*gridValue.y;
                }
            }
        }
        partial[atomSlot][zlane] = value;
        SYNC_THREADS;
        if (zlane == 0 && m < NUM_ATOMS) {
            for (int iz = 1; iz < PME_ORDER; iz++) {
                value.x += partial[atomSlot][iz].x;
                value.y += partial[atomSlot][iz].y;
            }
            phi[m+NUM_ATOMS*component1] = value.x;
            phi[m+NUM_ATOMS*component2] = value.y;
        }
        SYNC_THREADS;
    }
}
#undef HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK
#endif

// Window-derivative gather: the potential and its fractional derivatives up to third order at each atom, from one
// real-space grid (the inverse FFT of the convolved spectrum; its real part on a complex grid), by interpolating with the ESP window
// and its first three derivatives.  This is the adjoint of gridSpreadFixedMultipoles and replaces one inverse FFT per
// pair of derivative components (the Fourier recovery) with one inverse FFT per field.  numComponents is 10 (through
// second derivatives) or 20.
#ifdef HIPPO_REAL_GRID
#define ESP_GATHER_GRID_VALUE(index) pmeGrid[index]
KERNEL void interpolateGridToPhiWindowDerivatives(GLOBAL const real* RESTRICT pmeGrid, GLOBAL real* RESTRICT phi,
#else
#define ESP_GATHER_GRID_VALUE(index) pmeGrid[index].x
KERNEL void interpolateGridToPhiWindowDerivatives(GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT phi,
#endif
        int numComponents, GLOBAL const real4* RESTRICT posq, real4 periodicBoxVecX, real4 periodicBoxVecY,
        real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs,
        GLOBAL const real* RESTRICT espSpreadDer2Coeffs, GLOBAL const real* RESTRICT espSpreadDer3Coeffs) {
    real4 theta1[PME_ORDER];
    real4 theta2[PME_ORDER];
    real4 theta3[PME_ORDER];
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);
        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        const int igrid1 = hippoComputeEspGridIndex(&w, GRID_SIZE_X);
        computeEspPoint(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        const int igrid2 = hippoComputeEspGridIndex(&w, GRID_SIZE_Y);
        computeEspPoint(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
        w = pos.z*recipBoxVecZ.z;
        const int igrid3 = hippoComputeEspGridIndex(&w, GRID_SIZE_Z);
        computeEspPoint(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
        real tuv000 = 0, tuv100 = 0, tuv010 = 0, tuv001 = 0, tuv200 = 0, tuv020 = 0, tuv002 = 0, tuv110 = 0, tuv101 = 0, tuv011 = 0;
        real tuv300 = 0, tuv030 = 0, tuv003 = 0, tuv210 = 0, tuv201 = 0, tuv120 = 0, tuv021 = 0, tuv102 = 0, tuv012 = 0, tuv111 = 0;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            const int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            const real4 v = theta1[ix];
            real tu00 = 0, tu10 = 0, tu01 = 0, tu20 = 0, tu11 = 0, tu02 = 0, tu30 = 0, tu21 = 0, tu12 = 0, tu03 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                const int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                const real4 u = theta2[iy];
                real4 t = make_real4(0, 0, 0, 0);
                const int rowBase = i*GRID_SIZE_Y*GRID_SIZE_Z+j*GRID_SIZE_Z;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    const int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    const real tq = ESP_GATHER_GRID_VALUE(rowBase+k);
                    const real4 tadd = theta3[iz];
                    t.x += tq*tadd.x;
                    t.y += tq*tadd.y;
                    t.z += tq*tadd.z;
                    t.w += tq*tadd.w;
                }
                tu00 += u.x*t.x;
                tu10 += u.y*t.x;
                tu01 += u.x*t.y;
                tu20 += u.z*t.x;
                tu11 += u.y*t.y;
                tu02 += u.x*t.z;
                tu30 += u.w*t.x;
                tu21 += u.z*t.y;
                tu12 += u.y*t.z;
                tu03 += u.x*t.w;
            }
            tuv000 += v.x*tu00;
            tuv100 += v.y*tu00;
            tuv010 += v.x*tu10;
            tuv001 += v.x*tu01;
            tuv200 += v.z*tu00;
            tuv020 += v.x*tu20;
            tuv002 += v.x*tu02;
            tuv110 += v.y*tu10;
            tuv101 += v.y*tu01;
            tuv011 += v.x*tu11;
            tuv300 += v.w*tu00;
            tuv030 += v.x*tu30;
            tuv003 += v.x*tu03;
            tuv210 += v.z*tu10;
            tuv201 += v.z*tu01;
            tuv120 += v.y*tu20;
            tuv021 += v.x*tu21;
            tuv102 += v.y*tu02;
            tuv012 += v.x*tu12;
            tuv111 += v.y*tu11;
        }
        phi[m] = tuv000;
        phi[m+NUM_ATOMS] = tuv100;
        phi[m+NUM_ATOMS*2] = tuv010;
        phi[m+NUM_ATOMS*3] = tuv001;
        phi[m+NUM_ATOMS*4] = tuv200;
        phi[m+NUM_ATOMS*5] = tuv020;
        phi[m+NUM_ATOMS*6] = tuv002;
        phi[m+NUM_ATOMS*7] = tuv110;
        phi[m+NUM_ATOMS*8] = tuv101;
        phi[m+NUM_ATOMS*9] = tuv011;
        if (numComponents > 10) {
            phi[m+NUM_ATOMS*10] = tuv300;
            phi[m+NUM_ATOMS*11] = tuv030;
            phi[m+NUM_ATOMS*12] = tuv003;
            phi[m+NUM_ATOMS*13] = tuv210;
            phi[m+NUM_ATOMS*14] = tuv201;
            phi[m+NUM_ATOMS*15] = tuv120;
            phi[m+NUM_ATOMS*16] = tuv021;
            phi[m+NUM_ATOMS*17] = tuv102;
            phi[m+NUM_ATOMS*18] = tuv012;
            phi[m+NUM_ATOMS*19] = tuv111;
        }
    }
}

KERNEL void copyFirst10PhiComponentsToExtrapolatedPhi(GLOBAL const real* RESTRICT phi, GLOBAL real* RESTRICT extrapolatedPhi, int order) {
    for (int index = GLOBAL_ID; index < 10*NUM_ATOMS; index += GLOBAL_SIZE)
        extrapolatedPhi[order*10*NUM_ATOMS + index] = phi[index];
}

KERNEL void computeFixedFieldFromPhiFourier(
        GLOBAL const real* RESTRICT phi, GLOBAL mm_long* RESTRICT fieldBuffers,
        GLOBAL const real* RESTRICT labDipole, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;
    const real dipoleScale = (real) ESP_SELF_DIPOLE_FIELD_SCALE;
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        const real tuv100 = phi[m+NUM_ATOMS];
        const real tuv010 = phi[m+NUM_ATOMS*2];
        const real tuv001 = phi[m+NUM_ATOMS*3];
        mm_long fieldx = realToFixedPoint(dipoleScale*labDipole[m*3]-tuv100*fracToCart[0][0]-tuv010*fracToCart[0][1]-tuv001*fracToCart[0][2]);
        mm_long fieldy = realToFixedPoint(dipoleScale*labDipole[m*3+1]-tuv100*fracToCart[1][0]-tuv010*fracToCart[1][1]-tuv001*fracToCart[1][2]);
        mm_long fieldz = realToFixedPoint(dipoleScale*labDipole[m*3+2]-tuv100*fracToCart[2][0]-tuv010*fracToCart[2][1]-tuv001*fracToCart[2][2]);
        fieldBuffers[m] = fieldx;
        fieldBuffers[m+PADDED_NUM_ATOMS] = fieldy;
        fieldBuffers[m+2*PADDED_NUM_ATOMS] = fieldz;
    }
}
#endif


#ifndef USE_HIPPO_ESP
KERNEL void computeFixedPotentialFromGrid(
        GLOBAL const real* RESTRICT pmeGrid,
        GLOBAL real* RESTRICT phi, GLOBAL mm_long* RESTRICT fieldBuffers,
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT labDipole, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
        ) {
#if __CUDA_ARCH__ < 500
    real array[PME_ORDER*PME_ORDER];
#else
    // We have shared memory to spare, and putting the workspace array there reduces the load on L2 cache.
    LOCAL real sharedArray[PME_ORDER*PME_ORDER*64];
    real* array = &sharedArray[PME_ORDER*PME_ORDER*LOCAL_ID];
#endif
    real4 theta1[PME_ORDER];
    real4 theta2[PME_ORDER];
    real4 theta3[PME_ORDER];
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;

    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta1, w, array);
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta2, w, array);
        w = pos.z*recipBoxVecZ.z;
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta3, w, array);
        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);
        // Compute the potential from this grid point.

        real tuv000 = 0;
        real tuv001 = 0;
        real tuv010 = 0;
        real tuv100 = 0;
        real tuv200 = 0;
        real tuv020 = 0;
        real tuv002 = 0;
        real tuv110 = 0;
        real tuv101 = 0;
        real tuv011 = 0;
        real tuv300 = 0;
        real tuv030 = 0;
        real tuv003 = 0;
        real tuv210 = 0;
        real tuv201 = 0;
        real tuv120 = 0;
        real tuv021 = 0;
        real tuv102 = 0;
        real tuv012 = 0;
        real tuv111 = 0;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real4 v = theta1[ix];
            real tu00 = 0;
            real tu10 = 0;
            real tu01 = 0;
            real tu20 = 0;
            real tu11 = 0;
            real tu02 = 0;
            real tu30 = 0;
            real tu21 = 0;
            real tu12 = 0;
            real tu03 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real4 u = theta2[
#ifdef AMOEBA_ESP_GATHER_REVERSE_Y
                    PME_ORDER-1-iy
#else
                    iy
#endif
                ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Y
                u.y = -u.y;
                u.w = -u.w;
#endif
                real4 t = make_real4(0, 0, 0, 0);
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real tq = pmeGrid[gridIndex];
                    real4 tadd = theta3[iz];
                    t.x += tq*tadd.x;
                    t.y += tq*tadd.y;
                    t.z += tq*tadd.z;
                    t.w += tq*tadd.w;
                }
                tu00 += u.x*t.x;
                tu10 += u.y*t.x;
                tu01 += u.x*t.y;
                tu20 += u.z*t.x;
                tu11 += u.y*t.y;
                tu02 += u.x*t.z;
                tu30 += u.w*t.x;
                tu21 += u.z*t.y;
                tu12 += u.y*t.z;
                tu03 += u.x*t.w;
            }
            tuv000 += v.x*tu00;
            tuv100 += v.y*tu00;
            tuv010 += v.x*tu10;
            tuv001 += v.x*tu01;
            tuv200 += v.z*tu00;
            tuv020 += v.x*tu20;
            tuv002 += v.x*tu02;
            tuv110 += v.y*tu10;
            tuv101 += v.y*tu01;
            tuv011 += v.x*tu11;
            tuv300 += v.w*tu00;
            tuv030 += v.x*tu30;
            tuv003 += v.x*tu03;
            tuv210 += v.z*tu10;
            tuv201 += v.z*tu01;
            tuv120 += v.y*tu20;
            tuv021 += v.x*tu21;
            tuv102 += v.y*tu02;
            tuv012 += v.x*tu12;
            tuv111 += v.y*tu11;
        }
        phi[m] = tuv000;
        phi[m+NUM_ATOMS] = tuv100;
        phi[m+NUM_ATOMS*2] = tuv010;
        phi[m+NUM_ATOMS*3] = tuv001;
        phi[m+NUM_ATOMS*4] = tuv200;
        phi[m+NUM_ATOMS*5] = tuv020;
        phi[m+NUM_ATOMS*6] = tuv002;
        phi[m+NUM_ATOMS*7] = tuv110;
        phi[m+NUM_ATOMS*8] = tuv101;
        phi[m+NUM_ATOMS*9] = tuv011;
        phi[m+NUM_ATOMS*10] = tuv300;
        phi[m+NUM_ATOMS*11] = tuv030;
        phi[m+NUM_ATOMS*12] = tuv003;
        phi[m+NUM_ATOMS*13] = tuv210;
        phi[m+NUM_ATOMS*14] = tuv201;
        phi[m+NUM_ATOMS*15] = tuv120;
        phi[m+NUM_ATOMS*16] = tuv021;
        phi[m+NUM_ATOMS*17] = tuv102;
        phi[m+NUM_ATOMS*18] = tuv012;
        phi[m+NUM_ATOMS*19] = tuv111;
        real dipoleScale = (4/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI;
        mm_long fieldx = realToFixedPoint(dipoleScale*labDipole[m*3]-tuv100*fracToCart[0][0]-tuv010*fracToCart[0][1]-tuv001*fracToCart[0][2]);
        mm_long fieldy = realToFixedPoint(dipoleScale*labDipole[m*3+1]-tuv100*fracToCart[1][0]-tuv010*fracToCart[1][1]-tuv001*fracToCart[1][2]);
        mm_long fieldz = realToFixedPoint(dipoleScale*labDipole[m*3+2]-tuv100*fracToCart[2][0]-tuv010*fracToCart[2][1]-tuv001*fracToCart[2][2]);
        fieldBuffers[m] = fieldx;
        fieldBuffers[m+PADDED_NUM_ATOMS] = fieldy;
        fieldBuffers[m+2*PADDED_NUM_ATOMS] = fieldz;
    }
}


KERNEL void computeInducedPotentialFromGrid(
        GLOBAL const real* RESTRICT pmeGrid, GLOBAL real* RESTRICT extrapolatedPhi, int order,
        GLOBAL real* RESTRICT phidp, GLOBAL const real4* RESTRICT posq,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, real4 recipBoxVecX,
        real4 recipBoxVecY, real4 recipBoxVecZ
        , int atomStart, int atomCount
        ) {
#if __CUDA_ARCH__ < 500
    real array[PME_ORDER*PME_ORDER];
#else
    // We have shared memory to spare, and putting the workspace array there reduces the load on L2 cache.
    LOCAL real sharedArray[PME_ORDER*PME_ORDER*64];
    real* array = &sharedArray[PME_ORDER*PME_ORDER*LOCAL_ID];
#endif
    real4 theta1[PME_ORDER];
    real4 theta2[PME_ORDER];
    real4 theta3[PME_ORDER];

    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta1, w, array);
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta2, w, array);
        w = pos.z*recipBoxVecZ.z;
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta3, w, array);
        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);

        // Compute the potential from this grid point.

        real tuv000 = 0;
        real tuv001 = 0;
        real tuv010 = 0;
        real tuv100 = 0;
        real tuv200 = 0;
        real tuv020 = 0;
        real tuv002 = 0;
        real tuv110 = 0;
        real tuv101 = 0;
        real tuv011 = 0;
        real tuv300 = 0;
        real tuv030 = 0;
        real tuv003 = 0;
        real tuv210 = 0;
        real tuv201 = 0;
        real tuv120 = 0;
        real tuv021 = 0;
        real tuv102 = 0;
        real tuv012 = 0;
        real tuv111 = 0;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real4 v = theta1[ix];
            real tu00 = 0;
            real tu10 = 0;
            real tu01 = 0;
            real tu20 = 0;
            real tu11 = 0;
            real tu02 = 0;
            real tu30 = 0;
            real tu21 = 0;
            real tu12 = 0;
            real tu03 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real4 u = theta2[
#ifdef AMOEBA_ESP_GATHER_REVERSE_Y
                    PME_ORDER-1-iy
#else
                    iy
#endif
                ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Y
                u.y = -u.y;
                u.w = -u.w;
#endif
                real t0 = 0;
                real t1 = 0;
                real t2 = 0;
                real t3 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real4 tadd = theta3[iz];
                    real tq = pmeGrid[gridIndex];
                    t0 += tq*tadd.x;
                    t1 += tq*tadd.y;
                    t2 += tq*tadd.z;
                    t3 += tq*tadd.w;
                }
                tu00 += u.x*t0;
                tu10 += u.y*t0;
                tu01 += u.x*t1;
                tu20 += u.z*t0;
                tu11 += u.y*t1;
                tu02 += u.x*t2;
                tu30 += u.w*t0;
                tu21 += u.z*t1;
                tu12 += u.y*t2;
                tu03 += u.x*t3;
            }
            tuv000 += v.x*tu00;
            tuv100 += v.y*tu00;
            tuv010 += v.x*tu10;
            tuv001 += v.x*tu01;
            tuv200 += v.z*tu00;
            tuv020 += v.x*tu20;
            tuv002 += v.x*tu02;
            tuv110 += v.y*tu10;
            tuv101 += v.y*tu01;
            tuv011 += v.x*tu11;
            tuv300 += v.w*tu00;
            tuv030 += v.x*tu30;
            tuv003 += v.x*tu03;
            tuv210 += v.z*tu10;
            tuv201 += v.z*tu01;
            tuv120 += v.y*tu20;
            tuv021 += v.x*tu21;
            tuv102 += v.y*tu02;
            tuv012 += v.x*tu12;
            tuv111 += v.y*tu11;
        }
        phidp[m] = tuv000;
        phidp[m+NUM_ATOMS*1] = tuv100;
        phidp[m+NUM_ATOMS*2] = tuv010;
        phidp[m+NUM_ATOMS*3] = tuv001;
        phidp[m+NUM_ATOMS*4] = tuv200;
        phidp[m+NUM_ATOMS*5] = tuv020;
        phidp[m+NUM_ATOMS*6] = tuv002;
        phidp[m+NUM_ATOMS*7] = tuv110;
        phidp[m+NUM_ATOMS*8] = tuv101;
        phidp[m+NUM_ATOMS*9] = tuv011;
        phidp[m+NUM_ATOMS*10] = tuv300;
        phidp[m+NUM_ATOMS*11] = tuv030;
        phidp[m+NUM_ATOMS*12] = tuv003;
        phidp[m+NUM_ATOMS*13] = tuv210;
        phidp[m+NUM_ATOMS*14] = tuv201;
        phidp[m+NUM_ATOMS*15] = tuv120;
        phidp[m+NUM_ATOMS*16] = tuv021;
        phidp[m+NUM_ATOMS*17] = tuv102;
        phidp[m+NUM_ATOMS*18] = tuv012;
        phidp[m+NUM_ATOMS*19] = tuv111;
        extrapolatedPhi[10*NUM_ATOMS*order+m] = tuv000;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*1] = tuv100;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*2] = tuv010;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*3] = tuv001;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*4] = tuv200;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*5] = tuv020;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*6] = tuv002;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*7] = tuv110;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*8] = tuv101;
        extrapolatedPhi[10*NUM_ATOMS*order+m+NUM_ATOMS*9] = tuv011;
    }
}
#endif

KERNEL void computeFixedMultipoleForceAndEnergy(GLOBAL real4* RESTRICT posq, GLOBAL mm_ulong* RESTRICT forceBuffers,
        GLOBAL mm_long* RESTRICT torqueBuffers, GLOBAL mixed* RESTRICT energyBuffer, GLOBAL const real* RESTRICT labDipole,
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge, GLOBAL const real* RESTRICT labQXX,
        GLOBAL const real* RESTRICT labQXY, GLOBAL const real* RESTRICT labQXZ, GLOBAL const real* RESTRICT labQYY, GLOBAL const real* RESTRICT labQYZ,
        GLOBAL const real* RESTRICT fracDipole, GLOBAL const real* RESTRICT fracQuadrupole,
        GLOBAL const real* RESTRICT phi, GLOBAL const real* RESTRICT cphi_global,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#ifdef AMOEBA_DEBUG_PME_RECP_QQ_DECOMP
        , GLOBAL mixed* RESTRICT debugReciprocalQQEnergy
#endif
        ) {
    real multipole[10];
    const int deriv1[] = {1, 4, 7, 8, 10, 15, 17, 13, 14, 19};
    const int deriv2[] = {2, 7, 5, 9, 13, 11, 18, 15, 19, 16};
    const int deriv3[] = {3, 8, 9, 6, 14, 16, 12, 19, 17, 18};
    mixed energy = 0;
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;
    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
#ifdef AMOEBA_DEBUG_PME_RECP_QQ_DECOMP
        mixed debugLabQuadrupoleEnergy = 0;
        mixed debugFracQuadrupoleEnergy = 0;
#endif
        // Compute the torque.

        multipole[1] = labDipole[i*3];
        multipole[2] = labDipole[i*3+1];
        multipole[3] = labDipole[i*3+2];
#ifdef AMOEBA_ESP_NEGATE_ODD_RANK_CONTRACTION
        multipole[1] = -multipole[1];
        multipole[2] = -multipole[2];
        multipole[3] = -multipole[3];
#endif
        multipole[0] = coreCharge[i]+valenceCharge[i];
        multipole[4] = labQXX[i];
        multipole[5] = labQYY[i];
        multipole[7] = 2*labQXY[i];
        multipole[8] = 2*labQXZ[i];
        multipole[9] = 2*labQYZ[i];
        multipole[6] = -(multipole[4]+multipole[5]);

        GLOBAL const real* cphi = &cphi_global[10*i];

        torqueBuffers[i] = realToFixedPoint(EPSILON_FACTOR*(multipole[3]*cphi[2] - multipole[2]*cphi[3]
                      + 2*(multipole[6]-multipole[5])*cphi[9]
                      + multipole[8]*cphi[7] + multipole[9]*cphi[5]
                      - multipole[7]*cphi[8] - multipole[9]*cphi[6]));

        torqueBuffers[i+PADDED_NUM_ATOMS] = realToFixedPoint(EPSILON_FACTOR*(multipole[1]*cphi[3] - multipole[3]*cphi[1]
                      + 2*(multipole[4]-multipole[6])*cphi[8]
                      + multipole[7]*cphi[9] + multipole[8]*cphi[6]
                      - multipole[8]*cphi[4] - multipole[9]*cphi[7]));

        torqueBuffers[i+PADDED_NUM_ATOMS*2] = realToFixedPoint(EPSILON_FACTOR*(multipole[2]*cphi[1] - multipole[1]*cphi[2]
                      + 2*(multipole[5]-multipole[4])*cphi[7]
                      + multipole[7]*cphi[4] + multipole[9]*cphi[8]
                      - multipole[7]*cphi[5] - multipole[8]*cphi[9]));

        // Compute the force and energy.

        multipole[1] = fracDipole[i*3];
        multipole[2] = fracDipole[i*3+1];
        multipole[3] = fracDipole[i*3+2];
#ifdef AMOEBA_ESP_NEGATE_ODD_RANK_CONTRACTION
        multipole[1] = -multipole[1];
        multipole[2] = -multipole[2];
        multipole[3] = -multipole[3];
#endif
        multipole[4] = fracQuadrupole[i*6];
        multipole[5] = fracQuadrupole[i*6+3];
        multipole[6] = fracQuadrupole[i*6+5];
        multipole[7] = fracQuadrupole[i*6+1];
        multipole[8] = fracQuadrupole[i*6+2];
        multipole[9] = fracQuadrupole[i*6+4];
#ifdef AMOEBA_ESP_GRID_FORCE_MULTIPOLES
        multipole[1] *= GRID_SIZE_X;
        multipole[2] *= GRID_SIZE_Y;
        multipole[3] *= GRID_SIZE_Z;
        multipole[4] *= GRID_SIZE_X*GRID_SIZE_X;
        multipole[5] *= GRID_SIZE_Y*GRID_SIZE_Y;
        multipole[6] *= GRID_SIZE_Z*GRID_SIZE_Z;
        multipole[7] *= GRID_SIZE_X*GRID_SIZE_Y;
        multipole[8] *= GRID_SIZE_X*GRID_SIZE_Z;
        multipole[9] *= GRID_SIZE_Y*GRID_SIZE_Z;
#endif

        real3 f = make_real3(0);
#ifdef AMOEBA_ESP_QUAD_FORCE_DERIV_ALT
        const real quadForceDerivScale = (real) -1;
#else
        const real quadForceDerivScale = (real) 1;
#endif
#if defined(AMOEBA_ESP_DIPOLE_CART_CONTRACTION) || defined(AMOEBA_ESP_QUAD_CART_CONTRACTION)
        real3 ffrac = make_real3(0);
        real3 fcart = make_real3(0);
        energy += multipole[0]*phi[i];
        ffrac.x += multipole[0]*phi[i+NUM_ATOMS*1];
        ffrac.y += multipole[0]*phi[i+NUM_ATOMS*2];
        ffrac.z += multipole[0]*phi[i+NUM_ATOMS*3];
#ifdef AMOEBA_ESP_DIPOLE_CART_CONTRACTION
        real dipoleCphiX = cphi[1];
        real dipoleCphiY = cphi[2];
        real dipoleCphiZ = cphi[3];
        energy += labDipole[i*3]*dipoleCphiX + labDipole[i*3+1]*dipoleCphiY + labDipole[i*3+2]*dipoleCphiZ;
        fcart.x += labDipole[i*3]*cphi[4] + labDipole[i*3+1]*cphi[7] + labDipole[i*3+2]*cphi[8];
        fcart.y += labDipole[i*3]*cphi[7] + labDipole[i*3+1]*cphi[5] + labDipole[i*3+2]*cphi[9];
        fcart.z += labDipole[i*3]*cphi[8] + labDipole[i*3+1]*cphi[9] + labDipole[i*3+2]*cphi[6];
#else
        energy += multipole[1]*phi[i+NUM_ATOMS*1];
        energy += multipole[2]*phi[i+NUM_ATOMS*2];
        energy += multipole[3]*phi[i+NUM_ATOMS*3];
        ffrac.x += multipole[1]*phi[i+NUM_ATOMS*deriv1[1]] + multipole[2]*phi[i+NUM_ATOMS*deriv1[2]] + multipole[3]*phi[i+NUM_ATOMS*deriv1[3]];
        ffrac.y += multipole[1]*phi[i+NUM_ATOMS*deriv2[1]] + multipole[2]*phi[i+NUM_ATOMS*deriv2[2]] + multipole[3]*phi[i+NUM_ATOMS*deriv2[3]];
        ffrac.z += multipole[1]*phi[i+NUM_ATOMS*deriv3[1]] + multipole[2]*phi[i+NUM_ATOMS*deriv3[2]] + multipole[3]*phi[i+NUM_ATOMS*deriv3[3]];
#endif
#ifdef AMOEBA_ESP_QUAD_CART_CONTRACTION
        {
            const real labQxx = labQXX[i];
            const real labQyy = labQYY[i];
            const real labQxy2 = 2*labQXY[i];
            const real labQxz2 = 2*labQXZ[i];
            const real labQyz2 = 2*labQYZ[i];
            const real labQzz = -(labQxx+labQyy);
            const real qxy = (real) 0.5*labQxy2;
            const real qxz = (real) 0.5*labQxz2;
            const real qyz = (real) 0.5*labQyz2;
            const real qii = labQxx*labQxx + labQyy*labQyy + labQzz*labQzz + labQxy2*qxy + labQxz2*qxz + labQyz2*qyz;
            real quadCphiXX = cphi[4];
            real quadCphiYY = cphi[5];
            real quadCphiZZ = cphi[6];
            real quadCphiXY = cphi[7];
            real quadCphiXZ = cphi[8];
            real quadCphiYZ = cphi[9];
            energy += labQxx*quadCphiXX + labQyy*quadCphiYY + labQzz*quadCphiZZ
                    + labQxy2*quadCphiXY + labQxz2*quadCphiXZ + labQyz2*quadCphiYZ;
#ifdef AMOEBA_DEBUG_PME_RECP_QQ_DECOMP
            debugLabQuadrupoleEnergy = (mixed) (0.5f*EPSILON_FACTOR*(labQxx*quadCphiXX + labQyy*quadCphiYY + labQzz*quadCphiZZ
                    + labQxy2*quadCphiXY + labQxz2*quadCphiXZ + labQyz2*quadCphiYZ));
            debugFracQuadrupoleEnergy = (mixed) (0.5f*EPSILON_FACTOR*(multipole[4]*phi[i+NUM_ATOMS*4]
                    + multipole[5]*phi[i+NUM_ATOMS*5] + multipole[6]*phi[i+NUM_ATOMS*6]
                    + multipole[7]*phi[i+NUM_ATOMS*7] + multipole[8]*phi[i+NUM_ATOMS*8]
                    + multipole[9]*phi[i+NUM_ATOMS*9]));
#endif
            // Force: use the standard fractional quadrupole path (same as non-ESP PME).
            // phi[10..19] here are UNtransformed fractional 3rd derivatives (the
            // transformPotentialThirdDerivativesToCartesian kernel is skipped for this path).
            // multipole[4..9] are fractional quadrupoles (include A² from coordinate transform).
            // Accumulate into ffrac, which gets the fracToCart (A) transform at the end,
            // giving the correct total scaling of A³.
            for (int k = 4; k < 10; k++) {
                ffrac.x += quadForceDerivScale*multipole[k]*phi[i+NUM_ATOMS*deriv1[k]];
                ffrac.y += quadForceDerivScale*multipole[k]*phi[i+NUM_ATOMS*deriv2[k]];
                ffrac.z += quadForceDerivScale*multipole[k]*phi[i+NUM_ATOMS*deriv3[k]];
            }
        }
#else
        energy += multipole[4]*phi[i+NUM_ATOMS*4];
        energy += multipole[5]*phi[i+NUM_ATOMS*5];
        energy += multipole[6]*phi[i+NUM_ATOMS*6];
        energy += multipole[7]*phi[i+NUM_ATOMS*7];
        energy += multipole[8]*phi[i+NUM_ATOMS*8];
        energy += multipole[9]*phi[i+NUM_ATOMS*9];
#ifdef AMOEBA_DEBUG_PME_RECP_QQ_DECOMP
        debugFracQuadrupoleEnergy = (mixed) (0.5f*EPSILON_FACTOR*(multipole[4]*phi[i+NUM_ATOMS*4]
                + multipole[5]*phi[i+NUM_ATOMS*5] + multipole[6]*phi[i+NUM_ATOMS*6]
                + multipole[7]*phi[i+NUM_ATOMS*7] + multipole[8]*phi[i+NUM_ATOMS*8]
                + multipole[9]*phi[i+NUM_ATOMS*9]));
#endif
        for (int k = 4; k < 10; k++) {
            ffrac.x += quadForceDerivScale*multipole[k]*phi[i+NUM_ATOMS*deriv1[k]];
            ffrac.y += quadForceDerivScale*multipole[k]*phi[i+NUM_ATOMS*deriv2[k]];
            ffrac.z += quadForceDerivScale*multipole[k]*phi[i+NUM_ATOMS*deriv3[k]];
        }
#endif
        f = make_real3(EPSILON_FACTOR*(ffrac.x*fracToCart[0][0] + ffrac.y*fracToCart[0][1] + ffrac.z*fracToCart[0][2] + fcart.x),
                       EPSILON_FACTOR*(ffrac.x*fracToCart[1][0] + ffrac.y*fracToCart[1][1] + ffrac.z*fracToCart[1][2] + fcart.y),
                       EPSILON_FACTOR*(ffrac.x*fracToCart[2][0] + ffrac.y*fracToCart[2][1] + ffrac.z*fracToCart[2][2] + fcart.z));
#else
        for (int k = 0; k < 10; k++) {
            energy += multipole[k]*phi[i+NUM_ATOMS*k];
            f.x += ((k >= 4) ? quadForceDerivScale : (real) 1)*multipole[k]*phi[i+NUM_ATOMS*deriv1[k]];
            f.y += ((k >= 4) ? quadForceDerivScale : (real) 1)*multipole[k]*phi[i+NUM_ATOMS*deriv2[k]];
            f.z += ((k >= 4) ? quadForceDerivScale : (real) 1)*multipole[k]*phi[i+NUM_ATOMS*deriv3[k]];
        }
        f = make_real3(EPSILON_FACTOR*(f.x*fracToCart[0][0] + f.y*fracToCart[0][1] + f.z*fracToCart[0][2]),
                       EPSILON_FACTOR*(f.x*fracToCart[1][0] + f.y*fracToCart[1][1] + f.z*fracToCart[1][2]),
                       EPSILON_FACTOR*(f.x*fracToCart[2][0] + f.y*fracToCart[2][1] + f.z*fracToCart[2][2]));
#endif
        forceBuffers[i] -= (mm_ulong) realToFixedPoint(f.x);
        forceBuffers[i+PADDED_NUM_ATOMS] -= (mm_ulong) realToFixedPoint(f.y);
        forceBuffers[i+PADDED_NUM_ATOMS*2] -= (mm_ulong) realToFixedPoint(f.z);
#ifdef AMOEBA_DEBUG_PME_RECP_QQ_DECOMP
        debugReciprocalQQEnergy[2*i] = debugLabQuadrupoleEnergy;
        debugReciprocalQQEnergy[2*i+1] = debugFracQuadrupoleEnergy;
#endif
    }
    energyBuffer[GLOBAL_ID] += 0.5f*EPSILON_FACTOR*energy;
}

KERNEL void computeInducedDipoleForceAndEnergy(GLOBAL real4* RESTRICT posq, GLOBAL mm_ulong* RESTRICT forceBuffers,
        GLOBAL mm_long* RESTRICT torqueBuffers, GLOBAL mixed* RESTRICT energyBuffer, GLOBAL const real* RESTRICT labDipole,
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge, GLOBAL const real* RESTRICT extrapolatedDipole,
        GLOBAL const real* RESTRICT extrapolatedPhi, GLOBAL const real* RESTRICT labQXX, GLOBAL const real* RESTRICT labQXY,
        GLOBAL const real* RESTRICT labQXZ, GLOBAL const real* RESTRICT labQYY, GLOBAL const real* RESTRICT labQYZ,
        GLOBAL const real* RESTRICT fracDipole, GLOBAL const real* RESTRICT fracQuadrupole, GLOBAL const real* RESTRICT inducedDipole_global,
        GLOBAL const real* RESTRICT phi,
        GLOBAL const real* RESTRICT phidp, GLOBAL const real* RESTRICT cphi_global, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    real multipole[10];
    real cinducedDipole[3], inducedDipole[3];
    real cinducedDipolePolar[3], inducedDipolePolar[3];
    const int deriv1[] = {1, 4, 7, 8, 10, 15, 17, 13, 14, 19};
    const int deriv2[] = {2, 7, 5, 9, 13, 11, 18, 15, 19, 16};
    const int deriv3[] = {3, 8, 9, 6, 14, 16, 12, 19, 17, 18};
    const real coeff[] = {EXTRAPOLATION_COEFFICIENTS_SUM};
    mixed energy = 0;
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;
    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
        // Compute the torque.

        multipole[1] = labDipole[i*3];
        multipole[2] = labDipole[i*3+1];
        multipole[3] = labDipole[i*3+2];
        multipole[0] = coreCharge[i]+valenceCharge[i];
        multipole[4] = labQXX[i];
        multipole[5] = labQYY[i];
        multipole[7] = 2*labQXY[i];
        multipole[8] = 2*labQXZ[i];
        multipole[9] = 2*labQYZ[i];
        const real scale = EPSILON_FACTOR;
        multipole[6] = -(multipole[4]+multipole[5]);
        GLOBAL const real* cphi = &cphi_global[10*i];

#ifndef HIPPO_DEBUG_ZERO_INDUCED_TORQUE
        torqueBuffers[i] += realToFixedPoint(scale*(multipole[3]*cphi[2] - multipole[2]*cphi[3]
                      + 2*(multipole[6]-multipole[5])*cphi[9]
                      + multipole[8]*cphi[7] + multipole[9]*cphi[5]
                      - multipole[7]*cphi[8] - multipole[9]*cphi[6]));

        torqueBuffers[i+PADDED_NUM_ATOMS] += realToFixedPoint(scale*(multipole[1]*cphi[3] - multipole[3]*cphi[1]
                      + 2*(multipole[4]-multipole[6])*cphi[8]
                      + multipole[7]*cphi[9] + multipole[8]*cphi[6]
                      - multipole[8]*cphi[4] - multipole[9]*cphi[7]));

        torqueBuffers[i+PADDED_NUM_ATOMS*2] += realToFixedPoint(scale*(multipole[2]*cphi[1] - multipole[1]*cphi[2]
                      + 2*(multipole[5]-multipole[4])*cphi[7]
                      + multipole[7]*cphi[4] + multipole[9]*cphi[8]
                      - multipole[7]*cphi[5] - multipole[8]*cphi[9]));
#endif

        // Compute the force and energy.

        multipole[1] = fracDipole[i*3];
        multipole[2] = fracDipole[i*3+1];
        multipole[3] = fracDipole[i*3+2];
        multipole[4] = fracQuadrupole[i*6];
        multipole[5] = fracQuadrupole[i*6+3];
        multipole[6] = fracQuadrupole[i*6+5];
        multipole[7] = fracQuadrupole[i*6+1];
        multipole[8] = fracQuadrupole[i*6+2];
        multipole[9] = fracQuadrupole[i*6+4];

        cinducedDipole[0] = inducedDipole_global[3*i];
        cinducedDipole[1] = inducedDipole_global[3*i+1];
        cinducedDipole[2] = inducedDipole_global[3*i+2];

        // Multiply the dipoles by cartToFrac, which is just the transpose of fracToCart.

        inducedDipole[0] = cinducedDipole[0]*fracToCart[0][0] + cinducedDipole[1]*fracToCart[1][0] + cinducedDipole[2]*fracToCart[2][0];
        inducedDipole[1] = cinducedDipole[0]*fracToCart[0][1] + cinducedDipole[1]*fracToCart[1][1] + cinducedDipole[2]*fracToCart[2][1];
        inducedDipole[2] = cinducedDipole[0]*fracToCart[0][2] + cinducedDipole[1]*fracToCart[1][2] + cinducedDipole[2]*fracToCart[2][2];
        real3 f = make_real3(0, 0, 0);
        for (int k = 0; k < 3; k++) {
            int j1 = deriv1[k+1];
            int j2 = deriv2[k+1];
            int j3 = deriv3[k+1];
#ifndef HIPPO_DEBUG_ZERO_INDUCED_PHI_FORCE
            f.x += inducedDipole[k]*phi[i+NUM_ATOMS*j1];
            f.y += inducedDipole[k]*phi[i+NUM_ATOMS*j2];
            f.z += inducedDipole[k]*phi[i+NUM_ATOMS*j3];
#endif
#ifdef MUTUAL_POLARIZATION
            f.x += (inducedDipole[k]*phip[i+NUM_ATOMS*j1] + inducedDipolePolar[k]*phid[i+NUM_ATOMS*j1]);
            f.y += (inducedDipole[k]*phip[i+NUM_ATOMS*j2] + inducedDipolePolar[k]*phid[i+NUM_ATOMS*j2]);
            f.z += (inducedDipole[k]*phip[i+NUM_ATOMS*j3] + inducedDipolePolar[k]*phid[i+NUM_ATOMS*j3]);
#endif
        }

#ifndef HIPPO_DEBUG_ZERO_INDUCED_PHIDP_FORCE
        for (int k = 0; k < 10; k++) {
            f.x += multipole[k]*phidp[i+NUM_ATOMS*deriv1[k]];
            f.y += multipole[k]*phidp[i+NUM_ATOMS*deriv2[k]];
            f.z += multipole[k]*phidp[i+NUM_ATOMS*deriv3[k]];
        }
#endif

        // Account for dipole response terms in the OPT method
#ifndef HIPPO_DEBUG_ZERO_INDUCED_OPT_FORCE
        for (int j = 0; j < MAX_EXTRAPOLATION_ORDER-1; j++) {
            for (int m = 0; m < MAX_EXTRAPOLATION_ORDER-1-j; m++) {
                real3 optDipole = make_real3(
                        extrapolatedDipole[3*NUM_ATOMS*m+3*i]*fracToCart[0][0] + extrapolatedDipole[3*NUM_ATOMS*m+3*i+1]*fracToCart[1][0] + extrapolatedDipole[3*NUM_ATOMS*m+3*i+2]*fracToCart[2][0],
                        extrapolatedDipole[3*NUM_ATOMS*m+3*i]*fracToCart[0][1] + extrapolatedDipole[3*NUM_ATOMS*m+3*i+1]*fracToCart[1][1] + extrapolatedDipole[3*NUM_ATOMS*m+3*i+2]*fracToCart[2][1],
                        extrapolatedDipole[3*NUM_ATOMS*m+3*i]*fracToCart[0][2] + extrapolatedDipole[3*NUM_ATOMS*m+3*i+1]*fracToCart[1][2] + extrapolatedDipole[3*NUM_ATOMS*m+3*i+2]*fracToCart[2][2]);
                real3 h = make_real3(
                        optDipole.x*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv1[1]] + optDipole.y*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv1[2]] + optDipole.z*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv1[3]],
                        optDipole.x*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv2[1]] + optDipole.y*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv2[2]] + optDipole.z*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv2[3]],
                        optDipole.x*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv3[1]] + optDipole.y*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv3[2]] + optDipole.z*extrapolatedPhi[10*NUM_ATOMS*j+i+NUM_ATOMS*deriv3[3]]);
                f += coeff[j+m+1]*h;
            }
        }
#endif
        f = make_real3(scale*(f.x*fracToCart[0][0] + f.y*fracToCart[0][1] + f.z*fracToCart[0][2]),
                       scale*(f.x*fracToCart[1][0] + f.y*fracToCart[1][1] + f.z*fracToCart[1][2]),
                       scale*(f.x*fracToCart[2][0] + f.y*fracToCart[2][1] + f.z*fracToCart[2][2]));
        forceBuffers[i] -= (mm_ulong) realToFixedPoint(f.x);
        forceBuffers[i+PADDED_NUM_ATOMS] -= (mm_ulong) realToFixedPoint(f.y);
        forceBuffers[i+PADDED_NUM_ATOMS*2] -= (mm_ulong) realToFixedPoint(f.z);
    }
}

KERNEL void recordInducedFieldDipoles(GLOBAL const real* RESTRICT phidp, GLOBAL mm_long* RESTRICT inducedField,
        GLOBAL const real* RESTRICT inducedDipole, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        int atomStart, int atomCount) {
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;
    real selfDipoleScale =
#if   defined(USE_HIPPO_ESP)
            (real) ESP_SELF_DIPOLE_FIELD_SCALE;
#else
            (4/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI;
#endif
    const int atomEnd = atomStart+atomCount;
    for (int i = atomStart+GLOBAL_ID; i < atomEnd; i += GLOBAL_SIZE) {
        inducedField[i] -= realToFixedPoint(phidp[i+NUM_ATOMS]*fracToCart[0][0] + phidp[i+NUM_ATOMS*2]*fracToCart[0][1] + phidp[i+NUM_ATOMS*3]*fracToCart[0][2] - selfDipoleScale*inducedDipole[3*i]);
        inducedField[i+PADDED_NUM_ATOMS] -= realToFixedPoint(phidp[i+NUM_ATOMS]*fracToCart[1][0] + phidp[i+NUM_ATOMS*2]*fracToCart[1][1] + phidp[i+NUM_ATOMS*3]*fracToCart[1][2] - selfDipoleScale*inducedDipole[3*i+1]);
        inducedField[i+PADDED_NUM_ATOMS*2] -= realToFixedPoint(phidp[i+NUM_ATOMS]*fracToCart[2][0] + phidp[i+NUM_ATOMS*2]*fracToCart[2][1] + phidp[i+NUM_ATOMS*3]*fracToCart[2][2] - selfDipoleScale*inducedDipole[3*i+2]);
    }
}

KERNEL void calculateSelfEnergyAndTorque(GLOBAL mm_long* RESTRICT torqueBuffers, GLOBAL mixed* RESTRICT energyBuffer,
        GLOBAL const real* RESTRICT labDipole, GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge,
        GLOBAL const real* RESTRICT c6, GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT labQXX, GLOBAL const real* RESTRICT labQXY,
        GLOBAL const real* RESTRICT labQXZ, GLOBAL const real* RESTRICT labQYY, GLOBAL const real* RESTRICT labQYZ) {
#if   defined(USE_HIPPO_ESP)
    const real torqueScale = (real) EPSILON_FACTOR*(real) ESP_SELF_DIPOLE_FIELD_SCALE;
#else
    const real torqueScale = 4*EPSILON_FACTOR*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/(3*SQRT_PI);
#endif
    real cii = 0;
    real dii = 0;
    real qii = 0;
    real qiiDiag = 0;
    real qiiMixed = 0;
    real c6ii = 0;
    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
        real charge = coreCharge[i]+valenceCharge[i];
        real3 dipole = make_real3(labDipole[3*i], labDipole[3*i+1], labDipole[3*i+2]);
        real3 induced = make_real3(inducedDipole[3*i], inducedDipole[3*i+1], inducedDipole[3*i+2]);
        real qXX = labQXX[i];
        real qXY = labQXY[i];
        real qXZ = labQXZ[i];
        real qYY = labQYY[i];
        real qYZ = labQYZ[i];
        real qZZ = -qXX-qYY;
        real c6i = c6[i];
        cii += charge*charge;
        dii += dot(dipole, dipole);
        qii += qXX*qXX + qYY*qYY + qZZ*qZZ + 2*(qXY*qXY + qXZ*qXZ + qYZ*qYZ);
        qiiDiag += qXX*qXX + qYY*qYY + qZZ*qZZ;
        qiiMixed += 2*(qXY*qXY + qXZ*qXZ + qYZ*qYZ);
        c6ii += c6i*c6i;
        real3 torque = torqueScale*cross(dipole, induced);
        torqueBuffers[i] += realToFixedPoint(torque.x);
        torqueBuffers[i+PADDED_NUM_ATOMS] += realToFixedPoint(torque.y);
        torqueBuffers[i+PADDED_NUM_ATOMS*2] += realToFixedPoint(torque.z);
    }
    real alpha3 = DISPERSION_EWALD_ALPHA*DISPERSION_EWALD_ALPHA*DISPERSION_EWALD_ALPHA;
#if   defined(USE_HIPPO_ESP)
    energyBuffer[GLOBAL_ID] += (mixed) EPSILON_FACTOR*((real) (-ESP_SELF_CHARGE_SCALE)*cii +
                                                       (real) ESP_SELF_DIPOLE_ENERGY_SCALE*dii +
                                                       (real) ESP_SELF_QUAD_DIAG_ENERGY_SCALE*qiiDiag +
                                                       (real) ESP_SELF_QUAD_MIXED_ENERGY_SCALE*qiiMixed);
    energyBuffer[GLOBAL_ID] += alpha3*alpha3*c6ii/12;
#else
    // One statement, as upstream and the HIPPO branch: splitting it changes the single-precision rounding.
    real term = 2*EWALD_ALPHA*EWALD_ALPHA;
    real fterm = -EPSILON_FACTOR*EWALD_ALPHA/SQRT_PI;
    energyBuffer[GLOBAL_ID] += fterm*(cii + term*(dii/3+2*term*qii/5)) + alpha3*alpha3*c6ii/12;
#endif
}

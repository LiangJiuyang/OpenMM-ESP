#define ARRAY(x,y) array[(x)-1+((y)-1)*PME_ORDER]

/**
 * Calculate the spline coefficients for a single atom along a single axis.
 */
#ifdef USE_ESP
#ifdef AMOEBA_ESP_STENCIL_SHIFT
#define ESP_STENCIL_SHIFT (PME_ORDER-1)
#else
#define ESP_STENCIL_SHIFT 0
#endif
#define ESP_ITER_SPREAD_NUM_BINS ((((GRID_SIZE_X)+1)/2)*(((GRID_SIZE_Y)+1)/2)*(((GRID_SIZE_Z)+1)/2))
#define ESP_ITER_SPREAD_BIN_EDGE (PME_ORDER+1)
#define ESP_ITER_SPREAD_BIN_VOLUME (ESP_ITER_SPREAD_BIN_EDGE*ESP_ITER_SPREAD_BIN_EDGE*ESP_ITER_SPREAD_BIN_EDGE)
#ifndef ESP_ITER_SPREAD_BIN_BLOCK_SIZE
#define ESP_ITER_SPREAD_BIN_BLOCK_SIZE 256
#endif
#define ESP_ITER_SPREAD_SCAN_BLOCK_SIZE 256
#define ESP_ITER_SPREAD_BLOCK_SCAN_SIZE 1024
#define ESP_ITER_SPREAD_NUM_SCAN_BLOCKS ((ESP_ITER_SPREAD_NUM_BINS+ESP_ITER_SPREAD_SCAN_BLOCK_SIZE-1)/ESP_ITER_SPREAD_SCAN_BLOCK_SIZE)
DEVICE inline real espHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {
#ifdef AMOEBA_ESP_C3_SUBCELLS
    const real scaled = x*(real) AMOEBA_ESP_C3_SUBCELLS;
    const int subcell = min(AMOEBA_ESP_C3_SUBCELLS-1, (int) scaled);
    // The tables store each lane's subcells consecutively, with derivatives already scaled to the fractional grid coordinate.
    offset = offset*AMOEBA_ESP_C3_SUBCELLS + subcell*order;
    x = scaled-subcell-(real) 0.5;
#endif
    real value = (real) coeffs[offset];
    for (int i = 1; i < order; i++)
        value = value*x + (real) coeffs[offset+i];
    return value;
}

DEVICE inline int computeEspGridIndex(real& w, int gridSize) {
    real fr = (w-floor(w))*(real) gridSize;
    int ifrBase = (int) floor(fr);
    w = fr - ifrBase;
    if (w >= (real) 1) {
        w -= (real) 1;
        ifrBase++;
    }
    else if (w < (real) 0) {
        w += (real) 1;
        ifrBase--;
    }
    int ifr = ifrBase % gridSize;
    return (ifr < 0 ? ifr + gridSize : ifr);
}

DEVICE inline real espEvaluateChebyshev(GLOBAL const real* RESTRICT coeffs, real x) {
#ifdef AMOEBA_ESP_C3_SUBCELLS
    const real t = (real) 2*x*x - (real) 1;
#else
    const real t = (real) 2*x - (real) 1;
#endif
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

DEVICE inline real2 complexIkmPowerSigned(real scale, int order, real oddSign) {
    if (order == 0)
        return make_real2(1, 0);
    if (order == 1)
        return make_real2(0, oddSign*scale);
    if (order == 2)
        return make_real2(-scale*scale, 0);
    return make_real2(0, -oddSign*scale*scale*scale);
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

DEVICE inline void scaleEspDerivatives(real4* thetai, real scale) {
    const real scale2 = scale*scale;
    const real scale3 = scale2*scale;
    for (int i = 0; i < PME_ORDER; i++) {
        thetai[i].y *= scale;
        thetai[i].z *= scale2;
        thetai[i].w *= scale3;
    }
}

DEVICE inline void scaleEspFirstDerivatives(real2* thetai, real scale) {
    for (int i = 0; i < PME_ORDER; i++)
        thetai[i].y *= scale;
}

DEVICE inline void scaleEspHigherDerivatives(real4* thetai, real scale) {
    const real scale2 = scale*scale;
    for (int i = 0; i < PME_ORDER; i++) {
        thetai[i].z *= scale;
        thetai[i].w *= scale2;
    }
}

DEVICE inline void scaleEspSecondDerivatives(real4* thetai, real scale) {
    const real scale2 = scale*scale;
    for (int i = 0; i < PME_ORDER; i++)
        thetai[i].z *= scale2;
}

DEVICE inline void scaleEspThirdDerivatives(real4* thetai, real scale) {
    const real scale3 = scale*scale*scale;
    for (int i = 0; i < PME_ORDER; i++)
        thetai[i].w *= scale3;
}

DEVICE inline void scaleEspPhiSecondDerivatives(real& tuv200, real& tuv020, real& tuv002,
        real& tuv110, real& tuv101, real& tuv011) {
    const real sx = (real) (2*M_PI*GRID_SIZE_X);
    const real sy = (real) (2*M_PI*GRID_SIZE_Y);
    const real sz = (real) (2*M_PI*GRID_SIZE_Z);
    tuv200 *= sx;
    tuv020 *= sy;
    tuv002 *= sz;
    tuv110 *= SQRT(sx*sy);
    tuv101 *= SQRT(sx*sz);
    tuv011 *= SQRT(sy*sz);
}

DEVICE void computeEspValues(real* thetai, real w, GLOBAL const real* RESTRICT coeffs) {
    for (int i = 0; i < PME_ORDER; i++) {
        const int offset = i*ESP_POLY_ORDER;
        thetai[i] = espHorner(coeffs, offset, ESP_POLY_ORDER, w);
    }
}

DEVICE inline int wrapEspGridIndex(int index, int gridSize) {
    index %= gridSize;
    return (index < 0 ? index + gridSize : index);
}

DEVICE inline int computeEspIterSpreadBinId(real4 pos, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int& gridAnchorX, int& gridAnchorY, int& gridAnchorZ) {
    pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
    pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
    pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

    real fracX = pos.x*recipBoxVecX.x + pos.y*recipBoxVecY.x + pos.z*recipBoxVecZ.x;
    real fracY = pos.y*recipBoxVecY.y + pos.z*recipBoxVecZ.y;
    real fracZ = pos.z*recipBoxVecZ.z;

    real wX = fracX;
    real wY = fracY;
    real wZ = fracZ;
    const int gridX = computeEspGridIndex(wX, GRID_SIZE_X);
    const int gridY = computeEspGridIndex(wY, GRID_SIZE_Y);
    const int gridZ = computeEspGridIndex(wZ, GRID_SIZE_Z);
    gridAnchorX = wrapEspGridIndex(gridX-ESP_STENCIL_SHIFT, GRID_SIZE_X);
    gridAnchorY = wrapEspGridIndex(gridY-ESP_STENCIL_SHIFT, GRID_SIZE_Y);
    gridAnchorZ = wrapEspGridIndex(gridZ-ESP_STENCIL_SHIFT, GRID_SIZE_Z);
    const int sx = gridAnchorX >> 1;
    const int sy = gridAnchorY >> 1;
    const int sz = gridAnchorZ >> 1;
    const int numSuperX = (GRID_SIZE_X+1)/2;
    const int numSuperY = (GRID_SIZE_Y+1)/2;
    return sx + numSuperX*(sy + numSuperY*sz);
}

DEVICE inline int computeEspIterSpreadBinIdFromCachedGrid(int4 grid) {
    const int sx = grid.x >> 1;
    const int sy = grid.y >> 1;
    const int sz = grid.z >> 1;
    const int numSuperX = (GRID_SIZE_X+1)/2;
    const int numSuperY = (GRID_SIZE_Y+1)/2;
    return sx + numSuperX*(sy + numSuperY*sz);
}

KERNEL void clearEspIterSpreadBins(GLOBAL int* RESTRICT binCounts) {
    for (int bin = GLOBAL_ID; bin < ESP_ITER_SPREAD_NUM_BINS; bin += GLOBAL_SIZE)
        binCounts[bin] = 0;
}

KERNEL void countEspIterSpreadBins(GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL int* RESTRICT binCounts) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const int bin = computeEspIterSpreadBinIdFromCachedGrid(gridIndexCache[atom]);
        ATOMIC_ADD(&binCounts[bin], 1);
    }
}

KERNEL void countEspIterSpreadBinsFromPositions(GLOBAL const real4* RESTRICT posq, GLOBAL int* RESTRICT binCounts,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        int gridAnchorX, gridAnchorY, gridAnchorZ;
        const int bin = computeEspIterSpreadBinId(posq[atom], periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ,
                recipBoxVecX, recipBoxVecY, recipBoxVecZ, gridAnchorX, gridAnchorY, gridAnchorZ);
        ATOMIC_ADD(&binCounts[bin], 1);
    }
}

KERNEL void scatterEspIterSpreadBinsFromPositions(GLOBAL const real4* RESTRICT posq, GLOBAL const int* RESTRICT binOffsets,
        GLOBAL int* RESTRICT binFill, GLOBAL int* RESTRICT binAtoms,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        int gridAnchorX, gridAnchorY, gridAnchorZ;
        const int bin = computeEspIterSpreadBinId(posq[atom], periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ,
                recipBoxVecX, recipBoxVecY, recipBoxVecZ, gridAnchorX, gridAnchorY, gridAnchorZ);
        const int slot = ATOMIC_ADD(&binFill[bin], 1);
        binAtoms[binOffsets[bin]+slot] = atom;
    }
}

KERNEL void prefixEspIterSpreadBins(GLOBAL int* RESTRICT binCounts, GLOBAL int* RESTRICT binOffsets) {
    LOCAL int prefixBuffer[256];
    int globalOffset = 0;
    if (LOCAL_ID == 0)
        binOffsets[0] = 0;
    SYNC_THREADS;
    for (int startBin = 0; startBin < ESP_ITER_SPREAD_NUM_BINS; startBin += 256) {
        const int bin = startBin+LOCAL_ID;
        prefixBuffer[LOCAL_ID] = (bin < ESP_ITER_SPREAD_NUM_BINS ? binCounts[bin] : 0);
        SYNC_THREADS;

        for (int step = 1; step < 256; step *= 2) {
            const int add = (LOCAL_ID >= step ? prefixBuffer[LOCAL_ID-step] : 0);
            SYNC_THREADS;
            prefixBuffer[LOCAL_ID] += add;
            SYNC_THREADS;
        }

        if (bin < ESP_ITER_SPREAD_NUM_BINS) {
            binOffsets[bin+1] = globalOffset+prefixBuffer[LOCAL_ID];
            binCounts[bin] = 0;
        }
        globalOffset += prefixBuffer[255];
        SYNC_THREADS;
    }
}

KERNEL void scanEspIterSpreadBins(GLOBAL int* RESTRICT binCounts, GLOBAL int* RESTRICT binOffsets,
        GLOBAL int* RESTRICT blockOffsets) {
    LOCAL int prefixBuffer[ESP_ITER_SPREAD_SCAN_BLOCK_SIZE];
    const int bin = GROUP_ID*ESP_ITER_SPREAD_SCAN_BLOCK_SIZE + LOCAL_ID;
    prefixBuffer[LOCAL_ID] = (bin < ESP_ITER_SPREAD_NUM_BINS ? binCounts[bin] : 0);
    if (GROUP_ID == 0 && LOCAL_ID == 0)
        binOffsets[0] = 0;
    SYNC_THREADS;

    for (int step = 1; step < ESP_ITER_SPREAD_SCAN_BLOCK_SIZE; step *= 2) {
        const int add = (LOCAL_ID >= step ? prefixBuffer[LOCAL_ID-step] : 0);
        SYNC_THREADS;
        prefixBuffer[LOCAL_ID] += add;
        SYNC_THREADS;
    }

    if (bin < ESP_ITER_SPREAD_NUM_BINS) {
        binOffsets[bin+1] = prefixBuffer[LOCAL_ID];
        binCounts[bin] = 0;
    }
    if (LOCAL_ID == ESP_ITER_SPREAD_SCAN_BLOCK_SIZE-1)
        blockOffsets[GROUP_ID] = prefixBuffer[LOCAL_ID];
}

KERNEL void prefixEspIterSpreadBinBlocks(GLOBAL int* RESTRICT blockOffsets) {
    LOCAL int prefixBuffer[ESP_ITER_SPREAD_BLOCK_SCAN_SIZE];
    const int block = LOCAL_ID;
    prefixBuffer[LOCAL_ID] = (block < ESP_ITER_SPREAD_NUM_SCAN_BLOCKS ? blockOffsets[block] : 0);
    SYNC_THREADS;

    for (int step = 1; step < ESP_ITER_SPREAD_BLOCK_SCAN_SIZE; step *= 2) {
        const int add = (LOCAL_ID >= step ? prefixBuffer[LOCAL_ID-step] : 0);
        SYNC_THREADS;
        prefixBuffer[LOCAL_ID] += add;
        SYNC_THREADS;
    }

    if (block < ESP_ITER_SPREAD_NUM_SCAN_BLOCKS)
        blockOffsets[block] = prefixBuffer[LOCAL_ID];
}

KERNEL void addEspIterSpreadBinBlockOffsets(GLOBAL int* RESTRICT binOffsets, GLOBAL const int* RESTRICT blockOffsets) {
    for (int bin = GLOBAL_ID; bin < ESP_ITER_SPREAD_NUM_BINS; bin += GLOBAL_SIZE) {
        const int block = bin/ESP_ITER_SPREAD_SCAN_BLOCK_SIZE;
        const int base = (block == 0 ? 0 : blockOffsets[block-1]);
        binOffsets[bin+1] += base;
    }
}

KERNEL void scatterEspIterSpreadBins(GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL const int* RESTRICT binOffsets,
        GLOBAL int* RESTRICT binFill, GLOBAL int* RESTRICT binAtoms) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const int bin = computeEspIterSpreadBinIdFromCachedGrid(gridIndexCache[atom]);
        const int slot = ATOMIC_ADD(&binFill[bin], 1);
        binAtoms[binOffsets[bin]+slot] = atom;
    }
}

KERNEL void collectEspIterSpreadActiveBins(GLOBAL const int* RESTRICT binOffsets,
        GLOBAL int* RESTRICT activeBinCount, GLOBAL int* RESTRICT activeBins) {
    for (int bin = GLOBAL_ID; bin < ESP_ITER_SPREAD_NUM_BINS; bin += GLOBAL_SIZE) {
        if (binOffsets[bin+1] > binOffsets[bin]) {
            const int slot = ATOMIC_ADD(&activeBinCount[0], 1);
            activeBins[slot] = bin;
        }
    }
}

#if defined(__CUDACC__) && PME_ORDER >= 8
KERNEL __launch_bounds__(1024, 1) void gridSpreadInducedDipolesBinned(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
#elif defined(__CUDACC__) && PME_ORDER >= 7 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
KERNEL __launch_bounds__(512, 1) void gridSpreadInducedDipolesBinned(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
#elif defined(__CUDACC__) && PME_ORDER == 5
// Order-5 binned spread benefits from lower register pressure; this keeps
// 256-thread overrides valid while targeting at least three resident blocks/SM.
KERNEL __launch_bounds__(256, 3) void gridSpreadInducedDipolesBinned(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
#elif defined(__CUDACC__) && PME_ORDER == 6
KERNEL __launch_bounds__(384, 2) void gridSpreadInducedDipolesBinned(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
#else
KERNEL void gridSpreadInducedDipolesBinned(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
#endif
#ifndef HIPPO
        GLOBAL const real* RESTRICT inducedDipolePolar,
#endif
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#elif defined(HIPPO)
        GLOBAL real* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        GLOBAL const int* RESTRICT binOffsets, GLOBAL const int* RESTRICT binAtoms,
        GLOBAL const int* RESTRICT activeBinCount, GLOBAL const int* RESTRICT activeBins,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs) {
    LOCAL int binStart, binEnd, originX, originY, originZ;
    LOCAL int localAnchorX, localAnchorY, localAnchorZ;
    LOCAL real cartToFrac[3][3];
    LOCAL real2 theta1[PME_ORDER];
    LOCAL real2 theta2[PME_ORDER];
    LOCAL real2 theta3[PME_ORDER];
    LOCAL real dipoleX, dipoleY, dipoleZ;
#ifndef HIPPO
    LOCAL real dipolePolarX, dipolePolarY, dipolePolarZ;
#endif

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

    const bool ownsCell = (LOCAL_ID < ESP_ITER_SPREAD_BIN_VOLUME);
    const int localX = (ownsCell ? LOCAL_ID/(ESP_ITER_SPREAD_BIN_EDGE*ESP_ITER_SPREAD_BIN_EDGE) : 0);
    const int localRem = (ownsCell ? LOCAL_ID-localX*ESP_ITER_SPREAD_BIN_EDGE*ESP_ITER_SPREAD_BIN_EDGE : 0);
    const int localY = (ownsCell ? localRem/ESP_ITER_SPREAD_BIN_EDGE : 0);
    const int localZ = (ownsCell ? localRem-localY*ESP_ITER_SPREAD_BIN_EDGE : 0);

    const int activeCount = activeBinCount[0];
    for (int activeSlot = GROUP_ID; activeSlot < activeCount; activeSlot += NUM_GROUPS) {
    if (LOCAL_ID == 0) {
        const int numSuperX = (GRID_SIZE_X+1)/2;
        const int numSuperY = (GRID_SIZE_Y+1)/2;
        int bin = activeBins[activeSlot];
        const int spreadBin = bin;
        const int sx = bin % numSuperX;
        bin /= numSuperX;
        const int sy = bin % numSuperY;
        const int sz = bin / numSuperY;
        originX = 2*sx;
        originY = 2*sy;
        originZ = 2*sz;
        binStart = binOffsets[spreadBin];
        binEnd = binOffsets[spreadBin+1];
    }
    SYNC_THREADS;
    if (binStart == binEnd) {
        SYNC_THREADS;
        continue;
    }

#ifdef USE_FIXED_POINT_CHARGE_SPREADING
    mm_long accum1 = 0;
#else
    real accum1 = 0;
#endif
#ifndef HIPPO
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
    mm_long accum2 = 0;
#else
    real accum2 = 0;
#endif
#endif

    for (int slot = binStart; slot < binEnd; slot++) {
        if (LOCAL_ID == 0) {
            const int atom = binAtoms[slot];
            real4 pos = posq[atom];
            pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
            pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
            pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

            real3 cinducedDipole = make_real3(inducedDipole[3*atom], inducedDipole[3*atom+1], inducedDipole[3*atom+2]);
            dipoleX = cinducedDipole.x*cartToFrac[0][0] + cinducedDipole.y*cartToFrac[0][1] + cinducedDipole.z*cartToFrac[0][2];
            dipoleY = cinducedDipole.x*cartToFrac[1][0] + cinducedDipole.y*cartToFrac[1][1] + cinducedDipole.z*cartToFrac[1][2];
            dipoleZ = cinducedDipole.x*cartToFrac[2][0] + cinducedDipole.y*cartToFrac[2][1] + cinducedDipole.z*cartToFrac[2][2];
#ifndef HIPPO
            real3 cinducedDipolePolar = make_real3(inducedDipolePolar[3*atom], inducedDipolePolar[3*atom+1], inducedDipolePolar[3*atom+2]);
            dipolePolarX = cinducedDipolePolar.x*cartToFrac[0][0] + cinducedDipolePolar.y*cartToFrac[0][1] + cinducedDipolePolar.z*cartToFrac[0][2];
            dipolePolarY = cinducedDipolePolar.x*cartToFrac[1][0] + cinducedDipolePolar.y*cartToFrac[1][1] + cinducedDipolePolar.z*cartToFrac[1][2];
            dipolePolarZ = cinducedDipolePolar.x*cartToFrac[2][0] + cinducedDipolePolar.y*cartToFrac[2][1] + cinducedDipolePolar.z*cartToFrac[2][2];
#endif

            real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
            int ifr = computeEspGridIndex(w, GRID_SIZE_X);
            int igrid1 = ifr-ESP_STENCIL_SHIFT;
            computeEspPointFirstDerivatives(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
            scaleEspFirstDerivatives(theta1, (real) GRID_SIZE_X);
#endif

            w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
            ifr = computeEspGridIndex(w, GRID_SIZE_Y);
            int igrid2 = ifr-ESP_STENCIL_SHIFT;
            computeEspPointFirstDerivatives(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
            scaleEspFirstDerivatives(theta2, (real) GRID_SIZE_Y);
#endif

            w = pos.z*recipBoxVecZ.z;
            ifr = computeEspGridIndex(w, GRID_SIZE_Z);
            int igrid3 = ifr-ESP_STENCIL_SHIFT;
            computeEspPointFirstDerivatives(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
            scaleEspFirstDerivatives(theta3, (real) GRID_SIZE_Z);
#endif

            igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
            igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
            igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);
            localAnchorX = igrid1-originX;
            localAnchorY = igrid2-originY;
            localAnchorZ = igrid3-originZ;
        }
        SYNC_THREADS;

        if (ownsCell) {
            const int ix = localX-localAnchorX;
            const int iy = localY-localAnchorY;
            const int iz = localZ-localAnchorZ;
            if ((unsigned) ix < PME_ORDER && (unsigned) iy < PME_ORDER && (unsigned) iz < PME_ORDER) {
                real2 t = theta1[
#ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                    PME_ORDER-1-ix
#else
                    ix
#endif
                ];
#ifdef AMOEBA_ESP_SPREAD_FLIP_X
                t.y = -t.y;
#endif
                real2 u = theta2[iy];
                real2 v = theta3[
#ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                    PME_ORDER-1-iz
#else
                    iz
#endif
                ];
#ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                v.y = -v.y;
#endif
                real term01 = dipoleY*t.x*u.y + dipoleX*t.y*u.x;
                real term11 = dipoleZ*t.x*u.x;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                accum1 += realToFixedPoint(term01*v.x + term11*v.y);
#else
                accum1 += term01*v.x + term11*v.y;
#endif
#ifndef HIPPO
                real term02 = dipolePolarY*t.x*u.y + dipolePolarX*t.y*u.x;
                real term12 = dipolePolarZ*t.x*u.x;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                accum2 += realToFixedPoint(term02*v.x + term12*v.y);
#else
                accum2 += term02*v.x + term12*v.y;
#endif
#endif
            }
        }
        SYNC_THREADS;
    }

    if (ownsCell) {
        int xindex = originX+localX;
        xindex -= (xindex >= GRID_SIZE_X ? GRID_SIZE_X : 0);
        int yindex = originY+localY;
        yindex -= (yindex >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
        int zindex = originZ+localZ;
        zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
        const int index = (xindex*GRID_SIZE_Y + yindex)*GRID_SIZE_Z + zindex;
#ifdef HIPPO
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
        if (accum1 != 0)
            ATOMIC_ADD(&pmeGrid[index], (mm_ulong) accum1);
    #else
        if (accum1 != 0)
            ATOMIC_ADD(&pmeGrid[index], accum1);
    #endif
#elif defined(HIPPO)
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
        if (accum1 != 0)
            ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) accum1);
    #else
        if (accum1 != 0)
            ATOMIC_ADD(&pmeGrid[index].x, accum1);
    #endif
#else
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
        if (accum1 != 0)
            ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) accum1);
        if (accum2 != 0)
            ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) accum2);
    #else
        if (accum1 != 0)
            ATOMIC_ADD(&pmeGrid[index].x, accum1);
        if (accum2 != 0)
            ATOMIC_ADD(&pmeGrid[index].y, accum2);
    #endif
#endif
    }
    SYNC_THREADS;
    }
}

#endif

#if !defined(USE_ESP) || defined(AMOEBA_ESP_BSPLINE_BASIS)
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

#if defined(USE_ESP) && defined(AMOEBA_ESP_BSPLINE_BASIS)
DEVICE inline void computeHybridBsplinePoint(real4* thetai, real w, real* array) {
    computeBSplinePoint(thetai, w, array);
}
#endif

/**
 * Convert the fixed multipoles from Cartesian to fractional coordinates.
 */
KERNEL void transformMultipolesToFractionalCoordinates(GLOBAL const real* RESTRICT labDipole,
#ifdef HIPPO
        GLOBAL const real* RESTRICT labQXX, GLOBAL const real* RESTRICT labQXY, GLOBAL const real* RESTRICT labQXZ, GLOBAL const real* RESTRICT labQYY, GLOBAL const real* RESTRICT labQYZ,
#else
        GLOBAL const real* RESTRICT labQuadrupole,
#endif
        GLOBAL real* RESTRICT fracDipole, GLOBAL real* RESTRICT fracQuadrupole, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    // Build matrices for transforming the dipoles and quadrupoles.

    LOCAL real a[3][3];
    if (LOCAL_ID == 0) {
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && !defined(AMOEBA_ESP_GRID_SOURCE_DERIVS)
        a[0][0] = recipBoxVecX.x;
        a[0][1] = recipBoxVecY.x;
        a[0][2] = recipBoxVecZ.x;
        a[1][0] = recipBoxVecX.y;
        a[1][1] = recipBoxVecY.y;
        a[1][2] = recipBoxVecZ.y;
        a[2][0] = recipBoxVecX.z;
        a[2][1] = recipBoxVecY.z;
        a[2][2] = recipBoxVecZ.z;
#else
        a[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        a[0][1] = GRID_SIZE_X*recipBoxVecY.x;
        a[0][2] = GRID_SIZE_X*recipBoxVecZ.x;
        a[1][0] = GRID_SIZE_Y*recipBoxVecX.y;
        a[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        a[1][2] = GRID_SIZE_Y*recipBoxVecZ.y;
        a[2][0] = GRID_SIZE_Z*recipBoxVecX.z;
        a[2][1] = GRID_SIZE_Z*recipBoxVecY.z;
        a[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
#endif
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
#ifdef HIPPO
            real quadrupole = quadScale[0]*b[j][0]*labQXX[i] +
                              quadScale[1]*b[j][1]*labQXY[i] +
                              quadScale[2]*b[j][2]*labQXZ[i] +
                              quadScale[3]*b[j][3]*labQYY[i] +
                              quadScale[4]*b[j][4]*labQYZ[i] -
                              quadScale[5]*b[j][5]*(labQXX[i]+labQYY[i]);
#else
            real quadrupole = 0;
            for (int k = 0; k < 5; k++)
                quadrupole += quadScale[k]*b[j][k]*labQuadrupole[5*i+k];
            quadrupole -= quadScale[5]*b[j][5]*(labQuadrupole[5*i]+labQuadrupole[5*i+3]);
#endif
#if defined(USE_ESP) && defined(AMOEBA_ESP_GRID_SOURCE_DERIVS) && defined(AMOEBA_ESP_SOURCE_QUAD_PI2)
            quadrupole *= (real) (M_PI*M_PI);
#endif
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && !defined(AMOEBA_ESP_GRID_SOURCE_DERIVS) && defined(AMOEBA_ESP_SOURCE_QUAD_GRID)
            const real quadGridScale[] = {
                (real) (GRID_SIZE_X*GRID_SIZE_X),
                (real) (GRID_SIZE_X*GRID_SIZE_Y),
                (real) (GRID_SIZE_X*GRID_SIZE_Z),
                (real) (GRID_SIZE_Y*GRID_SIZE_Y),
                (real) (GRID_SIZE_Y*GRID_SIZE_Z),
                (real) (GRID_SIZE_Z*GRID_SIZE_Z)
            };
            quadrupole *= quadGridScale[j];
#endif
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
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && !defined(AMOEBA_ESP_GRID_CONTRACTION_DERIVS)
        a[0][0] = recipBoxVecX.x;
        a[1][0] = recipBoxVecY.x;
        a[2][0] = recipBoxVecZ.x;
        a[0][1] = recipBoxVecX.y;
        a[1][1] = recipBoxVecY.y;
        a[2][1] = recipBoxVecZ.y;
        a[0][2] = recipBoxVecX.z;
        a[1][2] = recipBoxVecY.z;
        a[2][2] = recipBoxVecZ.z;
#else
        a[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        a[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        a[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        a[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        a[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        a[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        a[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        a[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        a[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
#endif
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
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && !defined(AMOEBA_ESP_GRID_CONTRACTION_DERIVS)
        a[0][0] = recipBoxVecX.x;
        a[1][0] = recipBoxVecY.x;
        a[2][0] = recipBoxVecZ.x;
        a[0][1] = recipBoxVecX.y;
        a[1][1] = recipBoxVecY.y;
        a[2][1] = recipBoxVecZ.y;
        a[0][2] = recipBoxVecX.z;
        a[1][2] = recipBoxVecY.z;
        a[2][2] = recipBoxVecZ.z;
#else
        a[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        a[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        a[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        a[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        a[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        a[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        a[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        a[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        a[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
#endif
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

// ESP only: 64-thread blocks with at least 8 resident blocks per SM cap the kernel at 128 registers per thread
// (the uncapped ESP build uses about 254 and runs one block per SM).  The PME build is left as in stock OpenMM.
#if defined(__CUDACC__) && defined(USE_ESP)
KERNEL __launch_bounds__(64, 8) void gridSpreadFixedMultipoles(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT fracDipole,
#else
KERNEL void gridSpreadFixedMultipoles(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT fracDipole,
#endif
        GLOBAL const real* RESTRICT fracQuadrupole,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#elif defined(HIPPO)
        GLOBAL real* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
#ifdef HIPPO
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge,
#endif
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#ifdef USE_ESP
        , GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs,
        GLOBAL const real* RESTRICT espSpreadDer2Coeffs, GLOBAL const real* RESTRICT espSpreadDer3Coeffs
#endif
        , int atomStart, int atomCount
        ) {
#if !defined(USE_ESP) || defined(AMOEBA_ESP_BSPLINE_BASIS)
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
#ifdef HIPPO
        real atomCharge = coreCharge[m]+valenceCharge[m];
#else
        real atomCharge = pos.w;
#endif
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
#ifdef USE_ESP
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
#else
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
#ifdef AMOEBA_ESP_BSPLINE_BASIS
        computeHybridBsplinePoint(theta1, w, array);
#else
        computeEspPoint(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspDerivatives(theta1, (real) GRID_SIZE_X);
#endif
#endif
#else
        computeBSplinePoint(theta1, w, array);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
 #ifdef AMOEBA_ESP_BSPLINE_BASIS
        computeHybridBsplinePoint(theta2, w, array);
 #else
        computeEspPoint(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspDerivatives(theta2, (real) GRID_SIZE_Y);
#endif
 #endif
#else
        computeBSplinePoint(theta2, w, array);
#endif
        w = pos.z*recipBoxVecZ.z;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
 #ifdef AMOEBA_ESP_BSPLINE_BASIS
        computeHybridBsplinePoint(theta3, w, array);
 #else
        computeEspPoint(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspDerivatives(theta3, (real) GRID_SIZE_Z);
#endif
 #endif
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
 #ifdef USE_ESP
            real4 t = theta1[
 #ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                PME_ORDER-1-ix
 #else
                ix
 #endif
            ];
 #ifdef AMOEBA_ESP_SPREAD_FLIP_X
            t.y = -t.y;
            t.w = -t.w;
 #endif
 #else
            real4 t = theta1[ix];
 #endif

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
 #ifdef USE_ESP
                    real4 v = theta3[
 #ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                        PME_ORDER-1-iz
 #else
                        iz
 #endif
                    ];
 #ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                    v.y = -v.y;
                    v.w = -v.w;
 #endif
 #else
                    real4 v = theta3[iz];
 #endif
                    real add = term0*v.x + term1*v.y + term2*v.z;
#ifdef HIPPO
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

#if defined(USE_ESP) && !defined(HIPPO)
KERNEL void updateInducedReciprocalGeometryCache(GLOBAL const real4* RESTRICT posq,
        GLOBAL int4* RESTRICT gridIndexCache, GLOBAL real4* RESTRICT theta1Cache,
        GLOBAL real4* RESTRICT theta2Cache, GLOBAL real4* RESTRICT theta3Cache,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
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
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspPoint(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspPoint(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
        computeEspPoint(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);

        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);
        gridIndexCache[m] = make_int4(igrid1, igrid2, igrid3, 0);
        const int base = m*PME_ORDER;
        for (int i = 0; i < PME_ORDER; i++) {
            theta1Cache[base+i] = theta1[i];
            theta2Cache[base+i] = theta2[i];
            theta3Cache[base+i] = theta3[i];
        }
    }
}

#ifndef AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK
#define AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK 32
#endif
#ifndef AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK
#define AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK 8
#endif
KERNEL void gridSpreadInducedDipolesCached(GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const real* RESTRICT inducedDipolePolar, GLOBAL const int4* RESTRICT gridIndexCache,
        GLOBAL const real4* RESTRICT theta1Cache, GLOBAL const real4* RESTRICT theta2Cache,
        GLOBAL const real4* RESTRICT theta3Cache,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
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
        real3 cinducedDipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
        real3 finducedDipole = make_real3(cinducedDipole.x*cartToFrac[0][0] + cinducedDipole.y*cartToFrac[0][1] + cinducedDipole.z*cartToFrac[0][2],
                                          cinducedDipole.x*cartToFrac[1][0] + cinducedDipole.y*cartToFrac[1][1] + cinducedDipole.z*cartToFrac[1][2],
                                          cinducedDipole.x*cartToFrac[2][0] + cinducedDipole.y*cartToFrac[2][1] + cinducedDipole.z*cartToFrac[2][2]);
        real3 cinducedDipolePolar = make_real3(inducedDipolePolar[3*m], inducedDipolePolar[3*m+1], inducedDipolePolar[3*m+2]);
        real3 finducedDipolePolar = make_real3(cinducedDipolePolar.x*cartToFrac[0][0] + cinducedDipolePolar.y*cartToFrac[0][1] + cinducedDipolePolar.z*cartToFrac[0][2],
                                               cinducedDipolePolar.x*cartToFrac[1][0] + cinducedDipolePolar.y*cartToFrac[1][1] + cinducedDipolePolar.z*cartToFrac[1][2],
                                               cinducedDipolePolar.x*cartToFrac[2][0] + cinducedDipolePolar.y*cartToFrac[2][1] + cinducedDipolePolar.z*cartToFrac[2][2]);
        int4 grid = gridIndexCache[m];
        const int igrid1 = grid.x;
        const int igrid2 = grid.y;
        const int igrid3 = grid.z;
        const int base = m*PME_ORDER;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int xbase = igrid1+ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
            real4 thetaX = theta1Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
            real2 t = make_real2(thetaX.x, thetaX.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_X
            t.y = -t.y;
#endif
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real4 thetaY = theta2Cache[base+iy];
                real2 u = make_real2(thetaY.x, thetaY.y);
                real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                real term11 = finducedDipole.z*t.x*u.x;
                real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                real term12 = finducedDipolePolar.z*t.x*u.x;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = igrid3+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = ybase + zindex;
                    real4 thetaZ = theta3Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
                    real2 v = make_real2(thetaZ.x, thetaZ.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                    v.y = -v.y;
#endif
                    real add1 = term01*v.x + term11*v.y;
                    real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                    ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
                    ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
                }
            }
        }
    }
}

// atomicAdd(float2*, float2) updates both packed grid channels with one atomic.  The overload exists only for sm_90
// and later, and only in the CUDA 12.1 and later compilers: NVRTC 11.8 and 12.0 also target sm_90 but reject the
// call, so the architecture alone does not decide.  NVRTC predefines __CUDACC_VER_MAJOR__ and __CUDACC_VER_MINOR__.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1)
#define ESP_VECTOR_ATOMIC_ADD
#endif
#endif

// (E) Investigation note: this kernel is L2-bound (70.7% L2 throughput,
// WarpCyc/Iss = 86) due to atomicAdd contention on the global pmeGrid. A
// vkspread M3 style SMEM accumulator (each block owns a tile of grid cells,
// atomicAdds go to SMEM, flush to global once per block) would reduce L2
// pressure but requires:
//   1. block-to-tile assignment based on spatial binning of atoms
//   2. SMEM grid buffer sized to PME_ORDER^3 * blockTileVolume (PME_ORDER=5
//      ESP -> 125 cells per atom, blockTile ~10^3 atoms -> ~125 KB SMEM)
//   3. global flush kernel after spread
// Deferred: 1-2 day implementation; expected ~3-4% wall-clock win at 100k
// atoms (this kernel is 1.7-8% of GPU time depending on phase). See
// Reference: FINUFFT spreading methods research notes.
// section on M3 pattern for reference implementation.
KERNEL void gridSpreadInducedDipolesCachedGromacs(GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const real* RESTRICT inducedDipolePolar, GLOBAL const int4* RESTRICT gridIndexCache,
        GLOBAL const real4* RESTRICT theta1Cache, GLOBAL const real4* RESTRICT theta2Cache,
        GLOBAL const real4* RESTRICT theta3Cache,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
    LOCAL real cartToFrac[3][3];
    LOCAL int sm_gridline[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][3];
    LOCAL real2 sm_thetaX[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 sm_thetaY[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 sm_thetaZ[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real3 sm_finduced[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK];
    LOCAL real3 sm_finducedPolar[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK];
#if PME_ORDER == 5
    const int threadsPerAtom = 32;
#else
    const int threadsPerAtom = PME_ORDER;
#endif
    const int atomsPerBlock = AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK;
    const int atomSlot = LOCAL_ID/threadsPerAtom;
#if PME_ORDER == 5
    const int atomThread = LOCAL_ID & 31;
    const int iy = atomThread/PME_ORDER;
    const int iz = atomThread-iy*PME_ORDER;
#else
    const int iz = LOCAL_ID-atomSlot*threadsPerAtom;
#endif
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
    const int numAtomBatches = (atomCount+atomsPerBlock-1)/atomsPerBlock;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomStart+atomBatch*atomsPerBlock+atomSlot;
        const bool hasAtom = (m < atomEnd);
        if (hasAtom) {
#if PME_ORDER == 5
            if (atomThread == 0) {
#else
            if (iz == 0) {
#endif
                real3 cinducedDipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
                sm_finduced[atomSlot] = make_real3(cinducedDipole.x*cartToFrac[0][0] + cinducedDipole.y*cartToFrac[0][1] + cinducedDipole.z*cartToFrac[0][2],
                                                   cinducedDipole.x*cartToFrac[1][0] + cinducedDipole.y*cartToFrac[1][1] + cinducedDipole.z*cartToFrac[1][2],
                                                   cinducedDipole.x*cartToFrac[2][0] + cinducedDipole.y*cartToFrac[2][1] + cinducedDipole.z*cartToFrac[2][2]);
                real3 cinducedDipolePolar = make_real3(inducedDipolePolar[3*m], inducedDipolePolar[3*m+1], inducedDipolePolar[3*m+2]);
                sm_finducedPolar[atomSlot] = make_real3(cinducedDipolePolar.x*cartToFrac[0][0] + cinducedDipolePolar.y*cartToFrac[0][1] + cinducedDipolePolar.z*cartToFrac[0][2],
                                                        cinducedDipolePolar.x*cartToFrac[1][0] + cinducedDipolePolar.y*cartToFrac[1][1] + cinducedDipolePolar.z*cartToFrac[1][2],
                                                        cinducedDipolePolar.x*cartToFrac[2][0] + cinducedDipolePolar.y*cartToFrac[2][1] + cinducedDipolePolar.z*cartToFrac[2][2]);
                int4 grid = gridIndexCache[m];
                sm_gridline[atomSlot][0] = grid.x;
                sm_gridline[atomSlot][1] = grid.y;
                sm_gridline[atomSlot][2] = grid.z;
            }
#if PME_ORDER == 5
            if (atomThread < PME_ORDER) {
#endif
                const int base = m*PME_ORDER;
                real4 thetaX = theta1Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                    PME_ORDER-1-iz
#else
                    iz
#endif
                ];
                real2 t = make_real2(thetaX.x, thetaX.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_X
                t.y = -t.y;
#endif
                sm_thetaX[atomSlot][iz] = t;

                real4 thetaY = theta2Cache[base+iz];
                sm_thetaY[atomSlot][iz] = make_real2(thetaY.x, thetaY.y);

                real4 thetaZ = theta3Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                    PME_ORDER-1-iz
#else
                    iz
#endif
                ];
                real2 v = make_real2(thetaZ.x, thetaZ.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                v.y = -v.y;
#endif
                sm_thetaZ[atomSlot][iz] = v;
#if PME_ORDER == 5
            }
#endif
        }
        SYNC_THREADS;

#if PME_ORDER == 5
        if (hasAtom && atomThread < PME_ORDER*PME_ORDER) {
#else
        if (hasAtom) {
#endif
            const int igrid1 = sm_gridline[atomSlot][0];
            const int igrid2 = sm_gridline[atomSlot][1];
            const int igrid3 = sm_gridline[atomSlot][2];
            const real3 finducedDipole = sm_finduced[atomSlot];
            const real3 finducedDipolePolar = sm_finducedPolar[atomSlot];
            int zindex = igrid3+iz;
            zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            real2 v = sm_thetaZ[atomSlot][iz];
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int xbase = igrid1+ix;
                xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
                real2 t = sm_thetaX[atomSlot][ix];
#if PME_ORDER == 5
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real2 u = sm_thetaY[atomSlot][iy];
                real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                real term11 = finducedDipole.z*t.x*u.x;
                real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                real term12 = finducedDipolePolar.z*t.x*u.x;
                int index = ybase + zindex;
                real add1 = term01*v.x + term11*v.y;
                real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#elif defined(ESP_VECTOR_ATOMIC_ADD)
                // One vector atomic for both packed channels halves the atomic traffic.
                atomicAdd(&pmeGrid[index], make_real2(add1, add2));
#else
                ATOMIC_ADD(&pmeGrid[index].x, add1);
                ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
#else
                for (int iy = 0; iy < PME_ORDER; iy++) {
                    int ybase = igrid2+iy;
                    ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    ybase = xbase + ybase*GRID_SIZE_Z;
                    real2 u = sm_thetaY[atomSlot][iy];
                    real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                    real term11 = finducedDipole.z*t.x*u.x;
                    real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                    real term12 = finducedDipolePolar.z*t.x*u.x;
                    int index = ybase + zindex;
                    real add1 = term01*v.x + term11*v.y;
                    real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                    ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#elif defined(ESP_VECTOR_ATOMIC_ADD)
                    atomicAdd(&pmeGrid[index], make_real2(add1, add2));
#else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
                    ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
                }
#endif
            }
        }
        SYNC_THREADS;
    }
}
#endif

KERNEL void gridSpreadInducedDipoles(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
#ifndef HIPPO
        GLOBAL const real* RESTRICT inducedDipolePolar,
#endif
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#elif defined(HIPPO)
        GLOBAL real* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#ifdef USE_ESP
        , GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs
#endif
        , int atomStart, int atomCount
        ) {
#ifndef USE_ESP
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
#ifndef USE_ESP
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
#ifndef HIPPO
        real3 cinducedDipolePolar = make_real3(inducedDipolePolar[3*m], inducedDipolePolar[3*m+1], inducedDipolePolar[3*m+2]);
        real3 finducedDipolePolar = make_real3(cinducedDipolePolar.x*cartToFrac[0][0] + cinducedDipolePolar.y*cartToFrac[0][1] + cinducedDipolePolar.z*cartToFrac[0][2],
                                               cinducedDipolePolar.x*cartToFrac[1][0] + cinducedDipolePolar.y*cartToFrac[1][1] + cinducedDipolePolar.z*cartToFrac[1][2],
                                               cinducedDipolePolar.x*cartToFrac[2][0] + cinducedDipolePolar.y*cartToFrac[2][1] + cinducedDipolePolar.z*cartToFrac[2][2]);
#endif

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
#ifdef USE_ESP
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
#else
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
        computeEspPointFirstDerivatives(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspFirstDerivatives(theta1, (real) GRID_SIZE_X);
#endif
#else
        computeBSplinePoint(theta1, w, array);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
        computeEspPointFirstDerivatives(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspFirstDerivatives(theta2, (real) GRID_SIZE_Y);
#endif
#else
        computeBSplinePoint(theta2, w, array);
#endif
        w = pos.z*recipBoxVecZ.z;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
        computeEspPointFirstDerivatives(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspFirstDerivatives(theta3, (real) GRID_SIZE_Z);
#endif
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
#ifdef USE_ESP
            real2 t = theta1[
#ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
#ifdef AMOEBA_ESP_SPREAD_FLIP_X
            t.y = -t.y;
#endif
#else
            real4 t = theta1[ix];
#endif

            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
#ifdef USE_ESP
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
#ifndef HIPPO
                real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                real term12 = finducedDipolePolar.z*t.x*u.x;
#endif
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = igrid3+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = ybase + zindex;
#ifdef USE_ESP
                    real2 v = theta3[
#ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
#ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                    v.y = -v.y;
#endif
#else
                    real4 v = theta3[iz];
#endif

                    real add1 = term01*v.x + term11*v.y;
#ifdef HIPPO
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[index], (mm_ulong) realToFixedPoint(add1));
    #else
                    ATOMIC_ADD(&pmeGrid[index], add1);
    #endif
#elif defined(HIPPO)
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
    #else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
    #endif
#else
                    real add2 = term02*v.x + term12*v.y;
    #ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                    ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
    #else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
                    ATOMIC_ADD(&pmeGrid[index].y, add2);
    #endif
#endif
                }
            }
        }
    }
}

KERNEL void finishSpreadCharge(GLOBAL const mm_long* RESTRICT pmeGridLong, GLOBAL real* RESTRICT pmeGrid) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#else
    const unsigned int gridSize = 2*GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    real scale = 1/(real) 0x100000000;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        pmeGrid[index] = scale*pmeGridLong[index];
}

KERNEL void reciprocalConvolution(GLOBAL real2* RESTRICT pmeGrid, GLOBAL const real* RESTRICT pmeBsplineModuliX,
        GLOBAL const real* RESTRICT pmeBsplineModuliY, GLOBAL const real* RESTRICT pmeBsplineModuliZ, real4 periodicBoxSize,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#ifdef USE_ESP
        , GLOBAL const real* RESTRICT espInvModuliX, GLOBAL const real* RESTRICT espInvModuliY,
        GLOBAL const real* RESTRICT espInvModuliZ, GLOBAL const real* RESTRICT espSplitChebCoeffs
#endif
        ) {
#ifdef HIPPO
    // R2C stores into a half complex matrix where the last dimension is cut by half
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    real expFactor = M_PI*M_PI/(EWALD_ALPHA*EWALD_ALPHA);
#ifdef USE_ESP
    real scaleFactor = (real) 0.5f*RECIP(M_PI*periodicBoxSize.x*periodicBoxSize.y*periodicBoxSize.z);
#else
    real scaleFactor = RECIP(M_PI*periodicBoxSize.x*periodicBoxSize.y*periodicBoxSize.z);
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
#ifdef HIPPO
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
        real bx = pmeBsplineModuliX[kx];
        real by = pmeBsplineModuliY[ky];
        real bz = pmeBsplineModuliZ[kz];
        real2 grid = pmeGrid[index];
        real m2 = mhx*mhx+mhy*mhy+mhz*mhz;
#ifdef USE_ESP
        real arg = SQRT(m2)*(real) ESP_ARG_SCALE;
#ifdef AMOEBA_ESP_EWALD_SPLIT
        real splitVal = EXP(-expFactor*m2);
#else
        real splitVal = (arg > (real) 1 ? (real) 0 : espEvaluateChebyshev(espSplitChebCoeffs, arg));
#endif
#ifdef AMOEBA_ESP_BSPLINE_BASIS
        real denom = m2*bx*by*bz;
        real eterm = scaleFactor*splitVal/denom;
#else
        real eterm = scaleFactor*splitVal*((real) espInvModuliX[kx])*((real) espInvModuliY[ky])*((real) espInvModuliZ[kz])/m2;
#endif
#else
        real denom = m2*bx*by*bz;
        real eterm = scaleFactor*EXP(-expFactor*m2)/denom;
#endif
        pmeGrid[index] = make_real2(grid.x*eterm, grid.y*eterm);
    }
}

#if defined(USE_ESP)
KERNEL void clearComplexGrid(GLOBAL real2* RESTRICT grid) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        grid[index] = make_real2(0, 0);
}

KERNEL void addComplexGrid(GLOBAL const real2* RESTRICT src, GLOBAL real2* RESTRICT dst) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        dst[index] = make_real2(dst[index].x+src[index].x, dst[index].y+src[index].y);
}

KERNEL void addComplexGridAsImag(GLOBAL const real2* RESTRICT src, GLOBAL real2* RESTRICT dst) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        dst[index] = make_real2(dst[index].x-src[index].y, dst[index].y+src[index].x);
}

KERNEL void addLongBuffer(GLOBAL const mm_long* RESTRICT src, GLOBAL mm_long* RESTRICT dst, int numElements) {
    for (int index = GLOBAL_ID; index < numElements; index += GLOBAL_SIZE)
        dst[index] += src[index];
}

KERNEL void gatherComponentMajorReal(GLOBAL const real* RESTRICT src, GLOBAL real* RESTRICT dst, int atomStart, int atomCount, int numAtoms, int numComponents) {
    const int total = atomCount*numComponents;
    for (int index = GLOBAL_ID; index < total; index += GLOBAL_SIZE) {
        const int component = index/atomCount;
        const int atom = atomStart + index - component*atomCount;
        dst[component*numAtoms + atom] = src[component*numAtoms + atom];
    }
}

KERNEL void gridSpreadFixedMultipoleComponent(
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT fracDipole,
        GLOBAL const real* RESTRICT fracQuadrupole, GLOBAL real2* RESTRICT pmeGrid, int component,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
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

        real weight = 0;
        if (component == 0)
            weight = pos.w;
        else if (component >= 1 && component <= 3)
            weight = fracDipole[m*3+(component-1)];
        else
            weight = fracQuadrupole[m*6+(component-4)];
        if (weight == 0)
            continue;

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta3, w, espSpreadCoeffs);

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real tx = theta1[ix];
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real txy = weight*tx*theta2[iy];
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    ATOMIC_ADD(&pmeGrid[index].x, txy*theta3[iz]);
                }
            }
        }
    }
}

KERNEL void gridSpreadLabDipoleComponent(
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT labDipole,
        GLOBAL real2* RESTRICT pmeGrid, int component,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs) {
    real theta1[PME_ORDER];
    real theta2[PME_ORDER];
    real theta3[PME_ORDER];
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real weight = labDipole[3*m+component];
        if (weight == 0)
            continue;
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta3, w, espSpreadCoeffs);

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real tx = theta1[ix];
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real txy = weight*tx*theta2[iy];
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    ATOMIC_ADD(&pmeGrid[index].x, txy*theta3[iz]);
                }
            }
        }
    }
}

KERNEL void gridSpreadInducedDipoleComponent(
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL real2* RESTRICT pmeGrid, int component,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs) {
    real theta1[PME_ORDER];
    real theta2[PME_ORDER];
    real theta3[PME_ORDER];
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
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);
        real3 cinducedDipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
        real weight = cinducedDipole.x*cartToFrac[component][0] + cinducedDipole.y*cartToFrac[component][1] + cinducedDipole.z*cartToFrac[component][2];
        if (weight == 0)
            continue;

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta3, w, espSpreadCoeffs);

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real tx = theta1[ix];
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real txy = weight*tx*theta2[iy];
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    ATOMIC_ADD(&pmeGrid[index].x, txy*theta3[iz]);
                }
            }
        }
    }
}

KERNEL void gridSpreadLabQuadrupoleComponent(
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT labQuadrupole,
        GLOBAL real2* RESTRICT pmeGrid, int component,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs) {
    real theta1[PME_ORDER];
    real theta2[PME_ORDER];
    real theta3[PME_ORDER];
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real weight = 0;
        if (component == 0)
            weight = labQuadrupole[5*m];
        else if (component == 1)
            weight = labQuadrupole[5*m+3];
        else if (component == 2)
            weight = -(labQuadrupole[5*m]+labQuadrupole[5*m+3]);
        else if (component == 3)
            weight = 2*labQuadrupole[5*m+1];
        else if (component == 4)
            weight = 2*labQuadrupole[5*m+2];
        else
            weight = 2*labQuadrupole[5*m+4];
        if (weight == 0)
            continue;
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta3, w, espSpreadCoeffs);

        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real tx = theta1[ix];
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real txy = weight*tx*theta2[iy];
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    ATOMIC_ADD(&pmeGrid[index].x, txy*theta3[iz]);
                }
            }
        }
    }
}

KERNEL void gridSpreadFractionalQuadrupolesOnly(
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT fracQuadrupole,
        GLOBAL real2* RESTRICT pmeGrid,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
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

        real atomQuadrupoleXX = fracQuadrupole[m*6];
        real atomQuadrupoleXY = fracQuadrupole[m*6+1];
        real atomQuadrupoleXZ = fracQuadrupole[m*6+2];
        real atomQuadrupoleYY = fracQuadrupole[m*6+3];
        real atomQuadrupoleYZ = fracQuadrupole[m*6+4];
        real atomQuadrupoleZZ = fracQuadrupole[m*6+5];

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspPoint(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspDerivatives(theta1, (real) GRID_SIZE_X);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspPoint(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspDerivatives(theta2, (real) GRID_SIZE_Y);
#endif
        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
        computeEspPoint(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_SOURCE)
        scaleEspDerivatives(theta3, (real) GRID_SIZE_Z);
#endif
        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);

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
                real term0 = atomQuadrupoleYY*t.x*u.z + atomQuadrupoleXY*t.y*u.y + atomQuadrupoleXX*t.z*u.x;
                real term1 = atomQuadrupoleYZ*t.x*u.y + atomQuadrupoleXZ*t.y*u.x;
                real term2 = atomQuadrupoleZZ*t.x*u.x;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = igrid3+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = ybase + zindex;
                    real4 v = theta3[iz];
                    real add = term0*v.x + term1*v.y + term2*v.z;
                    ATOMIC_ADD(&pmeGrid[index].x, add);
                }
            }
        }
    }
}

KERNEL void expandHalfComplexGridToFullComplex(GLOBAL const real2* RESTRICT src, GLOBAL real2* RESTRICT dst) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        int kx = index/(GRID_SIZE_Y*GRID_SIZE_Z);
        int remainder = index-kx*GRID_SIZE_Y*GRID_SIZE_Z;
        int ky = remainder/GRID_SIZE_Z;
        int kz = remainder-ky*GRID_SIZE_Z;
        int srcKx = kx;
        int srcKy = ky;
        int srcKz = kz;
        bool conjugate = false;
        if (kz >= GRID_SIZE_Z/2+1) {
            srcKx = (kx == 0 ? 0 : GRID_SIZE_X-kx);
            srcKy = (ky == 0 ? 0 : GRID_SIZE_Y-ky);
            srcKz = GRID_SIZE_Z-kz;
            conjugate = true;
        }
        int srcIndex = srcKz + srcKy*(GRID_SIZE_Z/2+1) + srcKx*(GRID_SIZE_Y*(GRID_SIZE_Z/2+1));
        real2 value = src[srcIndex];
        dst[index] = (conjugate ? make_real2(value.x, -value.y) : value);
    }
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        dst[index] = src[index];
#endif
}

KERNEL void copyComplexGrid(GLOBAL const real2* RESTRICT src, GLOBAL real2* RESTRICT dst) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        dst[index] = src[index];
}

KERNEL void applyFractionalDerivativeToGrid(GLOBAL real2* RESTRICT pmeGrid, int derivX, int derivY, int derivZ, real oddSign, int useGridScale) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
#ifdef HIPPO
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
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        const real scaleX = (useGridScale ? (real) (2*M_PI*mx/(real) GRID_SIZE_X) : (real) (2*M_PI*mx));
        const real scaleY = (useGridScale ? (real) (2*M_PI*my/(real) GRID_SIZE_Y) : (real) (2*M_PI*my));
        const real scaleZ = (useGridScale ? (real) (2*M_PI*mz/(real) GRID_SIZE_Z) : (real) (2*M_PI*mz));
        real2 factor = complexMul(complexMul(complexIkmPowerSigned(scaleX, derivX, oddSign),
                                             complexIkmPowerSigned(scaleY, derivY, oddSign)),
                                  complexIkmPowerSigned(scaleZ, derivZ, oddSign));
        pmeGrid[index] = complexMul(pmeGrid[index], factor);
    }
}

KERNEL void applyCartesianDerivativeToGrid(GLOBAL real2* RESTRICT pmeGrid, int derivX, int derivY, int derivZ,
        real oddSign, int useGridScale, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
#ifdef HIPPO
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*(GRID_SIZE_Z/2+1);
#else
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
#endif
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
#ifdef HIPPO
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
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        const real mxScale = useGridScale ? (real) mx/(real) GRID_SIZE_X : (real) mx;
        const real myScale = useGridScale ? (real) my/(real) GRID_SIZE_Y : (real) my;
        const real mzScale = useGridScale ? (real) mz/(real) GRID_SIZE_Z : (real) mz;
        const real kcx = (real) (2*M_PI*(mxScale*recipBoxVecX.x));
        const real kcy = (real) (2*M_PI*(mxScale*recipBoxVecY.x + myScale*recipBoxVecY.y));
        const real kcz = (real) (2*M_PI*(mxScale*recipBoxVecZ.x + myScale*recipBoxVecZ.y + mzScale*recipBoxVecZ.z));
        real2 factor = complexMul(complexMul(complexIkmPowerSigned(kcx, derivX, oddSign),
                                             complexIkmPowerSigned(kcy, derivY, oddSign)),
                                  complexIkmPowerSigned(kcz, derivZ, oddSign));
        pmeGrid[index] = complexMul(pmeGrid[index], factor);
    }
}

KERNEL void applyFractionalDerivativeToFullComplexGrid(GLOBAL real2* RESTRICT pmeGrid, int derivX, int derivY, int derivZ,
        real oddSign, int useGridScale) {
    const unsigned int gridSize = GRID_SIZE_X*GRID_SIZE_Y*GRID_SIZE_Z;
    for (int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        int kx = index/(GRID_SIZE_Y*GRID_SIZE_Z);
        int remainder = index-kx*GRID_SIZE_Y*GRID_SIZE_Z;
        int ky = remainder/GRID_SIZE_Z;
        int kz = remainder-ky*GRID_SIZE_Z;
        int mx = (kx < (GRID_SIZE_X+1)/2) ? kx : (kx-GRID_SIZE_X);
        int my = (ky < (GRID_SIZE_Y+1)/2) ? ky : (ky-GRID_SIZE_Y);
        int mz = (kz < (GRID_SIZE_Z+1)/2) ? kz : (kz-GRID_SIZE_Z);
        const real scaleX = (useGridScale ? (real) (2*M_PI*mx/(real) GRID_SIZE_X) : (real) (2*M_PI*mx));
        const real scaleY = (useGridScale ? (real) (2*M_PI*my/(real) GRID_SIZE_Y) : (real) (2*M_PI*my));
        const real scaleZ = (useGridScale ? (real) (2*M_PI*mz/(real) GRID_SIZE_Z) : (real) (2*M_PI*mz));
        real2 factor = complexMul(complexMul(complexIkmPowerSigned(scaleX, derivX, oddSign),
                                             complexIkmPowerSigned(scaleY, derivY, oddSign)),
                                  complexIkmPowerSigned(scaleZ, derivZ, oddSign));
        pmeGrid[index] = complexMul(pmeGrid[index], factor);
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
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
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

KERNEL void copyFirst10PhiComponentsToExtrapolatedPhi(GLOBAL const real* RESTRICT phi, GLOBAL real* RESTRICT extrapolatedPhi, int order) {
    for (int index = GLOBAL_ID; index < 10*NUM_ATOMS; index += GLOBAL_SIZE)
        extrapolatedPhi[order*10*NUM_ATOMS + index] = phi[index];
}

KERNEL void interpolateRealGridToPhiComponent(
        GLOBAL const real* RESTRICT pmeGrid, GLOBAL real* RESTRICT phi, int component,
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
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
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
                    value += txy*theta3[iz]*pmeGrid[gridIndex];
                }
            }
        }
        phi[m+NUM_ATOMS*component] = value;
    }
}

KERNEL void interpolateGridToCphiComponent(
        GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT cphi, int component,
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
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta1, w, espSpreadCoeffs);

        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
        computeEspValues(theta2, w, espSpreadCoeffs);

        w = pos.z*recipBoxVecZ.z;
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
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
        cphi[10*m+component] = value;
    }
}

KERNEL void computeFixedFieldFromPhiFourier(
        GLOBAL const real* RESTRICT phi, GLOBAL mm_long* RESTRICT fieldBuffers, GLOBAL mm_long* RESTRICT fieldPolarBuffers,
        GLOBAL const real* RESTRICT labDipole, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
#if defined(AMOEBA_ESP_UNITCELL_DERIVS) && !defined(AMOEBA_ESP_GRID_TARGET_DERIVS)
        fracToCart[0][0] = recipBoxVecX.x;
        fracToCart[1][0] = recipBoxVecY.x;
        fracToCart[2][0] = recipBoxVecZ.x;
        fracToCart[0][1] = recipBoxVecX.y;
        fracToCart[1][1] = recipBoxVecY.y;
        fracToCart[2][1] = recipBoxVecZ.y;
        fracToCart[0][2] = recipBoxVecX.z;
        fracToCart[1][2] = recipBoxVecY.z;
        fracToCart[2][2] = recipBoxVecZ.z;
#else
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
#endif
    }
    SYNC_THREADS;
    const real dipoleScale =
#ifdef AMOEBA_ESP_SKIP_SELF
            (real) 0;
#else
            (real) ESP_SELF_DIPOLE_FIELD_SCALE;
#endif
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
        fieldPolarBuffers[m] = fieldx;
        fieldPolarBuffers[m+PADDED_NUM_ATOMS] = fieldy;
        fieldPolarBuffers[m+2*PADDED_NUM_ATOMS] = fieldz;
    }
}
#endif

KERNEL void computeFixedPotentialFromGrid(
#ifdef HIPPO
        GLOBAL const real* RESTRICT pmeGrid,
#else
        GLOBAL const real2* RESTRICT pmeGrid,
#endif
        GLOBAL real* RESTRICT phi, GLOBAL mm_long* RESTRICT fieldBuffers,
#ifndef HIPPO
        GLOBAL mm_long* RESTRICT fieldPolarBuffers,
#endif
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT labDipole, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#ifdef USE_ESP
        , GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs,
        GLOBAL const real* RESTRICT espSpreadDer2Coeffs, GLOBAL const real* RESTRICT espSpreadDer3Coeffs
#endif
        ) {
#if !defined(USE_ESP) || defined(AMOEBA_ESP_BSPLINE_BASIS)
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
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && !defined(AMOEBA_ESP_GRID_CONTRACTION_DERIVS)
        fracToCart[0][0] = recipBoxVecX.x;
        fracToCart[1][0] = recipBoxVecY.x;
        fracToCart[2][0] = recipBoxVecZ.x;
        fracToCart[0][1] = recipBoxVecX.y;
        fracToCart[1][1] = recipBoxVecY.y;
        fracToCart[2][1] = recipBoxVecZ.y;
        fracToCart[0][2] = recipBoxVecX.z;
        fracToCart[1][2] = recipBoxVecY.z;
        fracToCart[2][2] = recipBoxVecZ.z;
#else
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
#endif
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
#ifdef USE_ESP
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
#else
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
#ifdef AMOEBA_ESP_BSPLINE_BASIS
        computeHybridBsplinePoint(theta1, w, array);
#else
        computeEspPoint(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_TARGET)
        scaleEspDerivatives(theta1, (real) GRID_SIZE_X);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_RELATIVE)
        scaleEspHigherDerivatives(theta1, (real) GRID_SIZE_X);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D2)
        scaleEspSecondDerivatives(theta1, (real) GRID_SIZE_X);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D3)
        scaleEspThirdDerivatives(theta1, (real) GRID_SIZE_X);
#endif
#endif
#else
        computeBSplinePoint(theta1, w, array);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
#ifdef AMOEBA_ESP_BSPLINE_BASIS
        computeHybridBsplinePoint(theta2, w, array);
#else
        computeEspPoint(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_TARGET)
        scaleEspDerivatives(theta2, (real) GRID_SIZE_Y);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_RELATIVE)
        scaleEspHigherDerivatives(theta2, (real) GRID_SIZE_Y);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D2)
        scaleEspSecondDerivatives(theta2, (real) GRID_SIZE_Y);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D3)
        scaleEspThirdDerivatives(theta2, (real) GRID_SIZE_Y);
#endif
#endif
#else
        computeBSplinePoint(theta2, w, array);
#endif
        w = pos.z*recipBoxVecZ.z;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
#ifdef AMOEBA_ESP_BSPLINE_BASIS
        computeHybridBsplinePoint(theta3, w, array);
#else
        computeEspPoint(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_TARGET)
        scaleEspDerivatives(theta3, (real) GRID_SIZE_Z);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_RELATIVE)
        scaleEspHigherDerivatives(theta3, (real) GRID_SIZE_Z);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D2)
        scaleEspSecondDerivatives(theta3, (real) GRID_SIZE_Z);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D3)
        scaleEspThirdDerivatives(theta3, (real) GRID_SIZE_Z);
#endif
#endif
#else
        computeBSplinePoint(theta3, w, array);
#endif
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
#ifdef USE_ESP
            real4 v = theta1[
#ifdef AMOEBA_ESP_GATHER_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
#ifdef AMOEBA_ESP_GATHER_FLIP_X
            v.y = -v.y;
            v.w = -v.w;
#endif
#else
            real4 v = theta1[ix];
#endif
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
#ifdef HIPPO
                    real tq = pmeGrid[gridIndex];
#else
                    real tq = pmeGrid[gridIndex].x;
#endif
#ifdef USE_ESP
                    real4 tadd = theta3[
#ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Z
                    tadd.y = -tadd.y;
                    tadd.w = -tadd.w;
#endif
#else
                    real4 tadd = theta3[iz];
#endif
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
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && defined(AMOEBA_ESP_UNITCELL_PHI_D2)
        scaleEspPhiSecondDerivatives(tuv200, tuv020, tuv002, tuv110, tuv101, tuv011);
#endif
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
        #ifdef USE_ESP
        real dipoleScale =
#ifdef AMOEBA_ESP_SKIP_SELF
                (real) 0;
#else
                (real) ESP_SELF_DIPOLE_FIELD_SCALE;
#endif
        #else
        real dipoleScale = (4/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI;
        #endif
        mm_long fieldx = realToFixedPoint(dipoleScale*labDipole[m*3]-tuv100*fracToCart[0][0]-tuv010*fracToCart[0][1]-tuv001*fracToCart[0][2]);
        mm_long fieldy = realToFixedPoint(dipoleScale*labDipole[m*3+1]-tuv100*fracToCart[1][0]-tuv010*fracToCart[1][1]-tuv001*fracToCart[1][2]);
        mm_long fieldz = realToFixedPoint(dipoleScale*labDipole[m*3+2]-tuv100*fracToCart[2][0]-tuv010*fracToCart[2][1]-tuv001*fracToCart[2][2]);
        fieldBuffers[m] = fieldx;
        fieldBuffers[m+PADDED_NUM_ATOMS] = fieldy;
        fieldBuffers[m+2*PADDED_NUM_ATOMS] = fieldz;
#ifndef HIPPO
        fieldPolarBuffers[m] = fieldx;
        fieldPolarBuffers[m+PADDED_NUM_ATOMS] = fieldy;
        fieldPolarBuffers[m+2*PADDED_NUM_ATOMS] = fieldz;
#endif
    }
}

#if defined(USE_ESP) && !defined(HIPPO)
KERNEL void computeInducedPotentialFromGridCached(GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT phid,
        GLOBAL real* RESTRICT phip, GLOBAL real* RESTRICT phidp, GLOBAL const int4* RESTRICT gridIndexCache,
        GLOBAL const real4* RESTRICT theta1Cache, GLOBAL const real4* RESTRICT theta2Cache,
        GLOBAL const real4* RESTRICT theta3Cache, int atomStart, int atomCount) {
    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        int4 grid = gridIndexCache[m];
        const int igrid1 = grid.x;
        const int igrid2 = grid.y;
        const int igrid3 = grid.z;
        const int base = m*PME_ORDER;
        real tuv100_1 = 0;
        real tuv010_1 = 0;
        real tuv001_1 = 0;
        real tuv200_1 = 0;
        real tuv020_1 = 0;
        real tuv002_1 = 0;
        real tuv110_1 = 0;
        real tuv101_1 = 0;
        real tuv011_1 = 0;
        real tuv100_2 = 0;
        real tuv010_2 = 0;
        real tuv001_2 = 0;
        real tuv200_2 = 0;
        real tuv020_2 = 0;
        real tuv002_2 = 0;
        real tuv110_2 = 0;
        real tuv101_2 = 0;
        real tuv011_2 = 0;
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
            real4 v = theta1Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
#ifdef AMOEBA_ESP_GATHER_FLIP_X
            v.y = -v.y;
            v.w = -v.w;
#endif
            real tu00_1 = 0;
            real tu01_1 = 0;
            real tu10_1 = 0;
            real tu20_1 = 0;
            real tu11_1 = 0;
            real tu02_1 = 0;
            real tu00_2 = 0;
            real tu01_2 = 0;
            real tu10_2 = 0;
            real tu20_2 = 0;
            real tu11_2 = 0;
            real tu02_2 = 0;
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
                real4 u = theta2Cache[base+iy];
                real t0_1 = 0;
                real t1_1 = 0;
                real t2_1 = 0;
                real t0_2 = 0;
                real t1_2 = 0;
                real t2_2 = 0;
                real t3 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real4 tadd = theta3Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Z
                    tadd.y = -tadd.y;
                    tadd.w = -tadd.w;
#endif
                    real2 tq = pmeGrid[gridIndex];
                    t0_1 += tq.x*tadd.x;
                    t1_1 += tq.x*tadd.y;
                    t2_1 += tq.x*tadd.z;
                    t0_2 += tq.y*tadd.x;
                    t1_2 += tq.y*tadd.y;
                    t2_2 += tq.y*tadd.z;
                    t3 += (tq.x+tq.y)*tadd.w;
                }
                tu00_1 += u.x*t0_1;
                tu10_1 += u.y*t0_1;
                tu01_1 += u.x*t1_1;
                tu20_1 += u.z*t0_1;
                tu11_1 += u.y*t1_1;
                tu02_1 += u.x*t2_1;
                tu00_2 += u.x*t0_2;
                tu10_2 += u.y*t0_2;
                tu01_2 += u.x*t1_2;
                tu20_2 += u.z*t0_2;
                tu11_2 += u.y*t1_2;
                tu02_2 += u.x*t2_2;
                real t0 = t0_1 + t0_2;
                real t1 = t1_1 + t1_2;
                real t2 = t2_1 + t2_2;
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
            tuv100_1 += v.y*tu00_1;
            tuv010_1 += v.x*tu10_1;
            tuv001_1 += v.x*tu01_1;
            tuv200_1 += v.z*tu00_1;
            tuv020_1 += v.x*tu20_1;
            tuv002_1 += v.x*tu02_1;
            tuv110_1 += v.y*tu10_1;
            tuv101_1 += v.y*tu01_1;
            tuv011_1 += v.x*tu11_1;
            tuv100_2 += v.y*tu00_2;
            tuv010_2 += v.x*tu10_2;
            tuv001_2 += v.x*tu01_2;
            tuv200_2 += v.z*tu00_2;
            tuv020_2 += v.x*tu20_2;
            tuv002_2 += v.x*tu02_2;
            tuv110_2 += v.y*tu10_2;
            tuv101_2 += v.y*tu01_2;
            tuv011_2 += v.x*tu11_2;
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
        phid[m] = 0;
        phid[m+NUM_ATOMS] = tuv100_1;
        phid[m+NUM_ATOMS*2] = tuv010_1;
        phid[m+NUM_ATOMS*3] = tuv001_1;
        phid[m+NUM_ATOMS*4] = tuv200_1;
        phid[m+NUM_ATOMS*5] = tuv020_1;
        phid[m+NUM_ATOMS*6] = tuv002_1;
        phid[m+NUM_ATOMS*7] = tuv110_1;
        phid[m+NUM_ATOMS*8] = tuv101_1;
        phid[m+NUM_ATOMS*9] = tuv011_1;

        phip[m] = 0;
        phip[m+NUM_ATOMS] = tuv100_2;
        phip[m+NUM_ATOMS*2] = tuv010_2;
        phip[m+NUM_ATOMS*3] = tuv001_2;
        phip[m+NUM_ATOMS*4] = tuv200_2;
        phip[m+NUM_ATOMS*5] = tuv020_2;
        phip[m+NUM_ATOMS*6] = tuv002_2;
        phip[m+NUM_ATOMS*7] = tuv110_2;
        phip[m+NUM_ATOMS*8] = tuv101_2;
        phip[m+NUM_ATOMS*9] = tuv011_2;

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
    }
}

KERNEL void computeInducedFieldFromGridCached(GLOBAL const real2* RESTRICT pmeGrid,
        GLOBAL mm_long* RESTRICT inducedField, GLOBAL mm_long* RESTRICT inducedFieldPolar,
        GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT inducedDipolePolar,
        GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL const real4* RESTRICT theta1Cache,
        GLOBAL const real4* RESTRICT theta2Cache, GLOBAL const real4* RESTRICT theta3Cache,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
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
    const real selfDipoleScale =
#ifdef AMOEBA_ESP_SKIP_SELF
            (real) 0;
#else
            (real) ESP_SELF_DIPOLE_FIELD_SCALE;
#endif
    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        int4 grid = gridIndexCache[m];
        const int igrid1 = grid.x;
        const int igrid2 = grid.y;
        const int igrid3 = grid.z;
        const int base = m*PME_ORDER;
        real tuv100_1 = 0;
        real tuv010_1 = 0;
        real tuv001_1 = 0;
        real tuv100_2 = 0;
        real tuv010_2 = 0;
        real tuv001_2 = 0;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real4 v = theta1Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
#ifdef AMOEBA_ESP_GATHER_FLIP_X
            v.y = -v.y;
            v.w = -v.w;
#endif
            real tu00_1 = 0;
            real tu10_1 = 0;
            real tu01_1 = 0;
            real tu00_2 = 0;
            real tu10_2 = 0;
            real tu01_2 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real4 u = theta2Cache[base+iy];
                real t0_1 = 0;
                real t1_1 = 0;
                real t0_2 = 0;
                real t1_2 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real4 tadd = theta3Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Z
                    tadd.y = -tadd.y;
                    tadd.w = -tadd.w;
#endif
                    real2 tq = pmeGrid[gridIndex];
                    t0_1 += tq.x*tadd.x;
                    t1_1 += tq.x*tadd.y;
                    t0_2 += tq.y*tadd.x;
                    t1_2 += tq.y*tadd.y;
                }
                tu00_1 += u.x*t0_1;
                tu10_1 += u.y*t0_1;
                tu01_1 += u.x*t1_1;
                tu00_2 += u.x*t0_2;
                tu10_2 += u.y*t0_2;
                tu01_2 += u.x*t1_2;
            }
            tuv100_1 += v.y*tu00_1;
            tuv010_1 += v.x*tu10_1;
            tuv001_1 += v.x*tu01_1;
            tuv100_2 += v.y*tu00_2;
            tuv010_2 += v.x*tu10_2;
            tuv001_2 += v.x*tu01_2;
        }
        inducedField[m] -= realToFixedPoint(tuv100_1*fracToCart[0][0] + tuv010_1*fracToCart[0][1] + tuv001_1*fracToCart[0][2] - selfDipoleScale*inducedDipole[3*m]);
        inducedField[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_1*fracToCart[1][0] + tuv010_1*fracToCart[1][1] + tuv001_1*fracToCart[1][2] - selfDipoleScale*inducedDipole[3*m+1]);
        inducedField[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_1*fracToCart[2][0] + tuv010_1*fracToCart[2][1] + tuv001_1*fracToCart[2][2] - selfDipoleScale*inducedDipole[3*m+2]);
        inducedFieldPolar[m] -= realToFixedPoint(tuv100_2*fracToCart[0][0] + tuv010_2*fracToCart[0][1] + tuv001_2*fracToCart[0][2] - selfDipoleScale*inducedDipolePolar[3*m]);
        inducedFieldPolar[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_2*fracToCart[1][0] + tuv010_2*fracToCart[1][1] + tuv001_2*fracToCart[1][2] - selfDipoleScale*inducedDipolePolar[3*m+1]);
        inducedFieldPolar[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_2*fracToCart[2][0] + tuv010_2*fracToCart[2][1] + tuv001_2*fracToCart[2][2] - selfDipoleScale*inducedDipolePolar[3*m+2]);
    }
}

KERNEL void computeInducedFieldFromGridCachedGromacs(GLOBAL const real2* RESTRICT pmeGrid,
        GLOBAL mm_long* RESTRICT inducedField, GLOBAL mm_long* RESTRICT inducedFieldPolar,
        GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT inducedDipolePolar,
        GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL const real4* RESTRICT theta1Cache,
        GLOBAL const real4* RESTRICT theta2Cache, GLOBAL const real4* RESTRICT theta3Cache,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
    LOCAL real fracToCart[3][3];
    LOCAL real partial[AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK][PME_ORDER][6];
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

    const int atomSlot = LOCAL_ID/PME_ORDER;
    const int zlane = LOCAL_ID - atomSlot*PME_ORDER;
    const int atomEnd = atomStart+atomCount;
    SYNC_THREADS;

    // The launch is capped at the context's thread block count, so each block loops over atom batches.
    const int numAtomBatches = (atomCount+AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK-1)/AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomStart + atomBatch*AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK + atomSlot;
        real p100_1 = 0;
        real p010_1 = 0;
        real p001_1 = 0;
        real p100_2 = 0;
        real p010_2 = 0;
        real p001_2 = 0;

        if (m < atomEnd) {
            int4 grid = gridIndexCache[m];
            const int igrid1 = grid.x;
            const int igrid2 = grid.y;
            const int igrid3 = grid.z;
            const int base = m*PME_ORDER;
            int k = igrid3+zlane;
            k -= (k >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            real4 tadd = theta3Cache[base+
    #ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                PME_ORDER-1-zlane
    #else
                zlane
    #endif
            ];
    #ifdef AMOEBA_ESP_GATHER_FLIP_Z
            tadd.y = -tadd.y;
            tadd.w = -tadd.w;
    #endif
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int i = igrid1+ix;
                i -= (i >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                real4 v = theta1Cache[base+
    #ifdef AMOEBA_ESP_GATHER_REVERSE_X
                    PME_ORDER-1-ix
    #else
                    ix
    #endif
                ];
    #ifdef AMOEBA_ESP_GATHER_FLIP_X
                v.y = -v.y;
                v.w = -v.w;
    #endif
                for (int iy = 0; iy < PME_ORDER; iy++) {
                    int j = igrid2+iy;
                    j -= (j >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    const int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real4 u = theta2Cache[base+iy];
                    real2 tq = pmeGrid[gridIndex];
                    const real ux_tz0 = u.x*tadd.x;
                    const real uy_tz0 = u.y*tadd.x;
                    const real ux_tz1 = u.x*tadd.y;
                    p100_1 += v.y*ux_tz0*tq.x;
                    p010_1 += v.x*uy_tz0*tq.x;
                    p001_1 += v.x*ux_tz1*tq.x;
                    p100_2 += v.y*ux_tz0*tq.y;
                    p010_2 += v.x*uy_tz0*tq.y;
                    p001_2 += v.x*ux_tz1*tq.y;
                }
            }
        }
        partial[atomSlot][zlane][0] = p100_1;
        partial[atomSlot][zlane][1] = p010_1;
        partial[atomSlot][zlane][2] = p001_1;
        partial[atomSlot][zlane][3] = p100_2;
        partial[atomSlot][zlane][4] = p010_2;
        partial[atomSlot][zlane][5] = p001_2;
        SYNC_THREADS;

        if (zlane == 0 && m < atomEnd) {
            real tuv100_1 = 0;
            real tuv010_1 = 0;
            real tuv001_1 = 0;
            real tuv100_2 = 0;
            real tuv010_2 = 0;
            real tuv001_2 = 0;
            for (int iz = 0; iz < PME_ORDER; iz++) {
                tuv100_1 += partial[atomSlot][iz][0];
                tuv010_1 += partial[atomSlot][iz][1];
                tuv001_1 += partial[atomSlot][iz][2];
                tuv100_2 += partial[atomSlot][iz][3];
                tuv010_2 += partial[atomSlot][iz][4];
                tuv001_2 += partial[atomSlot][iz][5];
            }
            const real selfDipoleScale =
    #ifdef AMOEBA_ESP_SKIP_SELF
                    (real) 0;
    #else
                    (real) ESP_SELF_DIPOLE_FIELD_SCALE;
    #endif
            inducedField[m] -= realToFixedPoint(tuv100_1*fracToCart[0][0] + tuv010_1*fracToCart[0][1] + tuv001_1*fracToCart[0][2] - selfDipoleScale*inducedDipole[3*m]);
            inducedField[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_1*fracToCart[1][0] + tuv010_1*fracToCart[1][1] + tuv001_1*fracToCart[1][2] - selfDipoleScale*inducedDipole[3*m+1]);
            inducedField[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_1*fracToCart[2][0] + tuv010_1*fracToCart[2][1] + tuv001_1*fracToCart[2][2] - selfDipoleScale*inducedDipole[3*m+2]);
            inducedFieldPolar[m] -= realToFixedPoint(tuv100_2*fracToCart[0][0] + tuv010_2*fracToCart[0][1] + tuv001_2*fracToCart[0][2] - selfDipoleScale*inducedDipolePolar[3*m]);
            inducedFieldPolar[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_2*fracToCart[1][0] + tuv010_2*fracToCart[1][1] + tuv001_2*fracToCart[1][2] - selfDipoleScale*inducedDipolePolar[3*m+1]);
            inducedFieldPolar[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_2*fracToCart[2][0] + tuv010_2*fracToCart[2][1] + tuv001_2*fracToCart[2][2] - selfDipoleScale*inducedDipolePolar[3*m+2]);
        }
        SYNC_THREADS;
    }
}
#endif

KERNEL void computeInducedPotentialFromGrid(
#ifdef HIPPO
        GLOBAL const real* RESTRICT pmeGrid, GLOBAL real* RESTRICT extrapolatedPhi, int order,
#else
        GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT phid, GLOBAL real* RESTRICT phip,
#endif
        GLOBAL real* RESTRICT phidp, GLOBAL const real4* RESTRICT posq,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, real4 recipBoxVecX,
        real4 recipBoxVecY, real4 recipBoxVecZ
#ifdef USE_ESP
        , GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs,
        GLOBAL const real* RESTRICT espSpreadDer2Coeffs, GLOBAL const real* RESTRICT espSpreadDer3Coeffs
#endif
        , int atomStart, int atomCount
        ) {
#ifndef USE_ESP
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

        // Since we need the full set of thetas, it's faster to compute them here than load them
        // from global memory.

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
#ifdef USE_ESP
        int ifr = computeEspGridIndex(w, GRID_SIZE_X);
        int igrid1 = ifr-ESP_STENCIL_SHIFT;
#else
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
        computeEspPoint(theta1, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_TARGET)
        scaleEspDerivatives(theta1, (real) GRID_SIZE_X);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_RELATIVE)
        scaleEspHigherDerivatives(theta1, (real) GRID_SIZE_X);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D2)
        scaleEspSecondDerivatives(theta1, (real) GRID_SIZE_X);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D3)
        scaleEspThirdDerivatives(theta1, (real) GRID_SIZE_X);
#endif
#else
        computeBSplinePoint(theta1, w, array);
#endif
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Y);
        int igrid2 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
        computeEspPoint(theta2, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_TARGET)
        scaleEspDerivatives(theta2, (real) GRID_SIZE_Y);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_RELATIVE)
        scaleEspHigherDerivatives(theta2, (real) GRID_SIZE_Y);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D2)
        scaleEspSecondDerivatives(theta2, (real) GRID_SIZE_Y);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D3)
        scaleEspThirdDerivatives(theta2, (real) GRID_SIZE_Y);
#endif
#else
        computeBSplinePoint(theta2, w, array);
#endif
        w = pos.z*recipBoxVecZ.z;
#ifdef USE_ESP
        ifr = computeEspGridIndex(w, GRID_SIZE_Z);
        int igrid3 = ifr-ESP_STENCIL_SHIFT;
#else
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
#endif
#ifdef USE_ESP
        computeEspPoint(theta3, w, espSpreadCoeffs, espSpreadDerCoeffs, espSpreadDer2Coeffs, espSpreadDer3Coeffs);
#if defined(AMOEBA_ESP_UNITCELL_THETA_TARGET)
        scaleEspDerivatives(theta3, (real) GRID_SIZE_Z);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_RELATIVE)
        scaleEspHigherDerivatives(theta3, (real) GRID_SIZE_Z);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D2)
        scaleEspSecondDerivatives(theta3, (real) GRID_SIZE_Z);
#elif defined(AMOEBA_ESP_UNITCELL_THETA_TARGET_D3)
        scaleEspThirdDerivatives(theta3, (real) GRID_SIZE_Z);
#endif
#else
        computeBSplinePoint(theta3, w, array);
#endif
        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);

        // Compute the potential from this grid point.

#ifndef HIPPO
        real tuv100_1 = 0;
        real tuv010_1 = 0;
        real tuv001_1 = 0;
        real tuv200_1 = 0;
        real tuv020_1 = 0;
        real tuv002_1 = 0;
        real tuv110_1 = 0;
        real tuv101_1 = 0;
        real tuv011_1 = 0;
        real tuv100_2 = 0;
        real tuv010_2 = 0;
        real tuv001_2 = 0;
        real tuv200_2 = 0;
        real tuv020_2 = 0;
        real tuv002_2 = 0;
        real tuv110_2 = 0;
        real tuv101_2 = 0;
        real tuv011_2 = 0;
#endif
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
#ifdef USE_ESP
            real4 v = theta1[
#ifdef AMOEBA_ESP_GATHER_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
#ifdef AMOEBA_ESP_GATHER_FLIP_X
            v.y = -v.y;
            v.w = -v.w;
#endif
#else
            real4 v = theta1[ix];
#endif
#ifndef HIPPO
            real tu00_1 = 0;
            real tu01_1 = 0;
            real tu10_1 = 0;
            real tu20_1 = 0;
            real tu11_1 = 0;
            real tu02_1 = 0;
            real tu00_2 = 0;
            real tu01_2 = 0;
            real tu10_2 = 0;
            real tu20_2 = 0;
            real tu11_2 = 0;
            real tu02_2 = 0;
#endif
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
#ifdef HIPPO
                real t0 = 0;
                real t1 = 0;
                real t2 = 0;
#else
                real t0_1 = 0;
                real t1_1 = 0;
                real t2_1 = 0;
                real t0_2 = 0;
                real t1_2 = 0;
                real t2_2 = 0;
#endif
                real t3 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
#ifdef USE_ESP
                    real4 tadd = theta3[
#ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Z
                    tadd.y = -tadd.y;
                    tadd.w = -tadd.w;
#endif
#else
                    real4 tadd = theta3[iz];
#endif
#ifdef HIPPO
                    real tq = pmeGrid[gridIndex];
                    t0 += tq*tadd.x;
                    t1 += tq*tadd.y;
                    t2 += tq*tadd.z;
                    t3 += tq*tadd.w;
#else
                    real2 tq = pmeGrid[gridIndex];
                    t0_1 += tq.x*tadd.x;
                    t1_1 += tq.x*tadd.y;
                    t2_1 += tq.x*tadd.z;
                    t0_2 += tq.y*tadd.x;
                    t1_2 += tq.y*tadd.y;
                    t2_2 += tq.y*tadd.z;
                    t3 += (tq.x+tq.y)*tadd.w;
#endif
                }
#ifndef HIPPO
                tu00_1 += u.x*t0_1;
                tu10_1 += u.y*t0_1;
                tu01_1 += u.x*t1_1;
                tu20_1 += u.z*t0_1;
                tu11_1 += u.y*t1_1;
                tu02_1 += u.x*t2_1;
                tu00_2 += u.x*t0_2;
                tu10_2 += u.y*t0_2;
                tu01_2 += u.x*t1_2;
                tu20_2 += u.z*t0_2;
                tu11_2 += u.y*t1_2;
                tu02_2 += u.x*t2_2;
                real t0 = t0_1 + t0_2;
                real t1 = t1_1 + t1_2;
                real t2 = t2_1 + t2_2;
#endif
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
#ifndef HIPPO
            tuv100_1 += v.y*tu00_1;
            tuv010_1 += v.x*tu10_1;
            tuv001_1 += v.x*tu01_1;
            tuv200_1 += v.z*tu00_1;
            tuv020_1 += v.x*tu20_1;
            tuv002_1 += v.x*tu02_1;
            tuv110_1 += v.y*tu10_1;
            tuv101_1 += v.y*tu01_1;
            tuv011_1 += v.x*tu11_1;
            tuv100_2 += v.y*tu00_2;
            tuv010_2 += v.x*tu10_2;
            tuv001_2 += v.x*tu01_2;
            tuv200_2 += v.z*tu00_2;
            tuv020_2 += v.x*tu20_2;
            tuv002_2 += v.x*tu02_2;
            tuv110_2 += v.y*tu10_2;
            tuv101_2 += v.y*tu01_2;
            tuv011_2 += v.x*tu11_2;
#endif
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
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && defined(AMOEBA_ESP_UNITCELL_PHI_D2)
        scaleEspPhiSecondDerivatives(tuv200, tuv020, tuv002, tuv110, tuv101, tuv011);
#ifndef HIPPO
        scaleEspPhiSecondDerivatives(tuv200_1, tuv020_1, tuv002_1, tuv110_1, tuv101_1, tuv011_1);
        scaleEspPhiSecondDerivatives(tuv200_2, tuv020_2, tuv002_2, tuv110_2, tuv101_2, tuv011_2);
#endif
#endif
#ifndef HIPPO
        phid[m]   = 0;
        phid[m+NUM_ATOMS] = tuv100_1;
        phid[m+NUM_ATOMS*2] = tuv010_1;
        phid[m+NUM_ATOMS*3] = tuv001_1;
        phid[m+NUM_ATOMS*4] = tuv200_1;
        phid[m+NUM_ATOMS*5] = tuv020_1;
        phid[m+NUM_ATOMS*6] = tuv002_1;
        phid[m+NUM_ATOMS*7] = tuv110_1;
        phid[m+NUM_ATOMS*8] = tuv101_1;
        phid[m+NUM_ATOMS*9] = tuv011_1;

        phip[m]   = 0;
        phip[m+NUM_ATOMS] = tuv100_2;
        phip[m+NUM_ATOMS*2] = tuv010_2;
        phip[m+NUM_ATOMS*3] = tuv001_2;
        phip[m+NUM_ATOMS*4] = tuv200_2;
        phip[m+NUM_ATOMS*5] = tuv020_2;
        phip[m+NUM_ATOMS*6] = tuv002_2;
        phip[m+NUM_ATOMS*7] = tuv110_2;
        phip[m+NUM_ATOMS*8] = tuv101_2;
        phip[m+NUM_ATOMS*9] = tuv011_2;
#endif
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
#ifdef HIPPO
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
#endif
    }
}

KERNEL void computeFixedMultipoleForceAndEnergy(GLOBAL real4* RESTRICT posq, GLOBAL mm_ulong* RESTRICT forceBuffers,
        GLOBAL mm_long* RESTRICT torqueBuffers, GLOBAL mixed* RESTRICT energyBuffer, GLOBAL const real* RESTRICT labDipole,
#ifdef HIPPO
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge, GLOBAL const real* RESTRICT labQXX,
        GLOBAL const real* RESTRICT labQXY, GLOBAL const real* RESTRICT labQXZ, GLOBAL const real* RESTRICT labQYY, GLOBAL const real* RESTRICT labQYZ,
#else
        GLOBAL const real* RESTRICT labQuadrupole,
#endif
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
#if defined(USE_ESP) && defined(AMOEBA_ESP_UNITCELL_DERIVS) && !defined(AMOEBA_ESP_GRID_CONTRACTION_DERIVS)
        fracToCart[0][0] = recipBoxVecX.x;
        fracToCart[1][0] = recipBoxVecY.x;
        fracToCart[2][0] = recipBoxVecZ.x;
        fracToCart[0][1] = recipBoxVecX.y;
        fracToCart[1][1] = recipBoxVecY.y;
        fracToCart[2][1] = recipBoxVecZ.y;
        fracToCart[0][2] = recipBoxVecX.z;
        fracToCart[1][2] = recipBoxVecY.z;
        fracToCart[2][2] = recipBoxVecZ.z;
#else
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
#endif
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
#ifdef HIPPO
        multipole[0] = coreCharge[i]+valenceCharge[i];
        multipole[4] = labQXX[i];
        multipole[5] = labQYY[i];
        multipole[7] = 2*labQXY[i];
        multipole[8] = 2*labQXZ[i];
        multipole[9] = 2*labQYZ[i];
#else
        multipole[0] = posq[i].w;
        multipole[4] = labQuadrupole[i*5];
        multipole[5] = labQuadrupole[i*5+3];
        multipole[7] = 2*labQuadrupole[i*5+1];
        multipole[8] = 2*labQuadrupole[i*5+2];
        multipole[9] = 2*labQuadrupole[i*5+4];
#endif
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
#ifdef USE_ESP
#ifndef AMOEBA_ESP_SKIP_SELF
        dipoleCphiX -= (real) ESP_SELF_DIPOLE_FIELD_SCALE*labDipole[i*3];
        dipoleCphiY -= (real) ESP_SELF_DIPOLE_FIELD_SCALE*labDipole[i*3+1];
        dipoleCphiZ -= (real) ESP_SELF_DIPOLE_FIELD_SCALE*labDipole[i*3+2];
#endif
#endif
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
#ifdef HIPPO
            const real labQxx = labQXX[i];
            const real labQyy = labQYY[i];
            const real labQxy2 = 2*labQXY[i];
            const real labQxz2 = 2*labQXZ[i];
            const real labQyz2 = 2*labQYZ[i];
#else
            const real labQxx = labQuadrupole[i*5];
            const real labQyy = labQuadrupole[i*5+3];
            const real labQxy2 = 2*labQuadrupole[i*5+1];
            const real labQxz2 = 2*labQuadrupole[i*5+2];
            const real labQyz2 = 2*labQuadrupole[i*5+4];
#endif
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
#ifdef USE_ESP
#ifndef AMOEBA_ESP_SKIP_SELF
            quadCphiXX += (real) ESP_SELF_QUAD_DIAG_FIELD_SCALE*labQxx;
            quadCphiYY += (real) ESP_SELF_QUAD_DIAG_FIELD_SCALE*labQyy;
            quadCphiZZ += (real) ESP_SELF_QUAD_DIAG_FIELD_SCALE*labQzz;
            quadCphiXY += (real) ESP_SELF_QUAD_MIXED_FIELD_SCALE*qxy;
            quadCphiXZ += (real) ESP_SELF_QUAD_MIXED_FIELD_SCALE*qxz;
            quadCphiYZ += (real) ESP_SELF_QUAD_MIXED_FIELD_SCALE*qyz;
#endif
#endif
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
#ifdef HIPPO
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge, GLOBAL const real* RESTRICT extrapolatedDipole,
        GLOBAL const real* RESTRICT extrapolatedPhi, GLOBAL const real* RESTRICT labQXX, GLOBAL const real* RESTRICT labQXY,
        GLOBAL const real* RESTRICT labQXZ, GLOBAL const real* RESTRICT labQYY, GLOBAL const real* RESTRICT labQYZ,
#else
        GLOBAL const real* RESTRICT labQuadrupole,
#endif
        GLOBAL const real* RESTRICT fracDipole, GLOBAL const real* RESTRICT fracQuadrupole, GLOBAL const real* RESTRICT inducedDipole_global,
#ifndef HIPPO
        GLOBAL const real* RESTRICT inducedDipolePolar_global,
#endif
        GLOBAL const real* RESTRICT phi,
#ifndef HIPPO
        GLOBAL const real* RESTRICT phid, GLOBAL const real* RESTRICT phip,
#endif
        GLOBAL const real* RESTRICT phidp, GLOBAL const real* RESTRICT cphi_global, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    real multipole[10];
    real cinducedDipole[3], inducedDipole[3];
    real cinducedDipolePolar[3], inducedDipolePolar[3];
    const int deriv1[] = {1, 4, 7, 8, 10, 15, 17, 13, 14, 19};
    const int deriv2[] = {2, 7, 5, 9, 13, 11, 18, 15, 19, 16};
    const int deriv3[] = {3, 8, 9, 6, 14, 16, 12, 19, 17, 18};
#ifdef HIPPO
    const real coeff[] = {EXTRAPOLATION_COEFFICIENTS_SUM};
#endif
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
#ifdef HIPPO
        multipole[0] = coreCharge[i]+valenceCharge[i];
        multipole[4] = labQXX[i];
        multipole[5] = labQYY[i];
        multipole[7] = 2*labQXY[i];
        multipole[8] = 2*labQXZ[i];
        multipole[9] = 2*labQYZ[i];
        const real scale = EPSILON_FACTOR;
#else
        multipole[0] = posq[i].w;
        multipole[4] = labQuadrupole[i*5];
        multipole[5] = labQuadrupole[i*5+3];
        multipole[7] = 2*labQuadrupole[i*5+1];
        multipole[8] = 2*labQuadrupole[i*5+2];
        multipole[9] = 2*labQuadrupole[i*5+4];
        const real scale = EPSILON_FACTOR/2;
#endif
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
#ifndef HIPPO
        cinducedDipolePolar[0] = inducedDipolePolar_global[3*i];
        cinducedDipolePolar[1] = inducedDipolePolar_global[3*i+1];
        cinducedDipolePolar[2] = inducedDipolePolar_global[3*i+2];
#endif

        // Multiply the dipoles by cartToFrac, which is just the transpose of fracToCart.

        inducedDipole[0] = cinducedDipole[0]*fracToCart[0][0] + cinducedDipole[1]*fracToCart[1][0] + cinducedDipole[2]*fracToCart[2][0];
        inducedDipole[1] = cinducedDipole[0]*fracToCart[0][1] + cinducedDipole[1]*fracToCart[1][1] + cinducedDipole[2]*fracToCart[2][1];
        inducedDipole[2] = cinducedDipole[0]*fracToCart[0][2] + cinducedDipole[1]*fracToCart[1][2] + cinducedDipole[2]*fracToCart[2][2];
#ifndef HIPPO
        inducedDipolePolar[0] = cinducedDipolePolar[0]*fracToCart[0][0] + cinducedDipolePolar[1]*fracToCart[1][0] + cinducedDipolePolar[2]*fracToCart[2][0];
        inducedDipolePolar[1] = cinducedDipolePolar[0]*fracToCart[0][1] + cinducedDipolePolar[1]*fracToCart[1][1] + cinducedDipolePolar[2]*fracToCart[2][1];
        inducedDipolePolar[2] = cinducedDipolePolar[0]*fracToCart[0][2] + cinducedDipolePolar[1]*fracToCart[1][2] + cinducedDipolePolar[2]*fracToCart[2][2];
        energy += (inducedDipole[0]+inducedDipolePolar[0])*phi[i+NUM_ATOMS];
        energy += (inducedDipole[1]+inducedDipolePolar[1])*phi[i+NUM_ATOMS*2];
        energy += (inducedDipole[2]+inducedDipolePolar[2])*phi[i+NUM_ATOMS*3];
#endif
        real3 f = make_real3(0, 0, 0);
        for (int k = 0; k < 3; k++) {
            int j1 = deriv1[k+1];
            int j2 = deriv2[k+1];
            int j3 = deriv3[k+1];
#ifdef HIPPO
#ifndef HIPPO_DEBUG_ZERO_INDUCED_PHI_FORCE
            f.x += inducedDipole[k]*phi[i+NUM_ATOMS*j1];
            f.y += inducedDipole[k]*phi[i+NUM_ATOMS*j2];
            f.z += inducedDipole[k]*phi[i+NUM_ATOMS*j3];
#endif
#else
            f.x += (inducedDipole[k]+inducedDipolePolar[k])*phi[i+NUM_ATOMS*j1];
            f.y += (inducedDipole[k]+inducedDipolePolar[k])*phi[i+NUM_ATOMS*j2];
            f.z += (inducedDipole[k]+inducedDipolePolar[k])*phi[i+NUM_ATOMS*j3];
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

#ifdef HIPPO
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
#endif
        f = make_real3(scale*(f.x*fracToCart[0][0] + f.y*fracToCart[0][1] + f.z*fracToCart[0][2]),
                       scale*(f.x*fracToCart[1][0] + f.y*fracToCart[1][1] + f.z*fracToCart[1][2]),
                       scale*(f.x*fracToCart[2][0] + f.y*fracToCart[2][1] + f.z*fracToCart[2][2]));
        forceBuffers[i] -= (mm_ulong) realToFixedPoint(f.x);
        forceBuffers[i+PADDED_NUM_ATOMS] -= (mm_ulong) realToFixedPoint(f.y);
        forceBuffers[i+PADDED_NUM_ATOMS*2] -= (mm_ulong) realToFixedPoint(f.z);
    }
#ifndef HIPPO
    energyBuffer[GLOBAL_ID] += 0.25f*EPSILON_FACTOR*energy;
#endif
}

#ifdef HIPPO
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
#ifdef USE_ESP
#ifdef AMOEBA_ESP_SKIP_SELF
            (real) 0;
#else
            (real) ESP_SELF_DIPOLE_FIELD_SCALE;
#endif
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
#ifdef USE_ESP
    const real torqueScale =
#ifdef AMOEBA_ESP_SKIP_SELF
            (real) 0;
#else
            (real) EPSILON_FACTOR*(real) ESP_SELF_DIPOLE_FIELD_SCALE;
#endif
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
#ifdef USE_ESP
#ifndef AMOEBA_ESP_SKIP_SELF
    energyBuffer[GLOBAL_ID] += (mixed) EPSILON_FACTOR*((real) (-ESP_SELF_CHARGE_SCALE)*cii +
                                                       (real) ESP_SELF_DIPOLE_ENERGY_SCALE*dii +
                                                       (real) ESP_SELF_QUAD_DIAG_ENERGY_SCALE*qiiDiag +
                                                       (real) ESP_SELF_QUAD_MIXED_ENERGY_SCALE*qiiMixed);
#endif
#else
    real term = 2*EWALD_ALPHA*EWALD_ALPHA;
    real fterm = -EPSILON_FACTOR*EWALD_ALPHA/SQRT_PI;
    energyBuffer[GLOBAL_ID] += fterm*(cii + term*(dii/3+2*term*qii/5));
#endif
    energyBuffer[GLOBAL_ID] += alpha3*alpha3*c6ii/12;
}
#else
KERNEL void recordInducedFieldDipoles(GLOBAL const real* RESTRICT phid, GLOBAL real* const RESTRICT phip, GLOBAL mm_long* RESTRICT inducedField,
        GLOBAL mm_long* RESTRICT inducedFieldPolar, GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT inducedDipolePolar,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ
#ifdef EXTRAPOLATED_POLARIZATION
        , GLOBAL mm_ulong* RESTRICT fieldGradient, GLOBAL mm_ulong* RESTRICT fieldGradientPolar
#endif
        , int atomStart, int atomCount
        ) {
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
#ifdef USE_ESP
#ifdef AMOEBA_ESP_SKIP_SELF
            (real) 0;
#else
            (real) ESP_SELF_DIPOLE_FIELD_SCALE;
#endif
#else
            (4/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI;
#endif
    const int atomEnd = atomStart+atomCount;
    for (int i = atomStart+GLOBAL_ID; i < atomEnd; i += GLOBAL_SIZE) {
        inducedField[i] -= realToFixedPoint(phid[i+NUM_ATOMS]*fracToCart[0][0] + phid[i+NUM_ATOMS*2]*fracToCart[0][1] + phid[i+NUM_ATOMS*3]*fracToCart[0][2] - selfDipoleScale*inducedDipole[3*i]);
        inducedField[i+PADDED_NUM_ATOMS] -= realToFixedPoint(phid[i+NUM_ATOMS]*fracToCart[1][0] + phid[i+NUM_ATOMS*2]*fracToCart[1][1] + phid[i+NUM_ATOMS*3]*fracToCart[1][2] - selfDipoleScale*inducedDipole[3*i+1]);
        inducedField[i+PADDED_NUM_ATOMS*2] -= realToFixedPoint(phid[i+NUM_ATOMS]*fracToCart[2][0] + phid[i+NUM_ATOMS*2]*fracToCart[2][1] + phid[i+NUM_ATOMS*3]*fracToCart[2][2] - selfDipoleScale*inducedDipole[3*i+2]);
        inducedFieldPolar[i] -= realToFixedPoint(phip[i+NUM_ATOMS]*fracToCart[0][0] + phip[i+NUM_ATOMS*2]*fracToCart[0][1] + phip[i+NUM_ATOMS*3]*fracToCart[0][2] - selfDipoleScale*inducedDipolePolar[3*i]);
        inducedFieldPolar[i+PADDED_NUM_ATOMS] -= realToFixedPoint(phip[i+NUM_ATOMS]*fracToCart[1][0] + phip[i+NUM_ATOMS*2]*fracToCart[1][1] + phip[i+NUM_ATOMS*3]*fracToCart[1][2] - selfDipoleScale*inducedDipolePolar[3*i+1]);
        inducedFieldPolar[i+PADDED_NUM_ATOMS*2] -= realToFixedPoint(phip[i+NUM_ATOMS]*fracToCart[2][0] + phip[i+NUM_ATOMS*2]*fracToCart[2][1] + phip[i+NUM_ATOMS*3]*fracToCart[2][2] - selfDipoleScale*inducedDipolePolar[3*i+2]);
#ifdef EXTRAPOLATED_POLARIZATION
        // Compute and store the field gradients for later use.

        real EmatD[3][3] = {
            {phid[i+NUM_ATOMS*4], phid[i+NUM_ATOMS*7], phid[i+NUM_ATOMS*8]},
            {phid[i+NUM_ATOMS*7], phid[i+NUM_ATOMS*5], phid[i+NUM_ATOMS*9]},
            {phid[i+NUM_ATOMS*8], phid[i+NUM_ATOMS*9], phid[i+NUM_ATOMS*6]}
        };
        real Exx = 0, Eyy = 0, Ezz = 0, Exy = 0, Exz = 0, Eyz = 0;
        for (int k = 0; k < 3; ++k) {
            for (int l = 0; l < 3; ++l) {
                Exx += fracToCart[0][k] * EmatD[k][l] * fracToCart[0][l];
                Eyy += fracToCart[1][k] * EmatD[k][l] * fracToCart[1][l];
                Ezz += fracToCart[2][k] * EmatD[k][l] * fracToCart[2][l];
                Exy += fracToCart[0][k] * EmatD[k][l] * fracToCart[1][l];
                Exz += fracToCart[0][k] * EmatD[k][l] * fracToCart[2][l];
                Eyz += fracToCart[1][k] * EmatD[k][l] * fracToCart[2][l];
            }
        }
        ATOMIC_ADD(&fieldGradient[6*i+0], (mm_ulong) realToFixedPoint(-Exx));
        ATOMIC_ADD(&fieldGradient[6*i+1], (mm_ulong) realToFixedPoint(-Eyy));
        ATOMIC_ADD(&fieldGradient[6*i+2], (mm_ulong) realToFixedPoint(-Ezz));
        ATOMIC_ADD(&fieldGradient[6*i+3], (mm_ulong) realToFixedPoint(-Exy));
        ATOMIC_ADD(&fieldGradient[6*i+4], (mm_ulong) realToFixedPoint(-Exz));
        ATOMIC_ADD(&fieldGradient[6*i+5], (mm_ulong) realToFixedPoint(-Eyz));

        real EmatP[3][3] = {
            {phip[i+NUM_ATOMS*4], phip[i+NUM_ATOMS*7], phip[i+NUM_ATOMS*8]},
            {phip[i+NUM_ATOMS*7], phip[i+NUM_ATOMS*5], phip[i+NUM_ATOMS*9]},
            {phip[i+NUM_ATOMS*8], phip[i+NUM_ATOMS*9], phip[i+NUM_ATOMS*6]}
        };
        Exx = 0; Eyy = 0; Ezz = 0; Exy = 0; Exz = 0; Eyz = 0;
        for (int k = 0; k < 3; ++k) {
            for (int l = 0; l < 3; ++l) {
                Exx += fracToCart[0][k] * EmatP[k][l] * fracToCart[0][l];
                Eyy += fracToCart[1][k] * EmatP[k][l] * fracToCart[1][l];
                Ezz += fracToCart[2][k] * EmatP[k][l] * fracToCart[2][l];
                Exy += fracToCart[0][k] * EmatP[k][l] * fracToCart[1][l];
                Exz += fracToCart[0][k] * EmatP[k][l] * fracToCart[2][l];
                Eyz += fracToCart[1][k] * EmatP[k][l] * fracToCart[2][l];
            }
        }
        ATOMIC_ADD(&fieldGradientPolar[6*i+0], (mm_ulong) realToFixedPoint(-Exx));
        ATOMIC_ADD(&fieldGradientPolar[6*i+1], (mm_ulong) realToFixedPoint(-Eyy));
        ATOMIC_ADD(&fieldGradientPolar[6*i+2], (mm_ulong) realToFixedPoint(-Ezz));
        ATOMIC_ADD(&fieldGradientPolar[6*i+3], (mm_ulong) realToFixedPoint(-Exy));
        ATOMIC_ADD(&fieldGradientPolar[6*i+4], (mm_ulong) realToFixedPoint(-Exz));
        ATOMIC_ADD(&fieldGradientPolar[6*i+5], (mm_ulong) realToFixedPoint(-Eyz));
#endif
    }
}
#endif

#ifndef HIPPO
// AMOEBA ESP self-energy + torque finalization on GPU. Replaces the host-side
// loop at AmoebaCommonKernels.cpp:5692-5802 which was 63% of total wall-clock
// at 100k atoms because it downloaded labDipoles/induced/labQuadrupoles, ran a
// single-threaded loop, and uploaded the resulting torque + energy.
KERNEL void applyAmoebaEspSelfEnergyAndTorque(
        int numMultipoles,
        GLOBAL const real* RESTRICT labDipoles,
        GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const real* RESTRICT inducedDipolePolar,
        GLOBAL const real* RESTRICT labQuadrupoles,
        GLOBAL mm_long* RESTRICT torqueBuffers,
        GLOBAL mixed* RESTRICT energyBuffer,
        real dipoleFieldScale,
        real dipoleEnergyScale,
        real quadDiagEnergyScale,
        real quadMixedEnergyScale) {
    mixed energy = 0;
    for (int atom = GLOBAL_ID; atom < numMultipoles; atom += GLOBAL_SIZE) {
        real dx = labDipoles[3*atom];
        real dy = labDipoles[3*atom+1];
        real dz = labDipoles[3*atom+2];
        real ux = inducedDipole[3*atom];
        real uy = inducedDipole[3*atom+1];
        real uz = inducedDipole[3*atom+2];
        real upx = inducedDipolePolar[3*atom];
        real upy = inducedDipolePolar[3*atom+1];
        real upz = inducedDipolePolar[3*atom+2];
        real qxx = labQuadrupoles[5*atom];
        real qxy = labQuadrupoles[5*atom+1];
        real qxz = labQuadrupoles[5*atom+2];
        real qyy = labQuadrupoles[5*atom+3];
        real qyz = labQuadrupoles[5*atom+4];
        real qzz = -qxx-qyy;
        real uix = ux+upx;
        real uiy = uy+upy;
        real uiz = uz+upz;
        real dii = dx*(dx+(real) 0.5*uix) + dy*(dy+(real) 0.5*uiy) + dz*(dz+(real) 0.5*uiz);
        real qiiDiag = qxx*qxx + qyy*qyy + qzz*qzz;
        real qiiMixed = ((real) 2)*(qxy*qxy + qxz*qxz + qyz*qyz);
        real tx = ((real) 0.5)*dipoleFieldScale*(dy*uiz-dz*uiy);
        real ty = ((real) 0.5)*dipoleFieldScale*(dz*uix-dx*uiz);
        real tz = ((real) 0.5)*dipoleFieldScale*(dx*uiy-dy*uix);
        // Grid-stride loop assigns each atom to a unique thread, so plain
        // accumulation is safe (no thread-thread race on torque[atom]).
        torqueBuffers[atom] += realToFixedPoint(tx);
        torqueBuffers[atom+PADDED_NUM_ATOMS] += realToFixedPoint(ty);
        torqueBuffers[atom+2*PADDED_NUM_ATOMS] += realToFixedPoint(tz);
        energy += dipoleEnergyScale*dii + quadDiagEnergyScale*qiiDiag + quadMixedEnergyScale*qiiMixed;
    }
    energyBuffer[GLOBAL_ID] += energy;
}
#endif

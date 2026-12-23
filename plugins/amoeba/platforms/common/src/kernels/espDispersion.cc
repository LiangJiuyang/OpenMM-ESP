/*
 * 1/r^6 ESP mesh for the dispersion of periodic HIPPO systems, with the full transform of the long-range kernel.  This
 * program is compiled from this file alone (not with multipolePme.cc): the scalar mesh uses the ESP window of its own
 * order and polynomial degrees, so it carries its own copies of the two small window helpers (Horner evaluation and grid
 * index) under ESP_DISP_ names.
 *
 * The box enters through its reciprocal vectors recipX, recipY, recipZ (OpenMM's reduced, lower-triangular form).  The
 * window of a particle at fractional grid position ifr + w covers the grid points ifr .. ifr+ESP_DISP_ORDER-1, with
 * values from the spread polynomials in w.
 */

DEVICE inline real espDispHorner(GLOBAL const real* RESTRICT coeffs, int offset, int order, real x) {
    real value = coeffs[offset];
    for (int i = 1; i < order; i++)
        value = value*x + coeffs[offset+i];
    return value;
}

DEVICE inline int espDispGridIndex(real* w, int gridSize) {
    real fr = (*w-floor(*w))*(real) gridSize;
    int ifr = (int) floor(fr);
    *w = fr-ifr;
    if (*w >= (real) 1) {
        *w -= (real) 1;
        ifr++;
    }
    else if (*w < (real) 0) {
        *w += (real) 1;
        ifr--;
    }
    ifr %= gridSize;
    return (ifr < 0 ? ifr+gridSize : ifr);
}

/**
 * Real-space PSWF spread of a scalar per-particle weight (c6) onto the dispersion grid.
 */
KERNEL void gridSpreadScalarEsp(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT weight,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT grid,
#else
        GLOBAL real* RESTRICT grid,
#endif
        real4 recipX, real4 recipY, real4 recipZ, GLOBAL const real* RESTRICT spreadCoeffs) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const real c6 = weight[atom];
        if (c6 == 0)
            continue;
        const real4 pos = posq[atom];
        real thetaX[ESP_DISP_ORDER], thetaY[ESP_DISP_ORDER], thetaZ[ESP_DISP_ORDER];
        real w = pos.x*recipX.x+pos.y*recipY.x+pos.z*recipZ.x;
        const int gx = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_X);
        for (int i = 0; i < ESP_DISP_ORDER; i++)
            thetaX[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        w = pos.y*recipY.y+pos.z*recipZ.y;
        const int gy = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Y);
        for (int i = 0; i < ESP_DISP_ORDER; i++)
            thetaY[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        w = pos.z*recipZ.z;
        const int gz = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Z);
        for (int i = 0; i < ESP_DISP_ORDER; i++)
            thetaZ[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        for (int ix = 0; ix < ESP_DISP_ORDER; ix++) {
            int x = gx+ix;
            x -= (x >= ESP_DISP_GRID_SIZE_X ? ESP_DISP_GRID_SIZE_X : 0);
            const real tx = c6*thetaX[ix];
            for (int iy = 0; iy < ESP_DISP_ORDER; iy++) {
                int y = gy+iy;
                y -= (y >= ESP_DISP_GRID_SIZE_Y ? ESP_DISP_GRID_SIZE_Y : 0);
                const real txy = tx*thetaY[iy];
                const int base = (x*ESP_DISP_GRID_SIZE_Y+y)*ESP_DISP_GRID_SIZE_Z;
                for (int iz = 0; iz < ESP_DISP_ORDER; iz++) {
                    int z = gz+iz;
                    z -= (z >= ESP_DISP_GRID_SIZE_Z ? ESP_DISP_GRID_SIZE_Z : 0);
                    const real add = txy*thetaZ[iz];
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&grid[base+z], (mm_ulong) realToFixedPoint(add));
#else
                    ATOMIC_ADD(&grid[base+z], add);
#endif
                }
            }
        }
    }
}

/**
 * Convert the fixed-point dispersion grid to real values.
 */
KERNEL void finishSpreadScalarEsp(GLOBAL const mm_long* RESTRICT gridLong, GLOBAL real* RESTRICT grid) {
    const unsigned int gridSize = ESP_DISP_GRID_SIZE_X*ESP_DISP_GRID_SIZE_Y*ESP_DISP_GRID_SIZE_Z;
    const real scale = 1/(real) 0x100000000;
    for (unsigned int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE)
        grid[index] = scale*gridLong[index];
}

/**
 * Multiply the R2C transform of the dispersion grid by the multiplier M6(|k|) (Catmull-Rom on the uniform |k| table, zero
 * beyond it), the inverse window moduli and 1/V.  M6 is even in |k|, so node -1 is node 1.
 */
KERNEL void espDispersionConvolution(GLOBAL real2* RESTRICT grid, GLOBAL const float* RESTRICT table, real invDk,
        real4 recipX, real4 recipY, real4 recipZ, GLOBAL const real* RESTRICT invModX, GLOBAL const real* RESTRICT invModY,
        GLOBAL const real* RESTRICT invModZ) {
    const unsigned int halfZ = ESP_DISP_GRID_SIZE_Z/2+1;
    const unsigned int gridSize = ESP_DISP_GRID_SIZE_X*ESP_DISP_GRID_SIZE_Y*halfZ;
    const real invVolume = recipX.x*recipY.y*recipZ.z;
    for (unsigned int index = GLOBAL_ID; index < gridSize; index += GLOBAL_SIZE) {
        const int kx = index/(ESP_DISP_GRID_SIZE_Y*halfZ);
        const int remainder = index-kx*ESP_DISP_GRID_SIZE_Y*halfZ;
        const int ky = remainder/halfZ;
        const int kz = remainder-ky*halfZ;
        const int mx = (kx < (ESP_DISP_GRID_SIZE_X+1)/2) ? kx : (kx-ESP_DISP_GRID_SIZE_X);
        const int my = (ky < (ESP_DISP_GRID_SIZE_Y+1)/2) ? ky : (ky-ESP_DISP_GRID_SIZE_Y);
        const real fx = mx*recipX.x, fy = mx*recipY.x+my*recipY.y, fz = mx*recipZ.x+my*recipZ.y+kz*recipZ.z;
        const real kmag = (real) (2*M_PI)*SQRT(fx*fx+fy*fy+fz*fz);
        const real x = kmag*invDk;
        const int j = (int) floor(x);
        real multiplier = 0;
        if (j+2 < ESP_DISP_TABLE_SIZE) {
            const real f = x-j;
            const real p0 = table[j == 0 ? 1 : j-1], p1 = table[j], p2 = table[j+1], p3 = table[j+2];
            multiplier = p1 + (real) 0.5*f*(p2-p0 + f*(2*p0-5*p1+4*p2-p3 + f*(3*(p1-p2)+p3-p0)));
        }
        const real eterm = multiplier*invModX[kx]*invModY[ky]*invModZ[kz]*invVolume;
        const real2 value = grid[index];
        grid[index] = make_real2(value.x*eterm, value.y*eterm);
    }
}

/**
 * Gather Psi and grad Psi at each particle with the spreading window: E = -1/2 sum c6 Psi, F = c6 grad Psi, plus the
 * self term +1/2 c6^2 S6(0)/rc^6 that removes each particle's interaction with its own mesh density.
 */
KERNEL void gridGatherScalarEsp(GLOBAL const real* RESTRICT grid, GLOBAL const real4* RESTRICT posq,
        GLOBAL const real* RESTRICT weight, GLOBAL mm_ulong* RESTRICT forceBuffers, GLOBAL mixed* RESTRICT energyBuffer,
        real4 recipX, real4 recipY, real4 recipZ, GLOBAL const real* RESTRICT spreadCoeffs,
        GLOBAL const real* RESTRICT spreadDerCoeffs) {
    mixed energy = 0;
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const real c6 = weight[atom];
        if (c6 == 0)
            continue;
        const real4 pos = posq[atom];
        real thetaX[ESP_DISP_ORDER], thetaY[ESP_DISP_ORDER], thetaZ[ESP_DISP_ORDER];
        real dthetaX[ESP_DISP_ORDER], dthetaY[ESP_DISP_ORDER], dthetaZ[ESP_DISP_ORDER];
        real w = pos.x*recipX.x+pos.y*recipY.x+pos.z*recipZ.x;
        const int gx = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_X);
        for (int i = 0; i < ESP_DISP_ORDER; i++) {
            thetaX[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
            dthetaX[i] = espDispHorner(spreadDerCoeffs, i*ESP_DISP_DER_POLY_ORDER, ESP_DISP_DER_POLY_ORDER, w);
        }
        w = pos.y*recipY.y+pos.z*recipZ.y;
        const int gy = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Y);
        for (int i = 0; i < ESP_DISP_ORDER; i++) {
            thetaY[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
            dthetaY[i] = espDispHorner(spreadDerCoeffs, i*ESP_DISP_DER_POLY_ORDER, ESP_DISP_DER_POLY_ORDER, w);
        }
        w = pos.z*recipZ.z;
        const int gz = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Z);
        for (int i = 0; i < ESP_DISP_ORDER; i++) {
            thetaZ[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
            dthetaZ[i] = espDispHorner(spreadDerCoeffs, i*ESP_DISP_DER_POLY_ORDER, ESP_DISP_DER_POLY_ORDER, w);
        }
        real psi = 0, dpsiX = 0, dpsiY = 0, dpsiZ = 0;
        for (int ix = 0; ix < ESP_DISP_ORDER; ix++) {
            int x = gx+ix;
            x -= (x >= ESP_DISP_GRID_SIZE_X ? ESP_DISP_GRID_SIZE_X : 0);
            for (int iy = 0; iy < ESP_DISP_ORDER; iy++) {
                int y = gy+iy;
                y -= (y >= ESP_DISP_GRID_SIZE_Y ? ESP_DISP_GRID_SIZE_Y : 0);
                const int base = (x*ESP_DISP_GRID_SIZE_Y+y)*ESP_DISP_GRID_SIZE_Z;
                real sumZ = 0, sumDZ = 0;
                for (int iz = 0; iz < ESP_DISP_ORDER; iz++) {
                    int z = gz+iz;
                    z -= (z >= ESP_DISP_GRID_SIZE_Z ? ESP_DISP_GRID_SIZE_Z : 0);
                    const real value = grid[base+z];
                    sumZ += value*thetaZ[iz];
                    sumDZ += value*dthetaZ[iz];
                }
                psi += thetaX[ix]*thetaY[iy]*sumZ;
                dpsiX += dthetaX[ix]*thetaY[iy]*sumZ;
                dpsiY += thetaX[ix]*dthetaY[iy]*sumZ;
                dpsiZ += thetaX[ix]*thetaY[iy]*sumDZ;
            }
        }
        // Derivatives in the fractional grid coordinates (grid points per cell times d/dw), then to Cartesian through the
        // lower-triangular reciprocal vectors.
        dpsiX *= ESP_DISP_GRID_SIZE_X;
        dpsiY *= ESP_DISP_GRID_SIZE_Y;
        dpsiZ *= ESP_DISP_GRID_SIZE_Z;
        const real gradX = dpsiX*recipX.x;
        const real gradY = dpsiX*recipY.x+dpsiY*recipY.y;
        const real gradZ = dpsiX*recipZ.x+dpsiY*recipZ.y+dpsiZ*recipZ.z;
        energy += -(mixed) 0.5*c6*psi + (mixed) (0.5*ESP_DISP_SELF)*c6*c6;
        ATOMIC_ADD(&forceBuffers[atom], (mm_ulong) realToFixedPoint(c6*gradX));
        ATOMIC_ADD(&forceBuffers[atom+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(c6*gradY));
        ATOMIC_ADD(&forceBuffers[atom+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(c6*gradZ));
    }
    energyBuffer[GLOBAL_ID] += energy;
}

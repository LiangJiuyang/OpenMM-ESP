/**
 * Cooperative PSWF spreading for the 1/r^6 dispersion mesh.  This source is compiled after espDispersion.cc, in the same
 * program, and uses its helpers (espDispHorner(), espDispGridIndex()) and defines.  It is a separate file because
 * espDispersion.cc is one of the validated kernel sources whose bytes the C3/S6 regression pins
 * (tools/esp/hippo_c3/coefficients/manifest.json); the C3/S6 configuration does not compile this file.
 */

/**
 * Real-space PSWF spread of a scalar per-particle weight (c6) onto the dispersion grid.  Each block handles
 * ESP_DISP_ATOMS_PER_BLOCK atoms with ESP_DISP_ORDER threads per atom: thread i first evaluates stencil point i of the
 * window on every axis, then adds the z slot i of the stencil, so neighbouring threads update neighbouring grid points.
 * (One thread per atom serialized ESP_DISP_ORDER^3 atomic adds and ran at under 10% occupancy.)
 */
KERNEL void gridSpreadScalarEspCooperative(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT weight,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT grid,
#else
        GLOBAL real* RESTRICT grid,
#endif
        real4 recipX, real4 recipY, real4 recipZ, GLOBAL const real* RESTRICT spreadCoeffs) {
    LOCAL int3 gridIndex[ESP_DISP_ATOMS_PER_BLOCK];
    LOCAL real3 offset[ESP_DISP_ATOMS_PER_BLOCK];
    LOCAL real atomWeight[ESP_DISP_ATOMS_PER_BLOCK];
    LOCAL real thetaX[ESP_DISP_ATOMS_PER_BLOCK][ESP_DISP_ORDER];
    LOCAL real thetaY[ESP_DISP_ATOMS_PER_BLOCK][ESP_DISP_ORDER];
    LOCAL real thetaZ[ESP_DISP_ATOMS_PER_BLOCK][ESP_DISP_ORDER];
    const int atomSlot = LOCAL_ID/ESP_DISP_ORDER;
    const int iz = LOCAL_ID-atomSlot*ESP_DISP_ORDER;
    const int numBatches = (NUM_ATOMS+ESP_DISP_ATOMS_PER_BLOCK-1)/ESP_DISP_ATOMS_PER_BLOCK;
    for (int batch = GROUP_ID; batch < numBatches; batch += NUM_GROUPS) {
        const int atom = batch*ESP_DISP_ATOMS_PER_BLOCK+atomSlot;
        const bool hasAtom = (atomSlot < ESP_DISP_ATOMS_PER_BLOCK && atom < NUM_ATOMS);
        if (hasAtom && iz == 0) {
            const real4 pos = posq[atom];
            real wx = pos.x*recipX.x+pos.y*recipY.x+pos.z*recipZ.x;
            const int gx = espDispGridIndex(&wx, ESP_DISP_GRID_SIZE_X);
            real wy = pos.y*recipY.y+pos.z*recipZ.y;
            const int gy = espDispGridIndex(&wy, ESP_DISP_GRID_SIZE_Y);
            real wz = pos.z*recipZ.z;
            const int gz = espDispGridIndex(&wz, ESP_DISP_GRID_SIZE_Z);
            gridIndex[atomSlot] = make_int3(gx, gy, gz);
            offset[atomSlot] = make_real3(wx, wy, wz);
            atomWeight[atomSlot] = weight[atom];
        }
        SYNC_THREADS;
        if (hasAtom) {
            const real3 w = offset[atomSlot];
            thetaX[atomSlot][iz] = espDispHorner(spreadCoeffs, iz*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w.x);
            thetaY[atomSlot][iz] = espDispHorner(spreadCoeffs, iz*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w.y);
            thetaZ[atomSlot][iz] = espDispHorner(spreadCoeffs, iz*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w.z);
        }
        SYNC_THREADS;
        if (hasAtom && atomWeight[atomSlot] != 0) {
            const real c6 = atomWeight[atomSlot];
            const int3 g = gridIndex[atomSlot];
            int z = g.z+iz;
            z -= (z >= ESP_DISP_GRID_SIZE_Z ? ESP_DISP_GRID_SIZE_Z : 0);
            const real tz = thetaZ[atomSlot][iz];
            for (int ix = 0; ix < ESP_DISP_ORDER; ix++) {
                int x = g.x+ix;
                x -= (x >= ESP_DISP_GRID_SIZE_X ? ESP_DISP_GRID_SIZE_X : 0);
                const real tx = c6*thetaX[atomSlot][ix];
                for (int iy = 0; iy < ESP_DISP_ORDER; iy++) {
                    int y = g.y+iy;
                    y -= (y >= ESP_DISP_GRID_SIZE_Y ? ESP_DISP_GRID_SIZE_Y : 0);
                    const real txy = tx*thetaY[atomSlot][iy];
                    const int index = (x*ESP_DISP_GRID_SIZE_Y+y)*ESP_DISP_GRID_SIZE_Z+z;
                    const real add = txy*tz;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&grid[index], (mm_ulong) realToFixedPoint(add));
#else
                    ATOMIC_ADD(&grid[index], add);
#endif
                }
            }
        }
        SYNC_THREADS;
    }
}

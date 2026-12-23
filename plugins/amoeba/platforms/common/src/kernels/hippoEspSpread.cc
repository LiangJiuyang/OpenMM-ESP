/**
 * Cooperative ESP spreading of the HIPPO fixed multipoles.  This source is compiled after hippoPme.cc, in the same
 * program, and uses its helpers (espHorner(), hippoComputeEspGridIndex()) and defines.  It is a separate file
 * because hippoPme.cc is one of the validated kernel sources whose bytes the C3/S6 regression pins
 * (tools/esp/hippo_c3/coefficients/manifest.json); the C3/S6 configuration does not compile this file.
 */

#ifdef HIPPO_ESP_CACHE_DERIVATIVES
/**
 * ESP fixed-multipole spreading in the thread layout of gridSpreadInducedDipolesCachedHippo():
 * HIPPO_ESP_CACHED_SPREAD_THREADS_PER_ATOM threads per atom (PME_ORDER, or 32 for PME_ORDER 5).  The threads of an
 * atom first evaluate one window stencil point each (value and first two derivatives on every axis), then each adds
 * one z slot of the stencil (PME_ORDER 5: one (y, z) column), so neighbouring threads update neighbouring grid
 * points.  The arithmetic per grid point is that of gridSpreadFixedMultipoles(), which uses one thread per atom: its
 * PME_ORDER^3 serialized atomic adds per thread left the GPU at under 10% occupancy on the small ESP meshes.
 *
 * A block handles HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK atoms.  The host keeps the block at 256 threads or fewer,
 * which can be launched whatever the register count of this kernel: in double precision it needs more than the 64
 * registers per thread that the 1024-thread block of the cached induced spread would leave it at PME_ORDER 5.
 */
KERNEL void gridSpreadFixedMultipolesCooperative(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT fracDipole,
        GLOBAL const real* RESTRICT fracQuadrupole,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#elif defined(HIPPO_REAL_GRID)
        GLOBAL real* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ,
        GLOBAL const real* RESTRICT espSpreadCoeffs, GLOBAL const real* RESTRICT espSpreadDerCoeffs,
        GLOBAL const real* RESTRICT espSpreadDer2Coeffs, GLOBAL const real* RESTRICT espSpreadDer3Coeffs,
        int atomStart, int atomCount) {
    LOCAL int4 grid[HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK];
    LOCAL real3 offset[HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK];
    LOCAL real multipole[HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK][10];
    LOCAL real3 theta1[HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real3 theta2[HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real3 theta3[HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK][PME_ORDER];
    const int atomSlot = LOCAL_ID/HIPPO_ESP_CACHED_SPREAD_THREADS_PER_ATOM;
    const int atomThread = LOCAL_ID-atomSlot*HIPPO_ESP_CACHED_SPREAD_THREADS_PER_ATOM;
    const int atomEnd = atomStart+atomCount;
    const int numAtomBatches = (atomCount+HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK-1)/HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomStart+atomBatch*HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK+atomSlot;
        const bool hasAtom = (m < atomEnd);
        if (hasAtom && atomThread == 0) {
            real4 pos = posq[m];
            pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
            pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
            pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);
            real wx = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
            const int igrid1 = hippoComputeEspGridIndex(&wx, GRID_SIZE_X);
            real wy = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
            const int igrid2 = hippoComputeEspGridIndex(&wy, GRID_SIZE_Y);
            real wz = pos.z*recipBoxVecZ.z;
            const int igrid3 = hippoComputeEspGridIndex(&wz, GRID_SIZE_Z);
            grid[atomSlot] = make_int4(igrid1, igrid2, igrid3, 0);
            offset[atomSlot] = make_real3(wx, wy, wz);
            multipole[atomSlot][0] = coreCharge[m]+valenceCharge[m];
            for (int i = 0; i < 3; i++)
                multipole[atomSlot][1+i] = fracDipole[m*3+i];
            for (int i = 0; i < 6; i++)
                multipole[atomSlot][4+i] = fracQuadrupole[m*6+i];
        }
        SYNC_THREADS;
        if (hasAtom && atomThread < PME_ORDER) {
            const int i = atomThread;
            const real3 w = offset[atomSlot];
            theta1[atomSlot][i] = make_real3(espHorner(espSpreadCoeffs, i*ESP_POLY_ORDER, ESP_POLY_ORDER, w.x),
                    espHorner(espSpreadDerCoeffs, i*ESP_DER_POLY_ORDER, ESP_DER_POLY_ORDER, w.x),
                    espHorner(espSpreadDer2Coeffs, i*ESP_DER2_POLY_ORDER, ESP_DER2_POLY_ORDER, w.x));
            theta2[atomSlot][i] = make_real3(espHorner(espSpreadCoeffs, i*ESP_POLY_ORDER, ESP_POLY_ORDER, w.y),
                    espHorner(espSpreadDerCoeffs, i*ESP_DER_POLY_ORDER, ESP_DER_POLY_ORDER, w.y),
                    espHorner(espSpreadDer2Coeffs, i*ESP_DER2_POLY_ORDER, ESP_DER2_POLY_ORDER, w.y));
            theta3[atomSlot][i] = make_real3(espHorner(espSpreadCoeffs, i*ESP_POLY_ORDER, ESP_POLY_ORDER, w.z),
                    espHorner(espSpreadDerCoeffs, i*ESP_DER_POLY_ORDER, ESP_DER_POLY_ORDER, w.z),
                    espHorner(espSpreadDer2Coeffs, i*ESP_DER2_POLY_ORDER, ESP_DER2_POLY_ORDER, w.z));
        }
        SYNC_THREADS;
#if PME_ORDER == 5
        if (hasAtom && atomThread < PME_ORDER*PME_ORDER) {
            const int iyFirst = atomThread/PME_ORDER, iyEnd = iyFirst+1;
            const int iz = atomThread-iyFirst*PME_ORDER;
#else
        if (hasAtom) {
            const int iyFirst = 0, iyEnd = PME_ORDER;
            const int iz = atomThread;
#endif
            const int4 atomGrid = grid[atomSlot];
            const real atomCharge = multipole[atomSlot][0];
            const real atomDipoleX = multipole[atomSlot][1];
            const real atomDipoleY = multipole[atomSlot][2];
            const real atomDipoleZ = multipole[atomSlot][3];
            const real atomQuadrupoleXX = multipole[atomSlot][4];
            const real atomQuadrupoleXY = multipole[atomSlot][5];
            const real atomQuadrupoleXZ = multipole[atomSlot][6];
            const real atomQuadrupoleYY = multipole[atomSlot][7];
            const real atomQuadrupoleYZ = multipole[atomSlot][8];
            const real atomQuadrupoleZZ = multipole[atomSlot][9];
            int zindex = atomGrid.z+iz;
            zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            const real3 v = theta3[atomSlot][iz];
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int xbase = atomGrid.x+ix;
                xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
                const real3 t = theta1[atomSlot][ix];
                for (int iy = iyFirst; iy < iyEnd; iy++) {
                    int ybase = atomGrid.y+iy;
                    ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    ybase = xbase + ybase*GRID_SIZE_Z;
                    const real3 u = theta2[atomSlot][iy];
                    const real term0 = atomCharge*t.x*u.x + atomDipoleY*t.x*u.y + atomQuadrupoleYY*t.x*u.z + atomDipoleX*t.y*u.x + atomQuadrupoleXY*t.y*u.y + atomQuadrupoleXX*t.z*u.x;
                    const real term1 = atomDipoleZ*t.x*u.x + atomQuadrupoleYZ*t.x*u.y + atomQuadrupoleXZ*t.y*u.x;
                    const real term2 = atomQuadrupoleZZ*t.x*u.x;
                    const int index = ybase + zindex;
                    const real add = term0*v.x + term1*v.y + term2*v.z;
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
        SYNC_THREADS;
    }
}
#endif

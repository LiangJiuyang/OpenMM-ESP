/**
 * Spreading of one number per atom (a charge or dispersion coefficient), and interpolation of the resulting potential,
 * with the method described in gridBricks.cu.
 *
 * WEIGHT(atom) is the number that is spread for an atom.  The interpolation adds WEIGHT*FORCE_SCALE times the gradient of the
 * potential to the forces.  If INTERPOLATE_ENERGY is defined, it also adds WEIGHT*ENERGY_SCALE times the potential plus
 * SELF_ENERGY_SCALE times the square of WEIGHT to the energy.
 */
KERNEL void spreadScalar(int2 brickRange, GLOBAL const WEIGHT_TYPE* RESTRICT weight, GLOBAL float* RESTRICT brickGrid, GLOBAL const int* RESTRICT brickOffset,
        GLOBAL const int* RESTRICT brickAtoms, STENCIL_PARAMETERS) {
    LOCAL FloatVector<1> density[SPREAD_WARPS][PADDED_BRICK_SIZE];
    LOCAL SpreadAtoms<0, 1> atoms;
    const int2 range = getBrickRange(brickRange);
    for (int brick = range.x+GROUP_ID; brick < range.y; brick += NUM_GROUPS) {
        clearBrick(density);
        const int lastAtom = brickOffset[brick+1];
        for (int firstAtom = brickOffset[brick]; firstAtom < lastAtom; firstAtom += SPREAD_ATOMS) {
            const int numAtoms = min(SPREAD_ATOMS, lastAtom-firstAtom);
            for (int i = LOCAL_ID; i < numAtoms; i += LOCAL_SIZE) {
                const int index = firstAtom+i;
                const real w = WEIGHT(brickAtoms[index]);
                const StencilWindow<0> tx(STENCILS, index, 0), ty(STENCILS, index, 1), tz(STENCILS, index, 2);
                atoms.z[i].start = (int) atomStencil[index].w;
                for (int j = 0; j < PME_ORDER; j++) {
                    atoms.xterm[i][j].v[0] = w*tx.v[0][j];
                    atoms.ytheta[i][j].v[0] = ty.v[0][j];
                    atoms.z[i].theta[j][0] = tz.v[0][j];
                }
            }
            SYNC_THREADS;
            spreadAtoms(density, atoms, numAtoms);
            SYNC_THREADS;
        }
        SYNC_THREADS;
        storeBrick(density, brick, brickGrid);
        SYNC_THREADS;
    }
}

KERNEL void gatherScalar(GLOBAL const real* RESTRICT grid, GLOBAL const WEIGHT_TYPE* RESTRICT weight, GLOBAL mm_ulong* RESTRICT forceBuffers,
#ifdef INTERPOLATE_ENERGY
        GLOBAL mixed* RESTRICT energyBuffer,
#endif
        GLOBAL const int* RESTRICT brickOffset, GLOBAL const int* RESTRICT brickAtoms, STENCIL_PARAMETERS,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    LOCAL real brickData[PADDED_BRICK_SIZE];
    LOCAL PlaneSums<3> planes[GatherAtoms<3>::value][PME_ORDER];
#ifdef INTERPOLATE_ENERGY
    mixed energy = 0;
#endif
    for (int brick = GROUP_ID; brick < NUM_BRICKS; brick += NUM_GROUPS) {
        const int firstAtom = brickOffset[brick], lastAtom = brickOffset[brick+1];
        if (firstAtom == lastAtom)
            continue;
        loadBrick(brickData, grid, brick);
        gatherAtoms(firstAtom, lastAtom, planes, [&](int index, int ix, PlaneSums<3>& sums) {
            const StencilWindow<1> y(STENCILS, index, 1), z(STENCILS, index, 2);
            const int start = (int) atomStencil[index].w+ix*BRICK_STRIDE_Y*BRICK_STRIDE_Z;
            real tu00 = 0, tu10 = 0, tu01 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                real t0 = 0, t1 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    const real value = brickData[start+iy*BRICK_STRIDE_Z+iz];
                    t0 += value*z.v[0][iz];
                    t1 += value*z.v[1][iz];
                }
                tu00 += t0*y.v[0][iy];
                tu10 += t0*y.v[1][iy];
                tu01 += t1*y.v[0][iy];
            }
            sums.v[0] = tu00;
            sums.v[1] = tu10;
            sums.v[2] = tu01;
        }, [&](int index, const PlaneSums<3>* sums) {
            const int atom = brickAtoms[index];
            const real w = WEIGHT(atom);
            const StencilWindow<1> x(STENCILS, index, 0);
            real potential = 0, dx = 0, dy = 0, dz = 0;
            for (int ix = 0; ix < PME_ORDER; ix++) {
                potential += sums[ix].v[0]*x.v[0][ix];
                dx += sums[ix].v[0]*x.v[1][ix];
                dy += sums[ix].v[1]*x.v[0][ix];
                dz += sums[ix].v[2]*x.v[0][ix];
            }

            // Transform the gradient from fractional to Cartesian coordinates.

            dx *= GRID_SIZE_X;
            dy *= GRID_SIZE_Y;
            dz *= GRID_SIZE_Z;
            const real scale = w*FORCE_SCALE;
            ATOMIC_ADD(&forceBuffers[atom], (mm_ulong) realToFixedPoint(scale*(dx*recipBoxVecX.x)));
            ATOMIC_ADD(&forceBuffers[atom+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(scale*(dx*recipBoxVecY.x+dy*recipBoxVecY.y)));
            ATOMIC_ADD(&forceBuffers[atom+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(scale*(dx*recipBoxVecZ.x+dy*recipBoxVecZ.y+dz*recipBoxVecZ.z)));
#ifdef INTERPOLATE_ENERGY
            energy += (mixed) ENERGY_SCALE*w*potential + (mixed) SELF_ENERGY_SCALE*w*w;
#endif
        });
    }
#ifdef INTERPOLATE_ENERGY
    if (LOCAL_ID < GATHER_COMBINE_THREADS)
        energyBuffer[GROUP_ID*GATHER_COMBINE_THREADS+LOCAL_ID] += energy;
#endif
}

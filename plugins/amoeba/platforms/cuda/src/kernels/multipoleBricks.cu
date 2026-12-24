/**
 * Spreading and interpolation of multipoles for the ESP mesh of the AMOEBA and HIPPO forces.  This is compiled after
 * gridBricks.cu, which describes the algorithm.  The quantities computed here are the same as those of the kernels in
 * multipolePme.cc and hippoPme.cc.
 *
 * AMOEBA has two sets of induced dipoles.  They are spread together, as the real and imaginary part of a complex grid.
 */

/**
 * Spread the fixed multipoles.
 */
KERNEL void spreadFixedMultipoles(int2 brickRange,
#ifdef HIPPO
        GLOBAL const real* RESTRICT coreCharge, GLOBAL const real* RESTRICT valenceCharge,
#else
        GLOBAL const real4* RESTRICT posq,
#endif
        GLOBAL const real* RESTRICT fracDipole, GLOBAL const real* RESTRICT fracQuadrupole, GLOBAL float* RESTRICT brickGrid,
        GLOBAL const int* RESTRICT brickOffset, GLOBAL const int* RESTRICT brickAtoms, STENCIL_PARAMETERS) {
    LOCAL FloatVector<1> density[SPREAD_WARPS][PADDED_BRICK_SIZE];
    LOCAL SpreadAtoms<2, 1> atoms;
    const int2 range = getBrickRange(brickRange);
    for (int brick = range.x+GROUP_ID; brick < range.y; brick += NUM_GROUPS) {
        clearBrick(density);
        const int lastAtom = brickOffset[brick+1];
        for (int firstAtom = brickOffset[brick]; firstAtom < lastAtom; firstAtom += SPREAD_ATOMS) {
            const int numAtoms = min(SPREAD_ATOMS, lastAtom-firstAtom);
            for (int i = LOCAL_ID; i < numAtoms; i += LOCAL_SIZE) {
                const int index = firstAtom+i;
                const int atom = brickAtoms[index];
#ifdef HIPPO
                const real charge = coreCharge[atom]+valenceCharge[atom];
#else
                const real charge = posq[atom].w;
#endif
                const real3 dipole = make_real3(fracDipole[3*atom], fracDipole[3*atom+1], fracDipole[3*atom+2]);
                const real qxx = fracQuadrupole[6*atom], qxy = fracQuadrupole[6*atom+1], qxz = fracQuadrupole[6*atom+2];
                const real qyy = fracQuadrupole[6*atom+3], qyz = fracQuadrupole[6*atom+4], qzz = fracQuadrupole[6*atom+5];
                const StencilWindow<2> x(STENCILS, index, 0), y(STENCILS, index, 1), z(STENCILS, index, 2);
                atoms.z[i].start = (int) atomStencil[index].w;
                for (int j = 0; j < PME_ORDER; j++) {
                    atoms.xterm[i][j].v[0] = charge*x.v[0][j]+dipole.x*x.v[1][j]+qxx*x.v[2][j];
                    atoms.xterm[i][j].v[1] = dipole.y*x.v[0][j]+qxy*x.v[1][j];
                    atoms.xterm[i][j].v[2] = qyy*x.v[0][j];
                    atoms.xterm[i][j].v[3] = dipole.z*x.v[0][j]+qxz*x.v[1][j];
                    atoms.xterm[i][j].v[4] = qyz*x.v[0][j];
                    atoms.xterm[i][j].v[5] = qzz*x.v[0][j];
                    for (int k = 0; k < 3; k++) {
                        atoms.ytheta[i][j].v[k] = y.v[k][j];
                        atoms.z[i].theta[j][k] = z.v[k][j];
                    }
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

/**
 * Transform the dipole of an atom to the fractional coordinates of the grid.
 */
__device__ __forceinline__ real3 loadFractionalDipole(GLOBAL const real* RESTRICT dipole, int atom, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    const real3 d = make_real3(dipole[3*atom], dipole[3*atom+1], dipole[3*atom+2]);
    return make_real3(GRID_SIZE_X*(d.x*recipBoxVecX.x+d.y*recipBoxVecY.x+d.z*recipBoxVecZ.x),
                      GRID_SIZE_Y*(d.x*recipBoxVecX.y+d.y*recipBoxVecY.y+d.z*recipBoxVecZ.y),
                      GRID_SIZE_Z*(d.x*recipBoxVecX.z+d.y*recipBoxVecY.z+d.z*recipBoxVecZ.z));
}

/**
 * Spread the induced dipoles.
 */
KERNEL void spreadInducedDipoles(int2 brickRange, GLOBAL const real* RESTRICT inducedDipole,
#ifndef HIPPO
        GLOBAL const real* RESTRICT inducedDipolePolar,
#endif
        GLOBAL float* RESTRICT brickGrid, GLOBAL const int* RESTRICT brickOffset, GLOBAL const int* RESTRICT brickAtoms,
        STENCIL_PARAMETERS, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
#ifdef HIPPO
    const int numChannels = 1;
#else
    const int numChannels = 2;
#endif
    LOCAL FloatVector<numChannels> density[SPREAD_WARPS][PADDED_BRICK_SIZE];
    LOCAL SpreadAtoms<1, numChannels> atoms;
    const int2 range = getBrickRange(brickRange);
    for (int brick = range.x+GROUP_ID; brick < range.y; brick += NUM_GROUPS) {
        clearBrick(density);
        const int lastAtom = brickOffset[brick+1];
        for (int firstAtom = brickOffset[brick]; firstAtom < lastAtom; firstAtom += SPREAD_ATOMS) {
            const int numAtoms = min(SPREAD_ATOMS, lastAtom-firstAtom);
            for (int i = LOCAL_ID; i < numAtoms; i += LOCAL_SIZE) {
                const int index = firstAtom+i;
                const int atom = brickAtoms[index];
                real3 dipole[numChannels];
                dipole[0] = loadFractionalDipole(inducedDipole, atom, recipBoxVecX, recipBoxVecY, recipBoxVecZ);
#ifndef HIPPO
                dipole[1] = loadFractionalDipole(inducedDipolePolar, atom, recipBoxVecX, recipBoxVecY, recipBoxVecZ);
#endif
                const StencilWindow<1> x(STENCILS, index, 0), y(STENCILS, index, 1), z(STENCILS, index, 2);
                atoms.z[i].start = (int) atomStencil[index].w;
                for (int j = 0; j < PME_ORDER; j++) {
                    for (int c = 0; c < numChannels; c++) {
                        atoms.xterm[i][j].v[c] = dipole[c].x*x.v[1][j];
                        atoms.xterm[i][j].v[numChannels+c] = dipole[c].y*x.v[0][j];
                        atoms.xterm[i][j].v[2*numChannels+c] = dipole[c].z*x.v[0][j];
                    }
                    for (int k = 0; k < 2; k++) {
                        atoms.ytheta[i][j].v[k] = y.v[k][j];
                        atoms.z[i].theta[j][k] = z.v[k][j];
                    }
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

/**
 * Transform a gradient from fractional to Cartesian coordinates.
 */
__device__ __forceinline__ real3 transformGradient(real3 g, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    const real3 s = make_real3(GRID_SIZE_X*g.x, GRID_SIZE_Y*g.y, GRID_SIZE_Z*g.z);
    return make_real3(s.x*recipBoxVecX.x+s.y*recipBoxVecX.y+s.z*recipBoxVecX.z,
                      s.x*recipBoxVecY.x+s.y*recipBoxVecY.y+s.z*recipBoxVecY.z,
                      s.x*recipBoxVecZ.x+s.y*recipBoxVecZ.y+s.z*recipBoxVecZ.z);
}

#ifdef HIPPO
#define GRID_VALUE(value) (value)
#else
#define GRID_VALUE(value) (value).x
#endif

/**
 * Interpolate a potential and its derivatives in fractional coordinates.  They are computed in the order in which the
 * reciprocal space kernels expect them: the potential, the first derivatives (x, y, z), the second derivatives (xx, yy, zz,
 * xy, xz, yz), and if there are PLANE_VALUES_3 sums per plane, the third derivatives (xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz,
 * yzz, xyz).  See gatherAtoms() for how the work is divided between interpolatePlane() and combinePlanes().
 */
#define PLANE_VALUES_2 6
#define PLANE_VALUES_3 10

template <int VALUES>
__device__ __forceinline__ void interpolatePlane(PlaneSums<VALUES>& sums, const GRID_TYPE* brickData, const Stencils& stencils, int index, int ix) {
    const int start = (int) stencils.offset[index].w+ix*BRICK_STRIDE_Y*BRICK_STRIDE_Z;
    const int derivatives = (VALUES == PLANE_VALUES_3 ? 3 : 2);
    const StencilWindow<derivatives> y(stencils, index, 1), z(stencils, index, 2);
    for (int i = 0; i < VALUES; i++)
        sums.v[i] = 0;
    for (int iy = 0; iy < PME_ORDER; iy++) {
        real t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int iz = 0; iz < PME_ORDER; iz++) {
            const real value = GRID_VALUE(brickData[start+iy*BRICK_STRIDE_Z+iz]);
            t0 += value*z.v[0][iz];
            t1 += value*z.v[1][iz];
            t2 += value*z.v[2][iz];
            if (VALUES == PLANE_VALUES_3)
                t3 += value*z.v[derivatives][iz];
        }
        sums.v[0] += y.v[0][iy]*t0;
        sums.v[1] += y.v[1][iy]*t0;
        sums.v[2] += y.v[0][iy]*t1;
        sums.v[3] += y.v[2][iy]*t0;
        sums.v[4] += y.v[1][iy]*t1;
        sums.v[5] += y.v[0][iy]*t2;
        if (VALUES == PLANE_VALUES_3) {
            sums.v[6] += y.v[derivatives][iy]*t0;
            sums.v[7] += y.v[2][iy]*t1;
            sums.v[8] += y.v[1][iy]*t2;
            sums.v[9] += y.v[0][iy]*t3;
        }
    }
}

template <int VALUES>
__device__ __forceinline__ void combinePlanes(real (&p)[VALUES == PLANE_VALUES_3 ? 20 : 10], const PlaneSums<VALUES>* sums, const Stencils& stencils, int index) {
    const int derivatives = (VALUES == PLANE_VALUES_3 ? 3 : 2);
    const StencilWindow<derivatives> x(stencils, index, 0);
    for (int i = 0; i < (VALUES == PLANE_VALUES_3 ? 20 : 10); i++)
        p[i] = 0;
    for (int ix = 0; ix < PME_ORDER; ix++) {
        const PlaneSums<VALUES> tu = sums[ix];
        p[0] += x.v[0][ix]*tu.v[0];
        p[1] += x.v[1][ix]*tu.v[0];
        p[2] += x.v[0][ix]*tu.v[1];
        p[3] += x.v[0][ix]*tu.v[2];
        p[4] += x.v[2][ix]*tu.v[0];
        p[5] += x.v[0][ix]*tu.v[3];
        p[6] += x.v[0][ix]*tu.v[5];
        p[7] += x.v[1][ix]*tu.v[1];
        p[8] += x.v[1][ix]*tu.v[2];
        p[9] += x.v[0][ix]*tu.v[4];
        if (VALUES == PLANE_VALUES_3) {
            p[10] += x.v[derivatives][ix]*tu.v[0];
            p[11] += x.v[0][ix]*tu.v[6];
            p[12] += x.v[0][ix]*tu.v[9];
            p[13] += x.v[2][ix]*tu.v[1];
            p[14] += x.v[2][ix]*tu.v[2];
            p[15] += x.v[1][ix]*tu.v[3];
            p[16] += x.v[0][ix]*tu.v[7];
            p[17] += x.v[1][ix]*tu.v[5];
            p[18] += x.v[0][ix]*tu.v[8];
            p[19] += x.v[1][ix]*tu.v[4];
        }
    }
}

/**
 * Compute the reciprocal space field at an atom, including the correction for the interaction of its dipole with itself.
 */
__device__ __forceinline__ real3 computeField(const real* p, GLOBAL const real* RESTRICT dipole, int atom, real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    const real3 gradient = transformGradient(make_real3(p[1], p[2], p[3]), recipBoxVecX, recipBoxVecY, recipBoxVecZ);
    const real dipoleScale = (real) ESP_SELF_DIPOLE_FIELD_SCALE;
    return make_real3(dipoleScale*dipole[3*atom]-gradient.x, dipoleScale*dipole[3*atom+1]-gradient.y, dipoleScale*dipole[3*atom+2]-gradient.z);
}

/**
 * Store a value for one atom.  The potentials are stored with the same element for consecutive atoms next to each other.
 */
#define STORE_POTENTIAL(phi, atom, k, value) phi[(atom)+NUM_ATOMS*(k)] = value

__device__ __forceinline__ void storeField(GLOBAL mm_long* RESTRICT fieldBuffers, int atom, real3 field) {
    fieldBuffers[atom] = realToFixedPoint(field.x);
    fieldBuffers[atom+PADDED_NUM_ATOMS] = realToFixedPoint(field.y);
    fieldBuffers[atom+2*PADDED_NUM_ATOMS] = realToFixedPoint(field.z);
}

/**
 * Interpolate the potential of the fixed multipoles and its first three derivatives, and compute the reciprocal space
 * part of the field.
 */
KERNEL void gatherFixedPotential(GLOBAL const GRID_TYPE* RESTRICT grid, GLOBAL real* RESTRICT phi, GLOBAL mm_long* RESTRICT fieldBuffers,
#ifndef HIPPO
        GLOBAL mm_long* RESTRICT fieldPolarBuffers,
#endif
        GLOBAL const real* RESTRICT labDipole, GLOBAL const int* RESTRICT brickOffset, GLOBAL const int* RESTRICT brickAtoms,
        STENCIL_PARAMETERS,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    LOCAL GRID_TYPE brickData[PADDED_BRICK_SIZE];
    LOCAL PlaneSums<PLANE_VALUES_3> planes[GatherAtoms<PLANE_VALUES_3>::value][PME_ORDER];
    for (int brick = GROUP_ID; brick < NUM_BRICKS; brick += NUM_GROUPS) {
        const int firstAtom = brickOffset[brick], lastAtom = brickOffset[brick+1];
        if (firstAtom == lastAtom)
            continue;
        loadBrick(brickData, grid, brick);
        gatherAtoms(firstAtom, lastAtom, planes, [&](int index, int ix, PlaneSums<PLANE_VALUES_3>& sums) {
            interpolatePlane(sums, brickData, STENCILS, index, ix);
        }, [&](int index, const PlaneSums<PLANE_VALUES_3>* sums) {
            const int atom = brickAtoms[index];
            real p[20];
            combinePlanes(p, sums, STENCILS, index);
            for (int i = 0; i < 20; i++)
                STORE_POTENTIAL(phi, atom, i, p[i]);
            const real3 field = computeField(p, labDipole, atom, recipBoxVecX, recipBoxVecY, recipBoxVecZ);
            storeField(fieldBuffers, atom, field);
#ifndef HIPPO
            storeField(fieldPolarBuffers, atom, field);
#endif
        });
    }
}

#ifdef HIPPO
/**
 * Interpolate the potential of the induced dipoles and its first two derivatives.  Record them for one order of the
 * perturbation expansion, and compute the reciprocal space part of the field.
 */
KERNEL void gatherInducedField(GLOBAL const GRID_TYPE* RESTRICT grid, GLOBAL real* RESTRICT extrapolatedPhi, GLOBAL mm_long* RESTRICT inducedField,
        GLOBAL const real* RESTRICT inducedDipole, GLOBAL const int* RESTRICT brickOffset, GLOBAL const int* RESTRICT brickAtoms,
        STENCIL_PARAMETERS,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int order) {
    LOCAL GRID_TYPE brickData[PADDED_BRICK_SIZE];
    LOCAL PlaneSums<PLANE_VALUES_2> planes[GatherAtoms<PLANE_VALUES_2>::value][PME_ORDER];
    for (int brick = GROUP_ID; brick < NUM_BRICKS; brick += NUM_GROUPS) {
        const int firstAtom = brickOffset[brick], lastAtom = brickOffset[brick+1];
        if (firstAtom == lastAtom)
            continue;
        loadBrick(brickData, grid, brick);
        gatherAtoms(firstAtom, lastAtom, planes, [&](int index, int ix, PlaneSums<PLANE_VALUES_2>& sums) {
            interpolatePlane(sums, brickData, STENCILS, index, ix);
        }, [&](int index, const PlaneSums<PLANE_VALUES_2>* sums) {
            const int atom = brickAtoms[index];
            real p[10];
            combinePlanes(p, sums, STENCILS, index);
            for (int i = 0; i < 10; i++)
                STORE_POTENTIAL(extrapolatedPhi, atom, 10*order+i, p[i]);
            storeField(inducedField, atom, computeField(p, inducedDipole, atom, recipBoxVecX, recipBoxVecY, recipBoxVecZ));
        });
    }
}

/**
 * Do the same for the highest order, for which the field is not needed.  This also records the first three derivatives of
 * the potential in phidp.
 */
KERNEL void gatherInducedPotential(GLOBAL const GRID_TYPE* RESTRICT grid, GLOBAL real* RESTRICT extrapolatedPhi, GLOBAL real* RESTRICT phidp,
        GLOBAL const int* RESTRICT brickOffset, GLOBAL const int* RESTRICT brickAtoms, STENCIL_PARAMETERS, int order) {
    LOCAL GRID_TYPE brickData[PADDED_BRICK_SIZE];
    LOCAL PlaneSums<PLANE_VALUES_3> planes[GatherAtoms<PLANE_VALUES_3>::value][PME_ORDER];
    for (int brick = GROUP_ID; brick < NUM_BRICKS; brick += NUM_GROUPS) {
        const int firstAtom = brickOffset[brick], lastAtom = brickOffset[brick+1];
        if (firstAtom == lastAtom)
            continue;
        loadBrick(brickData, grid, brick);
        gatherAtoms(firstAtom, lastAtom, planes, [&](int index, int ix, PlaneSums<PLANE_VALUES_3>& sums) {
            interpolatePlane(sums, brickData, STENCILS, index, ix);
        }, [&](int index, const PlaneSums<PLANE_VALUES_3>* sums) {
            const int atom = brickAtoms[index];
            real p[20];
            combinePlanes(p, sums, STENCILS, index);
            for (int i = 0; i < 10; i++)
                STORE_POTENTIAL(extrapolatedPhi, atom, 10*order+i, p[i]);
            for (int i = 0; i < 20; i++)
                STORE_POTENTIAL(phidp, atom, i, p[i]);
        });
    }
}
#endif

#ifndef HIPPO
/**
 * Interpolate the gradient of the potentials of both sets of induced dipoles, and add the reciprocal space field.
 */
KERNEL void gatherInducedField(GLOBAL const real2* RESTRICT grid, GLOBAL mm_long* RESTRICT inducedField, GLOBAL mm_long* RESTRICT inducedFieldPolar,
        GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT inducedDipolePolar, GLOBAL const int* RESTRICT brickOffset,
        GLOBAL const int* RESTRICT brickAtoms, STENCIL_PARAMETERS,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    LOCAL real2 brickData[PADDED_BRICK_SIZE];
    LOCAL PlaneSums<6> planes[GatherAtoms<6>::value][PME_ORDER];
    for (int brick = GROUP_ID; brick < NUM_BRICKS; brick += NUM_GROUPS) {
        const int firstAtom = brickOffset[brick], lastAtom = brickOffset[brick+1];
        if (firstAtom == lastAtom)
            continue;
        loadBrick(brickData, grid, brick);
        gatherAtoms(firstAtom, lastAtom, planes, [&](int index, int ix, PlaneSums<6>& sums) {
            const StencilWindow<1> y(STENCILS, index, 1), z(STENCILS, index, 2);
            const int start = (int) atomStencil[index].w+ix*BRICK_STRIDE_Y*BRICK_STRIDE_Z;
            real2 tu00 = make_real2(0), tu10 = make_real2(0), tu01 = make_real2(0);
            for (int iy = 0; iy < PME_ORDER; iy++) {
                real2 t0 = make_real2(0), t1 = make_real2(0);
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    const real2 value = brickData[start+iy*BRICK_STRIDE_Z+iz];
                    t0 += value*z.v[0][iz];
                    t1 += value*z.v[1][iz];
                }
                tu00 += t0*y.v[0][iy];
                tu10 += t0*y.v[1][iy];
                tu01 += t1*y.v[0][iy];
            }
            sums.v[0] = tu00.x;
            sums.v[1] = tu00.y;
            sums.v[2] = tu10.x;
            sums.v[3] = tu10.y;
            sums.v[4] = tu01.x;
            sums.v[5] = tu01.y;
        }, [&](int index, const PlaneSums<6>* sums) {
            const int atom = brickAtoms[index];
            const StencilWindow<1> x(STENCILS, index, 0);
            real2 dx = make_real2(0), dy = make_real2(0), dz = make_real2(0);
            for (int ix = 0; ix < PME_ORDER; ix++) {
                const PlaneSums<6> tu = sums[ix];
                dx += make_real2(tu.v[0], tu.v[1])*x.v[1][ix];
                dy += make_real2(tu.v[2], tu.v[3])*x.v[0][ix];
                dz += make_real2(tu.v[4], tu.v[5])*x.v[0][ix];
            }
            const real3 gradientD = transformGradient(make_real3(dx.x, dy.x, dz.x), recipBoxVecX, recipBoxVecY, recipBoxVecZ);
            const real3 gradientP = transformGradient(make_real3(dx.y, dy.y, dz.y), recipBoxVecX, recipBoxVecY, recipBoxVecZ);
            const real dipoleScale = (real) ESP_SELF_DIPOLE_FIELD_SCALE;
            inducedField[atom] -= realToFixedPoint(gradientD.x-dipoleScale*inducedDipole[3*atom]);
            inducedField[atom+PADDED_NUM_ATOMS] -= realToFixedPoint(gradientD.y-dipoleScale*inducedDipole[3*atom+1]);
            inducedField[atom+PADDED_NUM_ATOMS*2] -= realToFixedPoint(gradientD.z-dipoleScale*inducedDipole[3*atom+2]);
            inducedFieldPolar[atom] -= realToFixedPoint(gradientP.x-dipoleScale*inducedDipolePolar[3*atom]);
            inducedFieldPolar[atom+PADDED_NUM_ATOMS] -= realToFixedPoint(gradientP.y-dipoleScale*inducedDipolePolar[3*atom+1]);
            inducedFieldPolar[atom+PADDED_NUM_ATOMS*2] -= realToFixedPoint(gradientP.z-dipoleScale*inducedDipolePolar[3*atom+2]);
        });
    }
}

/**
 * Interpolate the potentials of the induced dipoles.  phid and phip contain the first two derivatives for each set of
 * dipoles.  phidp contains the potential and the first three derivatives of their sum.
 */
KERNEL void gatherInducedPotential(GLOBAL const real2* RESTRICT grid, GLOBAL real* RESTRICT phid, GLOBAL real* RESTRICT phip, GLOBAL real* RESTRICT phidp,
        GLOBAL const int* RESTRICT brickOffset, GLOBAL const int* RESTRICT brickAtoms, STENCIL_PARAMETERS) {
    LOCAL real2 brickData[PADDED_BRICK_SIZE];
    LOCAL PlaneSums<16> planes[GatherAtoms<16>::value][PME_ORDER];
    for (int brick = GROUP_ID; brick < NUM_BRICKS; brick += NUM_GROUPS) {
        const int firstAtom = brickOffset[brick], lastAtom = brickOffset[brick+1];
        if (firstAtom == lastAtom)
            continue;
        loadBrick(brickData, grid, brick);
        gatherAtoms(firstAtom, lastAtom, planes, [&](int index, int ix, PlaneSums<16>& sums) {
            const StencilWindow<3> y(STENCILS, index, 1), z(STENCILS, index, 2);
            const int start = (int) atomStencil[index].w+ix*BRICK_STRIDE_Y*BRICK_STRIDE_Z;
            real2 tu00 = make_real2(0), tu10 = make_real2(0), tu01 = make_real2(0), tu20 = make_real2(0), tu11 = make_real2(0), tu02 = make_real2(0);
            real tu30 = 0, tu21 = 0, tu12 = 0, tu03 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                real2 t0 = make_real2(0), t1 = make_real2(0), t2 = make_real2(0);
                real t3 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    const real2 value = brickData[start+iy*BRICK_STRIDE_Z+iz];
                    t0 += value*z.v[0][iz];
                    t1 += value*z.v[1][iz];
                    t2 += value*z.v[2][iz];
                    t3 += (value.x+value.y)*z.v[3][iz];
                }
                tu00 += t0*y.v[0][iy];
                tu10 += t0*y.v[1][iy];
                tu01 += t1*y.v[0][iy];
                tu20 += t0*y.v[2][iy];
                tu11 += t1*y.v[1][iy];
                tu02 += t2*y.v[0][iy];
                tu30 += (t0.x+t0.y)*y.v[3][iy];
                tu21 += (t1.x+t1.y)*y.v[2][iy];
                tu12 += (t2.x+t2.y)*y.v[1][iy];
                tu03 += t3*y.v[0][iy];
            }
            const real2 low2[6] = {tu00, tu10, tu01, tu20, tu11, tu02};
            for (int i = 0; i < 6; i++) {
                sums.v[2*i] = low2[i].x;
                sums.v[2*i+1] = low2[i].y;
            }
            sums.v[12] = tu30;
            sums.v[13] = tu21;
            sums.v[14] = tu12;
            sums.v[15] = tu03;
        }, [&](int index, const PlaneSums<16>* sums) {
            const int atom = brickAtoms[index];
            const StencilWindow<3> x(STENCILS, index, 0);
            real2 p[10];
            real q[10];
            for (int i = 0; i < 10; i++) {
                p[i] = make_real2(0);
                q[i] = 0;
            }
            for (int ix = 0; ix < PME_ORDER; ix++) {
                const PlaneSums<16> tu = sums[ix];
                const real2 tu00 = make_real2(tu.v[0], tu.v[1]), tu10 = make_real2(tu.v[2], tu.v[3]), tu01 = make_real2(tu.v[4], tu.v[5]);
                const real2 tu20 = make_real2(tu.v[6], tu.v[7]), tu11 = make_real2(tu.v[8], tu.v[9]), tu02 = make_real2(tu.v[10], tu.v[11]);
                p[0] += tu00*x.v[0][ix];
                p[1] += tu00*x.v[1][ix];
                p[2] += tu10*x.v[0][ix];
                p[3] += tu01*x.v[0][ix];
                p[4] += tu00*x.v[2][ix];
                p[5] += tu20*x.v[0][ix];
                p[6] += tu02*x.v[0][ix];
                p[7] += tu10*x.v[1][ix];
                p[8] += tu01*x.v[1][ix];
                p[9] += tu11*x.v[0][ix];
                q[0] += (tu00.x+tu00.y)*x.v[3][ix];
                q[1] += tu.v[12]*x.v[0][ix];
                q[2] += tu.v[15]*x.v[0][ix];
                q[3] += (tu10.x+tu10.y)*x.v[2][ix];
                q[4] += (tu01.x+tu01.y)*x.v[2][ix];
                q[5] += (tu20.x+tu20.y)*x.v[1][ix];
                q[6] += tu.v[13]*x.v[0][ix];
                q[7] += (tu02.x+tu02.y)*x.v[1][ix];
                q[8] += tu.v[14]*x.v[0][ix];
                q[9] += (tu11.x+tu11.y)*x.v[1][ix];
            }
            STORE_POTENTIAL(phid, atom, 0, 0);
            STORE_POTENTIAL(phip, atom, 0, 0);
            for (int i = 1; i < 10; i++) {
                STORE_POTENTIAL(phid, atom, i, p[i].x);
                STORE_POTENTIAL(phip, atom, i, p[i].y);
            }
            for (int i = 0; i < 10; i++) {
                STORE_POTENTIAL(phidp, atom, i, p[i].x+p[i].y);
                STORE_POTENTIAL(phidp, atom, 10+i, q[i]);
            }
        });
    }
}
#endif

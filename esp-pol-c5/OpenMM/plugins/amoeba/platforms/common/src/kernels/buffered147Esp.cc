// Cubic two-species P5 mesh for the periodic AMOEBA buffered 14-7 potential.

DEVICE int buffered147Species(int type) {
    return (type == BUFFERED147_TYPE0 ? 0 : (type == BUFFERED147_TYPE1 ? 1 : -1));
}

#ifdef BUFFERED147_WINDOW_SUBCELLS
#define BUFFERED147_WINDOW_ARGUMENT , GLOBAL const float* RESTRICT window
#define BUFFERED147_WINDOW_VALUE , window
#else
#define BUFFERED147_WINDOW_ARGUMENT
#define BUFFERED147_WINDOW_VALUE
#endif

DEVICE void buffered147Stencil(real position, int* nodes, real* weights, real* derivatives BUFFERED147_WINDOW_ARGUMENT) {
    const real fraction = (real) (position * (mixed) BUFFERED147_INV_BOX);
    const real coordinate = (fraction - floor(fraction)) * BUFFERED147_GRID;
    const int center = (int) floor(coordinate + (real) 0.5);
    for (int i = 0; i < 5; i++) {
        nodes[i] = (center + i - 2 + BUFFERED147_GRID) % BUFFERED147_GRID;
        const real distance = (coordinate - center) - (i - 2);
#ifdef BUFFERED147_WINDOW_SUBCELLS
        const real scaled = (distance + (real) 2.5) * BUFFERED147_WINDOW_SUBCELLS;
        const int cell = max(0, min(5*BUFFERED147_WINDOW_SUBCELLS-1, (int) floor(scaled)));
        const real local = scaled - cell - (real) 0.5;
        GLOBAL const float* coefficients = window + cell*(BUFFERED147_WINDOW_DEGREE+1);
        real value = coefficients[BUFFERED147_WINDOW_DEGREE];
        real derivative = 0;
        for (int power = BUFFERED147_WINDOW_DEGREE-1; power >= 0; --power) {
            derivative = derivative*local + value;
            value = value*local + coefficients[power];
        }
        weights[i] = value;
        derivatives[i] = derivative*BUFFERED147_WINDOW_SUBCELLS;
#else
        // Reflect the centered cardinal order-5 B-spline to its left half.
        const real a = (real) 2.5 - fabs(distance);
        const real b = (a > (real) 1 ? a - (real) 1 : (real) 0);
        const real c = (a > (real) 2 ? a - (real) 2 : (real) 0);
        const real a2 = a*a, b2 = b*b, c2 = c*c;
        weights[i] = (a2*a2 - 5*b2*b2 + 10*c2*c2) * (real) (1.0/24.0);
        const real sign = (distance > 0 ? (real) -1 : (distance < 0 ? (real) 1 : (real) 0));
        derivatives[i] = sign * (a2*a - 5*b2*b + 10*c2*c) * (real) (1.0/6.0);
#endif
    }
}

KERNEL void buffered147Spread(GLOBAL const real4* RESTRICT posq, GLOBAL const int* RESTRICT atomType,
        GLOBAL real* RESTRICT grid0, GLOBAL real* RESTRICT grid1 BUFFERED147_WINDOW_ARGUMENT) {
    for (int atom = GLOBAL_ID; atom < BUFFERED147_NUM_ATOMS; atom += GLOBAL_SIZE) {
        const int species = buffered147Species(atomType[atom]);
        if (species < 0)
            continue;
        const real4 position = posq[atom];
        int ix[5], iy[5], iz[5];
        real wx[5], wy[5], wz[5], unused[5];
        buffered147Stencil(position.x, ix, wx, unused BUFFERED147_WINDOW_VALUE);
        buffered147Stencil(position.y, iy, wy, unused BUFFERED147_WINDOW_VALUE);
        buffered147Stencil(position.z, iz, wz, unused BUFFERED147_WINDOW_VALUE);
        GLOBAL real* grid = (species == 0 ? grid0 : grid1);
        for (int x = 0; x < 5; x++)
            for (int y = 0; y < 5; y++) {
                const int base = (ix[x]*BUFFERED147_GRID + iy[y])*BUFFERED147_GRID;
                const real wxy = wx[x]*wy[y];
                for (int z = 0; z < 5; z++)
                    ATOMIC_ADD(&grid[base + iz[z]], wxy*wz[z]);
            }
    }
}

KERNEL void buffered147Convolve(GLOBAL real2* RESTRICT spectrum0, GLOBAL real2* RESTRICT spectrum1,
        GLOBAL const float* RESTRICT influence00, GLOBAL const float* RESTRICT influence01,
        GLOBAL const float* RESTRICT influence11, int spectrumCount) {
    for (int i = GLOBAL_ID; i < spectrumCount; i += GLOBAL_SIZE) {
        const real2 rho0 = spectrum0[i], rho1 = spectrum1[i];
        const float g00 = influence00[i], g01 = influence01[i], g11 = influence11[i];
        spectrum0[i].x = g00*rho0.x + g01*rho1.x;
        spectrum0[i].y = g00*rho0.y + g01*rho1.y;
        spectrum1[i].x = g01*rho0.x + g11*rho1.x;
        spectrum1[i].y = g01*rho0.y + g11*rho1.y;
    }
}

DEVICE void buffered147AccumulateForce(GLOBAL mm_ulong* forces, int atom, mixed x, mixed y, mixed z) {
    ATOMIC_ADD(&forces[atom], (mm_ulong) (mm_long) (x * (mixed) 4294967296.0));
    ATOMIC_ADD(&forces[atom+BUFFERED147_PADDED_ATOMS], (mm_ulong) (mm_long) (y * (mixed) 4294967296.0));
    ATOMIC_ADD(&forces[atom+2*BUFFERED147_PADDED_ATOMS], (mm_ulong) (mm_long) (z * (mixed) 4294967296.0));
}

KERNEL void buffered147Gather(GLOBAL const real4* RESTRICT posq, GLOBAL const int* RESTRICT atomType,
        GLOBAL const real* RESTRICT grid0, GLOBAL const real* RESTRICT grid1,
        GLOBAL mm_ulong* RESTRICT forces, GLOBAL mixed* RESTRICT energyBuffer,
        int includeForces, int includeEnergy BUFFERED147_WINDOW_ARGUMENT) {
    mixed energy = 0;
    for (int atom = GLOBAL_ID; atom < BUFFERED147_NUM_ATOMS; atom += GLOBAL_SIZE) {
        const int species = buffered147Species(atomType[atom]);
        if (species < 0)
            continue;
        const real4 position = posq[atom];
        int ix[5], iy[5], iz[5];
        real wx[5], wy[5], wz[5], dx[5], dy[5], dz[5];
        buffered147Stencil(position.x, ix, wx, dx BUFFERED147_WINDOW_VALUE);
        buffered147Stencil(position.y, iy, wy, dy BUFFERED147_WINDOW_VALUE);
        buffered147Stencil(position.z, iz, wz, dz BUFFERED147_WINDOW_VALUE);
        GLOBAL const real* grid = (species == 0 ? grid0 : grid1);
        mixed fx = 0, fy = 0, fz = 0;
        for (int x = 0; x < 5; x++)
            for (int y = 0; y < 5; y++) {
                const int base = (ix[x]*BUFFERED147_GRID + iy[y])*BUFFERED147_GRID;
                const mixed wxy = (mixed) wx[x]*wy[y];
                const mixed dxy = (mixed) dx[x]*wy[y];
                const mixed dyx = (mixed) wx[x]*dy[y];
                for (int z = 0; z < 5; z++) {
                    const mixed potential = grid[base + iz[z]];
                    if (includeEnergy)
                        energy += (mixed) 0.5*potential*wxy*wz[z];
                    if (includeForces) {
                        fx += potential*dxy*wz[z];
                        fy += potential*dyx*wz[z];
                        fz += potential*wxy*dz[z];
                    }
                }
            }
        if (includeForces) {
            const mixed scale = -(mixed) BUFFERED147_GRID_SCALE;
            buffered147AccumulateForce(forces, atom, scale*fx, scale*fy, scale*fz);
        }
    }
    if (includeEnergy)
        energyBuffer[GLOBAL_ID] += energy;
}

KERNEL void buffered147InvertAtomIndex(GLOBAL const int* RESTRICT deviceToOriginal,
        GLOBAL int* RESTRICT originalToDevice) {
    for (int atom = GLOBAL_ID; atom < BUFFERED147_NUM_ATOMS; atom += GLOBAL_SIZE)
        originalToDevice[deviceToOriginal[atom]] = atom;
}

KERNEL void buffered147SubtractExclusions(GLOBAL const real4* RESTRICT posq,
        GLOBAL const int* RESTRICT atomType, GLOBAL const int2* RESTRICT exclusions,
        GLOBAL const int* RESTRICT originalToDevice, GLOBAL const mixed* RESTRICT parameters,
        int numExclusions, GLOBAL mm_ulong* RESTRICT forces, GLOBAL mixed* RESTRICT energyBuffer,
        int includeForces, int includeEnergy) {
    mixed energy = 0;
    for (int i = GLOBAL_ID; i < numExclusions; i += GLOBAL_SIZE) {
        const int2 pair = exclusions[i];
        const int atom1 = originalToDevice[pair.x], atom2 = originalToDevice[pair.y];
        const int species1 = buffered147Species(atomType[atom1]);
        const int species2 = buffered147Species(atomType[atom2]);
        if (species1 < 0 || species2 < 0)
            continue;
        const real4 pos1 = posq[atom1], pos2 = posq[atom2];
        mixed x = (mixed) pos1.x - pos2.x, y = (mixed) pos1.y - pos2.y, z = (mixed) pos1.z - pos2.z;
        x -= (mixed) BUFFERED147_BOX*floor(x*(mixed) BUFFERED147_INV_BOX + (mixed) 0.5);
        y -= (mixed) BUFFERED147_BOX*floor(y*(mixed) BUFFERED147_INV_BOX + (mixed) 0.5);
        z -= (mixed) BUFFERED147_BOX*floor(z*(mixed) BUFFERED147_INV_BOX + (mixed) 0.5);
        const mixed r2 = x*x + y*y + z*z;
        const mixed invCutoff = (mixed) BUFFERED147_INV_CUTOFF;
        const mixed scaledR2 = r2*invCutoff*invCutoff;
        // OO, OH, HH are indexed by the sum of the two species indices.
        GLOBAL const mixed* p = parameters + (BUFFERED147_RADIAL_DEGREE+3)*(species1+species2);
        mixed value, radialDerivativeOverR;
        if (scaledR2 < 1) {
            const mixed u = scaledR2 - 1;
#if BUFFERED147_RADIAL_DEGREE == 5
            value = p[2] + u*(p[3] + u*(p[4] + u*(p[5] + u*(p[6] + u*p[7]))));
            radialDerivativeOverR = 2*invCutoff*invCutoff*
                    (p[3] + u*(2*p[4] + u*(3*p[5] + u*(4*p[6] + u*5*p[7]))));
#else
            value = p[2] + u*(p[3] + u*(p[4] + u*p[5]));
            radialDerivativeOverR = 2*invCutoff*invCutoff*(p[3] + u*(2*p[4] + u*3*p[5]));
#endif
        }
        else {
            // Beyond the split radius the long kernel is the full potential.
            const mixed r = sqrt(r2);
            const mixed rho = r/p[0];
            const mixed rho2 = rho*rho;
            const mixed rho6 = rho2*rho2*rho2;
            const mixed denominator = rho6*rho + (mixed) 0.12;
            const mixed reciprocal = (mixed) 1.12/denominator;
            const mixed b = (mixed) 1.07/(rho + (mixed) 0.07);
            const mixed b2 = b*b;
            const mixed prefactor = p[1]*b*b2*b2*b2;
            value = prefactor*(reciprocal - 2);
            radialDerivativeOverR = -7*(value/(rho + (mixed) 0.07)
                + prefactor*reciprocal*rho6/denominator)/(p[0]*r);
        }
        if (includeEnergy)
            energy -= value;
        if (includeForces) {
            // Subtract the physical nearest-image force of the long kernel.
            const mixed fx = radialDerivativeOverR*x, fy = radialDerivativeOverR*y, fz = radialDerivativeOverR*z;
            buffered147AccumulateForce(forces, atom1, fx, fy, fz);
            buffered147AccumulateForce(forces, atom2, -fx, -fy, -fz);
        }
    }
    if (includeEnergy)
        energyBuffer[GLOBAL_ID] += energy;
}

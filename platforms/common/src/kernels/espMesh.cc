// Evaluate the released centered assignment polynomial and its analytic derivative.
// Using the same constant grid translation in spreading and gathering cancels its FFT phase.
__constant__ real espWindowCoefficients[] = {WINDOW_COEFFICIENTS};

DEVICE void espWindow(real3 dr, real3* values, real3* derivatives) {
    const real3 x = dr-make_real3((real) 0.5);
    for (int lane = 0; lane < PME_ORDER; ++lane) {
        real3 value = make_real3(espWindowCoefficients[WINDOW_DEGREE*PME_ORDER+lane]);
        real3 derivative = make_real3(0);
        for (int j = WINDOW_DEGREE-1; j >= 0; --j) {
            derivative = derivative*x+value;
            value = value*x+make_real3(espWindowCoefficients[j*PME_ORDER+lane]);
        }
        values[lane] = value;
        if (derivatives != 0)
            derivatives[lane] = derivative;
    }
}

#ifdef USE_ESP_COULOMB_SPREAD
DEVICE real3 espWindowLane(real3 dr, int lane) {
    const real3 x = dr-make_real3((real) 0.5);
    real3 value = make_real3(espWindowCoefficients[WINDOW_DEGREE*PME_ORDER+lane]);
    #pragma unroll
    for (int j = WINDOW_DEGREE-1; j >= 0; --j)
        value = value*x+make_real3(espWindowCoefficients[j*PME_ORDER+lane]);
    return value;
}
#endif

KERNEL void applyEspInfluence(GLOBAL real2* RESTRICT spectrum, GLOBAL const real* RESTRICT influence,
        GLOBAL mixed* RESTRICT energyBuffer, int includeEnergy) {
    const int nz = GRID_SIZE_Z/2+1;
    mixed energy = 0;
    for (int i = GLOBAL_ID; i < GRID_SIZE_X*GRID_SIZE_Y*nz; i += GLOBAL_SIZE) {
        real2 value = spectrum[i];
        real weight = influence[i];
        if (includeEnergy) {
            int kz = i%nz;
            real multiplicity = (kz == 0 || 2*kz == GRID_SIZE_Z ? 0.5f : 1.0f);
            energy += multiplicity*weight*((mixed) value.x*value.x+(mixed) value.y*value.y);
        }
        spectrum[i] = make_real2(weight*value.x, weight*value.y);
    }
    if (includeEnergy) {
#if defined(USE_PME_STREAM) && !defined(USE_LJPME)
        energyBuffer[GLOBAL_ID] = energy;
#else
        energyBuffer[GLOBAL_ID] += energy;
#endif
    }
}

// Rebuild the stored multiplier on the reciprocal stream only when the box changes.
// The radial transforms, Nyquist projection and window deconvolution use double precision.
#ifndef USE_LJPME
__constant__ double espChargeTransform[] = {ESP_CHARGE_FOURIER};
#endif

DEVICE double espRadialTransform(int mx, int my, int mz, double4 a, double4 b, double4 c,
        GLOBAL const double* RESTRICT samples) {
    double kx = mx*a.x+my*b.x+mz*c.x;
    double ky = mx*a.y+my*b.y+mz*c.y;
    double kz = mx*a.z+my*b.z+mz*c.z;
    double k2 = kx*kx+ky*ky+kz*kz;
    double q2 = k2*(ESP_CUTOFF*ESP_CUTOFF);
#ifdef USE_LJPME
    double index = 128.0*sqrt(q2);
    int j = (int) index;
    double f = index-j;
    double v0 = samples[j == 0 ? 1 : j-1], v1 = samples[j], v2 = samples[j+1], v3 = samples[j+2];
    double value = v1+0.5*f*(v2-v0+f*(2*v0-5*v1+4*v2-v3+f*(3*(v1-v2)+v3-v0)));
    return -value/(ESP_CUTOFF*ESP_CUTOFF*ESP_CUTOFF);
#else
    if (k2 == 0 || q2 > 14.471*14.471)
        return 0;
    double t = 2*q2/(14.471*14.471)-1;
    double b1 = 0, b2 = 0;
    for (int j = ESP_FOURIER_SIZE-1; j > 0; --j) {
        double next = 2*t*b1-b2+espChargeTransform[j];
        b2 = b1;
        b1 = next;
    }
    return (6.2831853071795864769/k2)*(espChargeTransform[0]+t*b1-b2);
#endif
}

KERNEL void buildEspInfluence(GLOBAL real* RESTRICT influence, GLOBAL const double* RESTRICT moduli,
        double4 a, double4 b, double4 c, double invVolume, GLOBAL const double* RESTRICT samples) {
    const int nz = GRID_SIZE_Z/2+1;
    for (int i = GLOBAL_ID; i < GRID_SIZE_X*GRID_SIZE_Y*nz; i += GLOBAL_SIZE) {
        int iz = i%nz, iy = (i/nz)%GRID_SIZE_Y, ix = i/(nz*GRID_SIZE_Y);
        int mx = (ix <= GRID_SIZE_X/2 ? ix : ix-GRID_SIZE_X);
        int my = (iy <= GRID_SIZE_Y/2 ? iy : iy-GRID_SIZE_Y);
        double value = espRadialTransform(mx, my, iz, a, b, c, samples);
        // On a self-conjugate z plane, averaging the two stored signs also handles
        // tilted boxes when a Nyquist coordinate cannot be negated in the mesh.
        if (iz == 0 || 2*iz == GRID_SIZE_Z) {
            int rx = (2*ix == GRID_SIZE_X ? mx : -mx);
            int ry = (2*iy == GRID_SIZE_Y ? my : -my);
            if (rx != mx || ry != my)
                value = 0.5*(value+espRadialTransform(rx, ry, iz, a, b, c, samples));
        }
        influence[i] = (real) (value*moduli[ix]*moduli[GRID_SIZE_X+iy]*moduli[GRID_SIZE_X+GRID_SIZE_Y+iz]*invVolume);
    }
}

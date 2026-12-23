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

// CUDA mixed precision only. Coefficients fitted to the high-precision water reference precede
// this source. Keep the analytic fallback out of the short FP32 pair path.
#define HIPPO_WATER_DAMPING
#define HIPPO_DAMPING_FUNCTION(name) static __device__ __noinline__ void name##Accurate

DEVICE bool hippoWaterInterval(float r, float ai, float aj, float oxygen, float hydrogen,
                               int* i, int* j, int* bin, float* t) {
    if (!(r >= 5.0f/64 && r < 46.0f/64) || (ai != oxygen && ai != hydrogen) ||
            (aj != oxygen && aj != hydrogen))
        return false;
    float u = 64*r;
    int index = (int) u;
    *i = (ai == hydrogen);
    *j = (aj == hydrogen);
    *bin = index-5;
    *t = u-(index+0.5f);
    return true;
}

// The host generator stores 2 point tables (5 outputs), 3 density-pair
// tables (6 overlap and 2 dispersion outputs), then 3 Pauli tables (6 outputs).
// Every type has 41 intervals. Each output stores eight coefficients and the residual of the constant term.
#define HIPPO_WATER_PAIR_OFFSET (2*41*9*5)
#define HIPPO_WATER_PAULI_OFFSET (HIPPO_WATER_PAIR_OFFSET+3*41*9*8)

DEVICE const unsigned int* hippoWaterRow(int offset, int type, int bin, int outputs) {
    return hippoWaterBits+offset+(41*type+bin)*9*outputs;
}

DEVICE float hippoWaterFactor(const unsigned int* row, int outputs, int channel, float t) {
    float value = __uint_as_float(row[7*outputs+channel]);
    #pragma unroll
    for (int k = 6; k >= 1; k--)
        value = fmaf(t, value, __uint_as_float(row[k*outputs+channel]));
    // Keep the small rounding residual when the damping factor is close to one.
    float lower = fmaf(t, value, __uint_as_float(row[8*outputs+channel]));
    return __uint_as_float(row[channel])+lower;
}

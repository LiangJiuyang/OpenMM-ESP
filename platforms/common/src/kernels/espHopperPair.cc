// Ordinary pairs are masked by coulombLennardJones at the physical cutoff.
// In s=1-(r/rc)^2, t=s+beta*s^2 has unit slope at the cutoff.
real FAR_VALUE, FAR_FORCE;
{
    const float s = fmaf(-r2, INV_CUTOFF_SQUARED, 1.0f);
    const float t = fmaf(s*s, PAIR_BETA, s);
    const float g[] = {PAIR_GRADIENT};
    float tail = g[GRADIENT_DEGREE];
    #pragma unroll
    for (int j = GRADIENT_DEGREE-1; j >= TAIL_INDEX; --j)
        tail = fmaf(t, tail, g[j]);
    float gradient = tail;
    #pragma unroll
    for (int j = TAIL_INDEX-1; j >= 0; --j)
        gradient = fmaf(t, gradient, g[j]);
#if FOLD_FORCE_SCALE
    FAR_FORCE = ((-2.0f*INV_CUTOFF_POWER*INV_CUTOFF_SQUARED)*r2)*gradient;
#else
    // At extreme cutoffs the product of the constants can overflow or underflow
    // even when the dimensionless squared radius and the final force are finite.
    const double z = (double) r2*INV_CUTOFF_SQUARED;
    FAR_FORCE = (float) ((-2.0*z*gradient)*INV_CUTOFF_POWER);
#endif

    // Both quantities use the same high-order part of the gradient. If only
    // forces are requested, the CUDA compiler drops the entire value calculation.
    const float a[] = {VALUE_OFFSET}, b[] = {VALUE_SCALE};
    float offset = a[OFFSET_DEGREE], scale = b[SCALE_DEGREE];
    #pragma unroll
    for (int j = OFFSET_DEGREE-1; j >= 0; --j)
        offset = fmaf(s, offset, a[j]);
    #pragma unroll
    for (int j = SCALE_DEGREE-1; j >= 0; --j)
        scale = fmaf(s, scale, b[j]);
    const float residual = fmaf(tail, scale, offset);
    // The residual has weight (1-s)*s^(p+1). The Taylor coefficients below
    // are those of the bare interaction and the anchor fixes the value at r=0.
    float value = fmaf(r2*INV_CUTOFF_SQUARED, residual, VALUE_ANCHOR);
#if CONTINUITY_ORDER == 3
    value = fmaf(s, value, VALUE_C3);
#endif
    value = fmaf(s, value, VALUE_C2);
    value = fmaf(s, value, VALUE_C1);
#if FUSE_ENERGY_SCALE
    // Round the addition of the cutoff value in energy units.
    FAR_VALUE = fmaf(s, value*INV_CUTOFF_POWER, INV_CUTOFF_POWER);
#else
    FAR_VALUE = INV_CUTOFF_POWER*fmaf(s, value, 1.0f);
#endif
}

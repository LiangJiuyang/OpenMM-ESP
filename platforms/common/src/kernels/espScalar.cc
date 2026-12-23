// H'(z) = G(u), with z=(r/rc)^2 and the same quadratic coordinate for both channels.
real FAR_VALUE, FAR_FORCE;
{
    const double g[] = {GRADIENT_COEFFICIENTS};
    const double q[] = {PRIMITIVE_COEFFICIENTS};
    const double z = min((double) r2*INV_CUTOFF_SQUARED, 1.0);
    const double u = (1-z)*(1+MAP_ALPHA*z);
    const double du = (MAP_ALPHA-1)-(2*MAP_ALPHA)*z;

    // H(z) = 1 + du(z)*Q(u) - du(1)*Q(0). Factor at the cutoff to avoid cancellation.
    double integral = q[GRADIENT_DEGREE];
    #pragma unroll
    for (int j = GRADIENT_DEGREE-1; j >= 1; --j)
        integral = q[j]+u*integral;
    const double value = (1+(1-z)*(2*MAP_ALPHA*q[0]))+(du*u)*integral;
    FAR_VALUE = (real) (value*INV_CUTOFF_POWER);
#ifdef USE_DOUBLE_PRECISION
    double gradient = g[GRADIENT_DEGREE];
    #pragma unroll
    for (int j = GRADIENT_DEGREE-1; j >= 0; --j)
        gradient = g[j]+u*gradient;
#else
    // Match the cutoff Taylor coefficients of G through order p-1 and its
    // value at the origin in FP64. The FP32 correction is multiplied by
    // u^p*(1-u), so rounding its coefficients preserves both constraints.
    double tail = 0;
    float correction = 0;
    #pragma unroll
    for (int j = GRADIENT_DEGREE; j > CONTINUITY_ORDER; --j) {
        tail += g[j];
        correction = (float) u*correction-(float) tail;
    }
    double gradient = (g[CONTINUITY_ORDER]+tail)+(1-u)*(double) correction;
    #pragma unroll
    for (int j = CONTINUITY_ORDER-1; j >= 0; --j)
        gradient = g[j]+u*gradient;
#endif
    FAR_FORCE = (real) ((-2*z*INV_CUTOFF_POWER)*gradient);
}

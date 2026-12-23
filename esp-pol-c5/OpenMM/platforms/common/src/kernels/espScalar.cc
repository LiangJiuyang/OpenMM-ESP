// The far scalar and -r dM/dr come from the same Chebyshev polynomial in z=(r/rc)^2.
real FAR_VALUE, FAR_FORCE;
{
    const double coefficients[] = {SCALAR_COEFFICIENTS};
    const double z = min((double) r2*INV_CUTOFF_SQUARED, 1.0);
    const double t = 2*z-1;
    double b1 = 0, b2 = 0, d1 = 0, d2 = 0;
    for (int i = SCALAR_DEGREE; i > 0; --i) {
        double b = 2*t*b1-b2+coefficients[i];
        double d = 2*t*d1-d2+2*b1;
        b2 = b1;
        b1 = b;
        d2 = d1;
        d1 = d;
    }
    FAR_VALUE = (real) ((coefficients[0]+t*b1-b2)*INV_CUTOFF_POWER);
    FAR_FORCE = (real) (-4*z*(b1+t*d1-d2)*INV_CUTOFF_POWER);
}

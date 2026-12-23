// The fitted potential and gradient share their cutoff Taylor terms and
// radial coordinate. The FP32 residual vanishes at both endpoints.
real FAR_VALUE, FAR_FORCE;
{
    const float gr[] = {GRAD_RESIDUAL}, hr[] = {VALUE_RESIDUAL};
#if COMPENSATE_ENDPOINTS
    const float z = min(r2*INV_CUTOFF_SQUARED, 1.0f);
    const float zError = fmaf(r2, INV_CUTOFF_SQUARED, -z);
    const float zl = (z == 1.0f ? min(zError, 0.0f) : zError);
    const float s = 1.0f-z;
    const float sl = ((1.0f-s)-z)-zl;
    const float sf = s;
#else
    const double z = min((double) r2*INV_CUTOFF_SQUARED, 1.0);
    const double s = 1-z;
    const float sf = (float) s;
#endif
    // Three interleaved Horner chains shorten the dependency on s.
    const float s3 = sf*sf*sf;
    float gc[3] = {0, 0, 0}, hc[3] = {0, 0, 0};
    #pragma unroll
    for (int j = (RESIDUAL_SIZE-1)/3; j >= 0; --j) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (3*j+k < RESIDUAL_SIZE) {
                gc[k] = gr[3*j+k]+s3*gc[k];
                hc[k] = hr[3*j+k]+s3*hc[k];
            }
        }
    }
    const float g = gc[0]+sf*(gc[1]+sf*gc[2]);
    const float h = hc[0]+sf*(hc[1]+sf*hc[2]);
#if COMPENSATE_ENDPOINTS
    // Keep the rounding error of the low-degree endpoint terms. The first
    // product and addition round separately so their errors can be recovered.
    auto mulAdd = [](float x, float xl, float y, float yl, float b, float bl) {
        float product = __fmul_rn(x, y);
        float sum = __fadd_rn(product, b);
        float delta = sum-b;
        float sumError = (b-(sum-delta))+(product-delta);
        float low = (fmaf(x, y, -product)+sumError)+(x*yl+xl*y+bl);
        return make_float2(sum, low);
    };
    const float ga = (float) GRAD_ANCHOR, ha = (float) VALUE_ANCHOR;
    float2 gradient = mulAdd(z, zl, g, 0, ga, (float) (GRAD_ANCHOR-(double) ga));
    float2 value = mulAdd(z, zl, h, 0, ha, (float) (VALUE_ANCHOR-(double) ha));
#if CONTINUITY_ORDER == 3
    gradient = mulAdd(s, sl, gradient.x, gradient.y, GRAD_C2, 0);
    value = mulAdd(s, sl, value.x, value.y, VALUE_C3, 0);
#endif
    gradient = mulAdd(s, sl, gradient.x, gradient.y, GRAD_C1, 0);
    gradient = mulAdd(s, sl, gradient.x, gradient.y, GRAD_C0, 0);
    value = mulAdd(s, sl, value.x, value.y, VALUE_C2, 0);
    value = mulAdd(s, sl, value.x, value.y, VALUE_C1, 0);
    value = mulAdd(s, sl, value.x, value.y, 1.0f, 0);
    const float scaled = __fmul_rn(value.x, INV_CUTOFF_POWER);
    FAR_VALUE = __fadd_rn(scaled, fmaf(value.y, INV_CUTOFF_POWER, fmaf(value.x, INV_CUTOFF_POWER, -scaled)));
    const float zg = __fmul_rn(z, gradient.x);
    const float zgl = fmaf(z, gradient.x, -zg)+fmaf(z, gradient.y, zl*gradient.x);
    const float scale = -2.0f*INV_CUTOFF_POWER;
    const float f = __fmul_rn(zg, scale);
    FAR_FORCE = __fadd_rn(f, fmaf(zgl, scale, fmaf(zg, scale, -f)));
#else
    double gTail = GRAD_ANCHOR+z*g;
    double hTail = VALUE_ANCHOR+z*h;
#if CONTINUITY_ORDER == 3
    gTail = GRAD_C2+s*gTail;
    hTail = VALUE_C3+s*hTail;
#endif
    const double gradient = GRAD_C0+s*(GRAD_C1+s*gTail);
    const double value = 1+s*(VALUE_C1+s*(VALUE_C2+s*hTail));
    FAR_VALUE = (real) (value*INV_CUTOFF_POWER);
    FAR_FORCE = (real) ((-2*z*INV_CUTOFF_POWER)*gradient);
#endif
}

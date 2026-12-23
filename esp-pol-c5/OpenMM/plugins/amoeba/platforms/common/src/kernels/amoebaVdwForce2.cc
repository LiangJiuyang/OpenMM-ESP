{
#ifdef USE_CUTOFF
    unsigned int includeInteraction = (!isExcluded && r2 < CUTOFF_SQUARED);
#else
    unsigned int includeInteraction = (!isExcluded);
#endif
    real tempForce = 0.0f;
    float2 pairSigmaEpsilon = sigmaEpsilon[atomType1+atomType2*NUM_TYPES];
    real sigma = pairSigmaEpsilon.x;
    real epsilon = pairSigmaEpsilon.y * scaleFactor1 * scaleFactor2;
    real softcore = 0.0f;
#if VDW_ALCHEMICAL_METHOD == 1
    if (isAlchemical1 != isAlchemical2) { 
#elif VDW_ALCHEMICAL_METHOD == 2 
    if (isAlchemical1 || isAlchemical2) {
#endif
#if VDW_ALCHEMICAL_METHOD != 0
       real lambda = vdwLambda[0];
       epsilon = epsilon * POW(lambda, (real) VDW_SOFTCORE_POWER);
       softcore = VDW_SOFTCORE_ALPHA * (1.0f - lambda) * (1.0f - lambda);
    }
#endif
#if POTENTIAL_FUNCTION == 1
    real pp1 = sigma / r;
    real pp2 = pp1 * pp1;
    real pp3 = pp2 * pp1;
    real pp6 = pp3 * pp3;
    real pp12 = pp6 * pp6;
    real termEnergy = 4 * epsilon * (pp12 - pp6);
    real deltaE = -24 * epsilon * (2*pp12 - pp6) / r;
#else
    real dhal = 0.07f;
    real ghal = 0.12f;
    real dhal1 = 1.07f;
    real ghal1 = 1.12f;
    real rho = r / sigma;
    real rho2 = rho * rho;
    real rho6 = rho2 * rho2 * rho2;
    real rhoplus = rho + dhal;
    real rhodec2 = rhoplus * rhoplus;
    real rhodec = rhodec2 * rhodec2 * rhodec2;
    real s1 = 1.0f / (softcore + rhodec * rhoplus);
    real s2 = 1.0f / (softcore + rho6 * rho + ghal);
    real point72 = dhal1 * dhal1;
    real t1 = dhal1 * point72 * point72 * point72 * s1;
    real t2 = ghal1 * s2;
    real t2min = t2 - 2.0f;
    real dt1 = -7.0f * rhodec * t1 * s1;
    real dt2 = -7.0f * rho6 * t2 * s2;
    real termEnergy = epsilon * t1 * t2min;
    real deltaE = epsilon * (dt1 * t2min + t1 * dt2) / sigma;
#endif
#if USE_BUFFERED147_ESP
    // The reciprocal mesh supplies the smooth complementary potential.
    const int pairGroup = (atomType1 != BUFFERED147_ESP_TYPE0) + (atomType2 != BUFFERED147_ESP_TYPE0);
    const real c0 = (real) (pairGroup == 0 ? BUFFERED147_ESP_C00 : (pairGroup == 1 ? BUFFERED147_ESP_C10 : BUFFERED147_ESP_C20));
    const real c1 = (real) (pairGroup == 0 ? BUFFERED147_ESP_C01 : (pairGroup == 1 ? BUFFERED147_ESP_C11 : BUFFERED147_ESP_C21));
    const real c2 = (real) (pairGroup == 0 ? BUFFERED147_ESP_C02 : (pairGroup == 1 ? BUFFERED147_ESP_C12 : BUFFERED147_ESP_C22));
    const real c3 = (real) (pairGroup == 0 ? BUFFERED147_ESP_C03 : (pairGroup == 1 ? BUFFERED147_ESP_C13 : BUFFERED147_ESP_C23));
    const real invCutoff2 = (real) (1.0 / (BUFFERED147_ESP_CUTOFF * BUFFERED147_ESP_CUTOFF));
    const real z = r2 * invCutoff2 - (real) 1.0;
#if BUFFERED147_ESP_SCALAR_SMOOTHNESS == 5
    const real c4 = (real) (pairGroup == 0 ? BUFFERED147_ESP_C04 : (pairGroup == 1 ? BUFFERED147_ESP_C14 : BUFFERED147_ESP_C24));
    const real c5 = (real) (pairGroup == 0 ? BUFFERED147_ESP_C05 : (pairGroup == 1 ? BUFFERED147_ESP_C15 : BUFFERED147_ESP_C25));
    termEnergy -= ((((c5*z + c4)*z + c3)*z + c2)*z + c1)*z + c0;
    deltaE -= ((((5*c5*z + 4*c4)*z + 3*c3)*z + 2*c2)*z + c1) * (2*r*invCutoff2);
#else
    termEnergy -= ((c3*z + c2)*z + c1)*z + c0;
    deltaE -= ((3*c3*z + 2*c2)*z + c1) * (2*r*invCutoff2);
#endif
#elif defined(USE_CUTOFF)
    if (r > TAPER_CUTOFF) {
        real x = r-TAPER_CUTOFF;
        real taper = 1+x*x*x*(TAPER_C3+x*(TAPER_C4+x*TAPER_C5));
        real dtaper = x*x*(3*TAPER_C3+x*(4*TAPER_C4+x*5*TAPER_C5));
        deltaE = termEnergy*dtaper + deltaE*taper;
        termEnergy *= taper;
    }
#endif
    tempEnergy += (includeInteraction ? termEnergy : 0);
    dEdR -= (includeInteraction ? deltaE*invR : 0);
}

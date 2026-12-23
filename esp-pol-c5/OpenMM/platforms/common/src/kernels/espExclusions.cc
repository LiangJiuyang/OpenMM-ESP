const float4 exclusionParams = PARAMS[index];
real3 delta = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z);
#if USE_PERIODIC
    APPLY_PERIODIC_TO_DELTA(delta)
#endif
real r2 = dot(delta, delta);
real energyCorrection = 0, forceCorrection = 0;
if (r2 < ESP_CUTOFF_SQUARED) {
    CHARGE_SCALAR
    energyCorrection -= exclusionParams.x*chargeFar;
    forceCorrection -= exclusionParams.x*chargeFarForce;
#if DO_LJPME
    DISPERSION_SCALAR
    const real c6 = 64*exclusionParams.y*exclusionParams.y*exclusionParams.y*exclusionParams.z;
    energyCorrection += c6*dispersionFar;
    forceCorrection += c6*dispersionFarForce;
#endif
}
else {
    const real invR = RSQRT(r2);
    energyCorrection = forceCorrection = -exclusionParams.x*invR;
#if DO_LJPME
    const real s = exclusionParams.y*invR*invR;
    const real dispersion = 64*s*s*s*exclusionParams.z;
    energyCorrection += dispersion;
    forceCorrection += 6*dispersion;
#endif
}
energy += energyCorrection;
real3 force1 = (r2 > 0 ? -forceCorrection/r2 : 0)*delta;
real3 force2 = -force1;

// The interaction between one pair of particles in HippoNonbondedForce.  This computes the same quantities as
// hippoInteraction.cc from the same inputs, but it never leaves the lab frame: permanent electrostatics, direct
// polarization, and repulsion all act on the same combinations of the moments, so their coefficients are added
// before any vector is formed.  With d = delta, the result has the form
//
//     force on 1  = -(cR*d + A1 + A2 + ...)       A1 = cD1*dipole1 + Q1*(cQ1*d - c3*dipole2 + c6*(Q2*d) - ...)
//     torque on 1 =  C + A1 x d + ...             A2 = cD2*dipole2 + Q2*(cQ2*d + c3*dipole1 + c6*(Q1*d) + ...)
//     torque on 2 = -C + A2 x d + ...
//
// The caller provides extrapolated1[] and extrapolated2[], the dipoles of the first MAX_EXTRAPOLATION_ORDER-1 orders.

const real qZZ1 = -qXX1-qYY1;
const real qZZ2 = -qXX2-qYY2;
const real3 qr1 = make_real3(qXX1*delta.x + qXY1*delta.y + qXZ1*delta.z,
                             qXY1*delta.x + qYY1*delta.y + qYZ1*delta.z,
                             qXZ1*delta.x + qYZ1*delta.y + qZZ1*delta.z);
const real3 qr2 = make_real3(qXX2*delta.x + qXY2*delta.y + qXZ2*delta.z,
                             qXY2*delta.x + qYY2*delta.y + qYZ2*delta.z,
                             qXZ2*delta.x + qYZ2*delta.y + qZZ2*delta.z);
const real dir = dot(dipole1, delta);
const real dkr = dot(dipole2, delta);
const real qir = dot(qr1, delta);
const real qkr = dot(qr2, delta);
const real uir = dot(inducedDipole1, delta);
const real ukr = dot(inducedDipole2, delta);

// These combinations multiply the radial functions of increasing order in both electrostatics and repulsion.

const real dik = dot(dipole1, dipole2);
const real qik = dot(qr1, qr2);
const real dkqiMinusDiqk = dot(dipole2, qr1) - dot(dipole1, qr2);
const real qiqk = 2*(qXY1*qXY2 + qXZ1*qXZ2 + qYZ1*qYZ2) + qXX1*qXX2 + qYY1*qYY2 + qZZ1*qZZ2;
const real pair3 = 2*(dkqiMinusDiqk+qiqk) - dir*dkr;
const real pair4 = dir*qkr - dkr*qir - 4*qik;
const real pair5 = qir*qkr;

// Get reciprocal distance terms for this interaction.

const real rInv2 = rInv*rInv;
const real rr1 = rInv;
const real rr3 = rr1*rInv2;
const real rr5 = 3*rr3*rInv2;
const real rr7 = 5*rr5*rInv2;
const real rr9 = 7*rr7*rInv2;
const real rr11 = 9*rr9*rInv2;
#if USE_HIPPO_ESP
const real invR5 = rr3*rInv2;
const real invR7 = invR5*rInv2;
const real invR9 = invR7*rInv2;
const real invR11 = invR9*rInv2;
#endif

// Compute damping factors for multipole interactions.

real fdampI1, fdampI3, fdampI5, fdampI7, fdampI9;
real fdampK1, fdampK3, fdampK5, fdampK7, fdampK9;
real fdampIK1, fdampIK3, fdampIK5, fdampIK7, fdampIK9, fdampIK11;
computeOverlapDampingFactors(alpha1, alpha2, r, &fdampI1, &fdampI3, &fdampI5, &fdampI7, &fdampI9, &fdampK1, &fdampK3, &fdampK5, &fdampK7, &fdampK9,
                             &fdampIK1, &fdampIK3, &fdampIK5, &fdampIK7, &fdampIK9, &fdampIK11);

#ifdef USE_CUBIC_TABLES
// The functions are the same as in the tables below.  They are followed by those for dispersion.
real radial[NUM_RADIAL_FUNCTIONS];
evaluateCubics(r*(real) CUBIC_SEGMENTS_PER_NM, radialTable, NUM_RADIAL_FUNCTIONS, radial);
const real bn0 = radial[0]*rInv;
const real bn1 = radial[1]*rr3;
const real bn2 = radial[2]*invR5;
const real bn3 = radial[3]*invR7;
const real bn4 = radial[4]*invR9;
const real bn5 = radial[5]*invR11;
#elif USE_HIPPO_ESP
#if HIPPO_ESP_PACKED_BN0123_TABLE
real espF0, espF1, espF2, espF3;
lookupEspScaleBn0123(r, espBn0123ScaleTable, &espF0, &espF1, &espF2, &espF3);
real bn0 = espF0*rInv;
real bn1 = espF1*rr3;
#else
real bn0 = lookupEspScale(r, espBn0EnergyTable)*rInv;
real bn1 = lookupEspScale(r, espBn1ScaleTable)*rr3;
#endif
// The ESP bn2-bn5 tables already include the Ewald recurrence prefactors,
// so they must be multiplied by plain 1/r^n rather than 3/r^5, 15/r^7, etc.
#if HIPPO_ESP_PACKED_BN0123_TABLE
real bn2 = espF2*invR5;
real bn3 = espF3*invR7;
#else
real bn2 = lookupEspScale(r, espBn2ScaleTable)*invR5;
real bn3 = lookupEspScale(r, espBn3ScaleTable)*invR7;
#endif
real bn4 = lookupEspScale(r, espBn4ScaleTable)*invR9;
real bn5 = lookupEspScale(r, espBn5ScaleTable)*invR11;
#else
// Calculate the error function damping terms.

real ralpha = PME_ALPHA*r;
real bn0 = erfc(ralpha)*rInv;
real alsq2 = 2*PME_ALPHA*PME_ALPHA;
real alsq2n = 1/(SQRT_PI*PME_ALPHA);
real exp2a = EXP(-(ralpha*ralpha));
alsq2n *= alsq2;
real bn1 = (bn0+alsq2n*exp2a)*rInv2;
alsq2n *= alsq2;
real bn2 = (3*bn1+alsq2n*exp2a)*rInv2;
alsq2n *= alsq2;
real bn3 = (5*bn2+alsq2n*exp2a)*rInv2;
alsq2n *= alsq2;
real bn4 = (7*bn3+alsq2n*exp2a)*rInv2;
alsq2n *= alsq2;
real bn5 = (9*bn4+alsq2n*exp2a)*rInv2;
#endif

// Coefficients of the vectors that make up the force and torques.

real cR, cD1, cD2, cQ1, cQ2, c3, c6, cDD;

// Permanent multipoles.

{
    const real rr1i = bn0 - (1-fdampI1)*rr1;
    const real rr3i = bn1 - (1-fdampI3)*rr3;
    const real rr5i = bn2 - (1-fdampI5)*rr5;
    const real rr7i = bn3 - (1-fdampI7)*rr7;
    const real rr1k = bn0 - (1-fdampK1)*rr1;
    const real rr3k = bn1 - (1-fdampK3)*rr3;
    const real rr5k = bn2 - (1-fdampK5)*rr5;
    const real rr7k = bn3 - (1-fdampK7)*rr7;
    const real rr1ik = bn0 - (1-fdampIK1)*rr1;
    const real rr3ik = bn1 - (1-fdampIK3)*rr3;
    const real rr5ik = bn2 - (1-fdampIK5)*rr5;
    const real rr7ik = bn3 - (1-fdampIK7)*rr7;
    const real rr9ik = bn4 - (1-fdampIK9)*rr9;
    const real rr11ik = bn5 - (1-fdampIK11)*rr11;
    const real core = coreCharge1*coreCharge2;
    const real term1i = coreCharge2*valenceCharge1;
    const real term2i = coreCharge2*dir;
    const real term3i = coreCharge2*qir;
    const real term1k = coreCharge1*valenceCharge2;
    const real term2k = -coreCharge1*dkr;
    const real term3k = coreCharge1*qkr;
    const real term1ik = valenceCharge1*valenceCharge2;
    const real term2ik = valenceCharge2*dir - valenceCharge1*dkr + dik;
    const real term3ik = valenceCharge1*qkr + valenceCharge2*qir + pair3;
    tempEnergy += ENERGY_SCALE_FACTOR*(core*bn0 + pair4*rr7ik + pair5*rr9ik +
                             term1i*rr1i + term1k*rr1k + term1ik*rr1ik +
                             term2i*rr3i + term2k*rr3k + term2ik*rr3ik +
                             term3i*rr5i + term3k*rr5k + term3ik*rr5ik);
    cR = ENERGY_SCALE_FACTOR*(core*bn1 + pair4*rr9ik + pair5*rr11ik +
              term1i*rr3i + term1k*rr3k + term1ik*rr3ik +
              term2i*rr5i + term2k*rr5k + term2ik*rr5ik +
              term3i*rr7i + term3k*rr7k + term3ik*rr7ik);
    cD1 = ENERGY_SCALE_FACTOR*(dkr*rr5ik - coreCharge2*rr3i - valenceCharge2*rr3ik - qkr*rr7ik);
    cD2 = ENERGY_SCALE_FACTOR*(coreCharge1*rr3k + valenceCharge1*rr3ik + dir*rr5ik + qir*rr7ik);
    cQ1 = (2*ENERGY_SCALE_FACTOR)*(dkr*rr7ik - coreCharge2*rr5i - valenceCharge2*rr5ik - qkr*rr9ik);
    cQ2 = (-2*ENERGY_SCALE_FACTOR)*(coreCharge1*rr5k + valenceCharge1*rr5ik + dir*rr7ik + qir*rr9ik);
    c3 = (2*ENERGY_SCALE_FACTOR)*rr5ik;
    c6 = (4*ENERGY_SCALE_FACTOR)*rr7ik;
    cDD = ENERGY_SCALE_FACTOR*rr3ik;
}

// Repulsion.

const bool useSwitch = (r > SWITCH_CUTOFF);
real switchValue = 1, switchDeriv = 0;
if (useSwitch) {
    const real x = r-SWITCH_CUTOFF;
    switchValue = 1+x*x*x*(SWITCH_C3+x*(SWITCH_C4+x*SWITCH_C5));
    switchDeriv = x*x*(3*SWITCH_C3+x*(4*SWITCH_C4+x*5*SWITCH_C5));
}
{
    real fdamp1, fdamp3, fdamp5, fdamp7, fdamp9, fdamp11;
    computeRepulsionDampingFactors(pauliAlpha1, pauliAlpha2, r, &fdamp1, &fdamp3, &fdamp5, &fdamp7, &fdamp9, &fdamp11);
    const real term1 = pauliQ1*pauliQ2;
    const real term2 = pauliQ2*dir - pauliQ1*dkr + dik;
    const real term3 = pauliQ1*qkr + pauliQ2*qir + pair3;
    const real repulsion = pauliK1*pauliK2*rr1;
    const real energy = repulsion*(term1*fdamp1 + term2*fdamp3 + term3*fdamp5 + pair4*fdamp7 + pair5*fdamp9);
    const real scale = repulsion*switchValue;
    tempEnergy += energy*switchValue;
    cR += scale*(term1*fdamp3 + term2*fdamp5 + term3*fdamp7 + pair4*fdamp9 + pair5*fdamp11) +
          energy*rInv*(switchValue*rInv - switchDeriv);
    cD1 += scale*(dkr*fdamp5 - pauliQ2*fdamp3 - qkr*fdamp7);
    cD2 += scale*(pauliQ1*fdamp3 + dir*fdamp5 + qir*fdamp7);
    cQ1 += 2*scale*(dkr*fdamp7 - pauliQ2*fdamp5 - qkr*fdamp9);
    cQ2 -= 2*scale*(pauliQ1*fdamp5 + dir*fdamp7 + qir*fdamp9);
    c3 += 2*scale*fdamp5;
    c6 += 4*scale*fdamp7;
    cDD += scale*fdamp3;
}

// Dispersion.

{
    const real rInv6 = rInv2*rInv2*rInv2;
    real fdamp, ddamp;
    computeDispersionDampingFactors(alpha1, alpha2, r, &fdamp, &ddamp);
#if USE_HIPPO_ESP_DISPERSION
    // 1/r^6 ESP split: -c6i c6j [f^2/r^6 - S6(r/rc)/rc^6].
    const real espDispX = r*(real) ESP_DISP_INV_RC;
    real espDispS6 = rInv6;
    real espDispDS6 = -6*rInv6*rInv;
    if (espDispX < 1) {
#ifdef USE_CUBIC_TABLES
        const real tableS6 = radial[6], tableDS6 = radial[7];
#else
        real tableS6, tableDS6;
        lookupEspDispersionS6(espDispX, espDispS6Table, &tableS6, &tableDS6);
#endif
        espDispS6 = tableS6*(real) ESP_DISP_INV_RC6;
        espDispDS6 = tableDS6*(real) ESP_DISP_INV_RC7;
    }
    const real scale = fdamp*fdamp;
    const real cick = c61*c62;
    const real dispEnergy = -cick*(scale*rInv6 - espDispS6);
    const real dispForce = -cick*(2*fdamp*ddamp*rInv6 - 6*scale*rInv6*rInv - espDispDS6);
#else
    const real ralpha2 = r2*DPME_ALPHA*DPME_ALPHA;
    const real ralpha4 = ralpha2*ralpha2;
    const real expterm = EXP(-ralpha2);
    const real expa = expterm * (1 + ralpha2 + ralpha4/2);
    const real scale = fdamp*fdamp - 1;
    const real cick = c61*c62;
    const real dispEnergy = -cick*(expa+scale)*rInv6;
    const real rterm = -ralpha2*ralpha4*expterm*rInv;
    const real dispForce = -6*dispEnergy*rInv - cick*rInv6*(rterm + 2*fdamp*ddamp);
#endif
    tempEnergy += dispEnergy;
    cR -= dispForce*rInv;
}

// Charge transfer.

{
    const real term1 = epsilon1*EXP(-damping2*r);
    const real term2 = epsilon2*EXP(-damping1*r);
    const real ctEnergy = -(term1+term2);
    tempEnergy += ctEnergy*switchValue;
    cR -= (term1*damping2 + term2*damping1)*rInv*switchValue;
    if (useSwitch)
        cR -= ctEnergy*switchDeriv*rInv;
}

// Induced dipoles in the field of the permanent multipoles.

const real rr3core = ENERGY_SCALE_FACTOR*bn1;
const real rr5core = ENERGY_SCALE_FACTOR*bn2;
const real rr3i = ENERGY_SCALE_FACTOR*(bn1 - (1-fdampI3)*rr3);
const real rr5i = ENERGY_SCALE_FACTOR*(bn2 - (1-fdampI5)*rr5);
const real rr7i = ENERGY_SCALE_FACTOR*(bn3 - (1-fdampI7)*rr7);
const real rr9i = ENERGY_SCALE_FACTOR*(bn4 - (1-fdampI9)*rr9);
const real rr3k = ENERGY_SCALE_FACTOR*(bn1 - (1-fdampK3)*rr3);
const real rr5k = ENERGY_SCALE_FACTOR*(bn2 - (1-fdampK5)*rr5);
const real rr7k = ENERGY_SCALE_FACTOR*(bn3 - (1-fdampK7)*rr7);
const real rr9k = ENERGY_SCALE_FACTOR*(bn4 - (1-fdampK9)*rr9);
const real cU2 = valenceCharge1*rr3i + coreCharge1*rr3core + dir*rr5i + qir*rr7i;
const real cU1 = valenceCharge2*rr3k + coreCharge2*rr3core - dkr*rr5k + qkr*rr7k;
cR += rr5i*dot(dipole1, inducedDipole2) + 2*rr7i*dot(qr1, inducedDipole2) -
      ukr*(valenceCharge1*rr5i + coreCharge1*rr5core + dir*rr7i + qir*rr9i) +
      rr5k*dot(dipole2, inducedDipole1) - 2*rr7k*dot(qr2, inducedDipole1) +
      uir*(valenceCharge2*rr5k + coreCharge2*rr5core - dkr*rr7k + qkr*rr9k);
cD1 += rr5i*ukr;
cQ1 += 2*rr7i*ukr;
cD2 += rr5k*uir;
cQ2 -= 2*rr7k*uir;

// Add the terms.

const real3 w1 = cQ1*delta - c3*dipole2 + c6*qr2 - (2*rr5i)*inducedDipole2;
const real3 w2 = cQ2*delta + c3*dipole1 + c6*qr1 + (2*rr5k)*inducedDipole1;
const real3 a1 = make_real3(cD1*dipole1.x + qXX1*w1.x + qXY1*w1.y + qXZ1*w1.z,
                            cD1*dipole1.y + qXY1*w1.x + qYY1*w1.y + qYZ1*w1.z,
                            cD1*dipole1.z + qXZ1*w1.x + qYZ1*w1.y + qZZ1*w1.z);
const real3 a2 = make_real3(cD2*dipole2.x + qXX2*w2.x + qXY2*w2.y + qXZ2*w2.z,
                            cD2*dipole2.y + qXY2*w2.x + qYY2*w2.y + qYZ2*w2.z,
                            cD2*dipole2.z + qXZ2*w2.x + qYZ2*w2.y + qZZ2*w2.z);
const real3 qxq = make_real3(qXY1*qXZ2 - qXZ1*qXY2 + qYY1*qYZ2 - qYZ1*qYY2 + qYZ1*qZZ2 - qZZ1*qYZ2,
                             qXZ1*qXX2 - qXX1*qXZ2 + qYZ1*qXY2 - qXY1*qYZ2 + qZZ1*qXZ2 - qXZ1*qZZ2,
                             qXX1*qXY2 - qXY1*qXX2 + qXY1*qYY2 - qYY1*qXY2 + qXZ1*qYZ2 - qYZ1*qXZ2);
const real3 common = cross(dipole1, c3*qr2 - cDD*dipole2) + cross(c3*dipole2 - c6*qr2, qr1) - (2*c3)*qxq;
tempTorque1 += common + cross(a1, delta) + cross(inducedDipole2, rr3i*dipole1 + (2*rr5i)*qr1);
tempTorque2 += cross(a2, delta) - common + cross(inducedDipole1, rr3k*dipole2 - (2*rr5k)*qr2);
tempForce -= a1 + a2 + cU2*inducedDipole2 - cU1*inducedDipole1;

// The OPT polarization force couples the dipoles of different orders.

{
    const real coeff[] = {EXTRAPOLATION_COEFFICIENTS_SUM};
    const real rr5ik = ENERGY_SCALE_FACTOR*(bn2 - (1-fdampIK5)*rr5);
    const real rr7ik = ENERGY_SCALE_FACTOR*(bn3 - (1-fdampIK7)*rr7);
    for (int j = 0; j < MAX_EXTRAPOLATION_ORDER-1; j++) {
        const real3 mu1 = extrapolated1[j];
        real3 mu2 = coeff[j+1]*extrapolated2[0];
        for (int m = 1; m < MAX_EXTRAPOLATION_ORDER-1-j; m++)
            mu2 += coeff[j+m+1]*extrapolated2[m];
        const real mu1r = dot(mu1, delta);
        const real mu2r = dot(mu2, delta);
        cR += rr5ik*dot(mu1, mu2) - rr7ik*mu1r*mu2r;
        tempForce -= (rr5ik*mu2r)*mu1 + (rr5ik*mu1r)*mu2;
    }
}
tempForce -= cR*delta;

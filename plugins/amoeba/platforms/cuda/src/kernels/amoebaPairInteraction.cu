// The direct space interactions between a pair of atoms in AmoebaMultipoleForce.  These functions compute the same
// quantities as pmeMultipoleElectrostatics.cc, multipoleFixedField.cc, and multipoleInducedField.cc, but everything is
// expressed in the lab frame.
//
// Every radial function has the form (F_n - c_n*(1-s*lambda_n))/r^(2n+1).  F_n is the direct space part of the Ewald
// split and c_n = (2n-1)!! is its value for a bare Coulomb interaction.  lambda_n is the Thole damping factor (which is
// 1 between permanent multipoles) and s is the scale factor for the pair.  All of them satisfy the same recurrence as the
// derivatives of 1/r, so forces and torques follow directly from the ones for undamped multipoles.

/**
 * Compute exp(-x) and x in the Thole damping factors
 *
 *     lambda_1 = 1-exp(-x)                    lambda_3 = 1-(1+x+(3/5)x^2)*exp(-x)
 *     lambda_2 = 1-(1+x)*exp(-x)              lambda_4 = 1-(1+x+(18/35)x^2+(9/35)x^3)*exp(-x)
 *
 * @param invDamp    the product of the inverse damping parameters of the two atoms, or 0 if there is no damping
 */
DEVICE inline void computeTholeDamping(real r, real invDamp, real thole, real& x, real& expx) {
    // There is no damping any more long before x reaches the upper limit.  Without it, x^3 could overflow.

    const real ratio = r*invDamp;
    x = min(thole*ratio*ratio*ratio, (real) 200);
    expx = (invDamp == 0 ? (real) 0 : EXP(-x));
}

/**
 * Compute the coefficients of the interaction between the induced dipoles of two atoms.  The field produced by a dipole is
 *
 *     coefficients.x*dipole + coefficients.y*dot(delta, dipole)*delta
 *
 * There are no scale factors, so this is the same for all pairs.
 */
DEVICE inline float2 computeInducedFieldCoefficients(real rInv, real f1, real f2, real x, real expx) {
    const real rInv2 = rInv*rInv;
    const real rInv3 = rInv*rInv2;
    return make_float2((expx-f1)*rInv3, (f2-3*(1+x)*expx)*rInv3*rInv2);
}

/**
 * Everything the other interactions depend on for one atom.
 */
struct MultipoleAtom {
    real3 dipole;
    real charge, qXX, qXY, qXZ, qYY, qYZ, qZZ;
};

DEVICE inline real3 multiplyQuadrupole(const MultipoleAtom& atom, real3 v) {
    return make_real3(atom.qXX*v.x + atom.qXY*v.y + atom.qXZ*v.z,
                      atom.qXY*v.x + atom.qYY*v.y + atom.qYZ*v.z,
                      atom.qXZ*v.x + atom.qYZ*v.y + atom.qZZ*v.z);
}

/**
 * Compute the field that the permanent multipoles of two atoms produce at each other.
 */
DEVICE inline void computeFixedFieldInteraction(const MultipoleAtom& atom1, const MultipoleAtom& atom2, real3 delta, real rInv,
        real f1, real f2, real f3, real x, real expx, real scale, real3& field1, real3& field2) {
    const real rInv2 = rInv*rInv;
    const real rInv3 = rInv*rInv2;
    const real rInv5 = rInv3*rInv2;
    const real rInv7 = rInv5*rInv2;
    const real unscaled = 1-scale;
    const real scaledExp = scale*expx;
    const real d1 = (f1-(unscaled+scaledExp))*rInv3;
    const real d2 = (f2-3*(unscaled+(1+x)*scaledExp))*rInv5;
    const real d3 = (f3-15*(unscaled+(1+x+((real) 0.6)*x*x)*scaledExp))*rInv7;
    const real3 qr1 = multiplyQuadrupole(atom1, delta);
    const real3 qr2 = multiplyQuadrupole(atom2, delta);
    field1 = (d2*dot(atom2.dipole, delta) - d1*atom2.charge - d3*dot(qr2, delta))*delta - d1*atom2.dipole + (2*d2)*qr2;
    field2 = (d2*dot(atom1.dipole, delta) + d1*atom1.charge + d3*dot(qr1, delta))*delta - d1*atom1.dipole - (2*d2)*qr1;
}

/**
 * Compute the force and torques acting on two atoms.
 *
 * @param f0-f5           the direct space part of the Ewald split
 * @param SCALED          if this is false, all three scale factors are assumed to be 1
 * @param force           on exit, the force acting on atom 1.  The force on atom 2 is minus this.
 * @param energy          on exit, the interaction energy.  It is only computed if INCLUDE_ENERGY is defined.
 */
template <bool SCALED>
DEVICE inline void computeMultipoleInteraction(const MultipoleAtom& atom1, const MultipoleAtom& atom2, real3 inducedDipole1, real3 inducedDipolePolar1,
        real3 inducedDipole2, real3 inducedDipolePolar2, real3 delta, real rInv, real f0, real f1, real f2, real f3, real f4, real f5,
        real x, real expx, real dScale, real pScale, real mScale, real3& force, real3& torque1, real3& torque2, real& energy) {
    const real rInv2 = rInv*rInv;
    const real rInv3 = rInv*rInv2;
    const real rInv5 = rInv3*rInv2;
    const real rInv7 = rInv5*rInv2;
    const real rInv9 = rInv7*rInv2;
    const real rInv11 = rInv9*rInv2;

    // Permanent multipoles interacting with permanent multipoles.

    const real3 dipole1 = atom1.dipole, dipole2 = atom2.dipole;
    const real3 qr1 = multiplyQuadrupole(atom1, delta);
    const real3 qr2 = multiplyQuadrupole(atom2, delta);
    const real dir = dot(dipole1, delta);
    const real dkr = dot(dipole2, delta);
    const real qir = dot(qr1, delta);
    const real qkr = dot(qr2, delta);
    const real qiqk = 2*(atom1.qXY*atom2.qXY + atom1.qXZ*atom2.qXZ + atom1.qYZ*atom2.qYZ) + atom1.qXX*atom2.qXX + atom1.qYY*atom2.qYY + atom1.qZZ*atom2.qZZ;
    const real term1 = atom1.charge*atom2.charge;
    const real term2 = atom2.charge*dir - atom1.charge*dkr + dot(dipole1, dipole2);
    const real term3 = atom1.charge*qkr + atom2.charge*qir + 2*(dot(dipole2, qr1) - dot(dipole1, qr2) + qiqk) - dir*dkr;
    const real term4 = dir*qkr - dkr*qir - 4*dot(qr1, qr2);
    const real term5 = qir*qkr;
    const real unscaled = (SCALED ? 1-mScale : (real) 0);
    const real p1 = (f1-unscaled)*rInv3;
    const real p2 = (f2-3*unscaled)*rInv5;
    const real p3 = (f3-15*unscaled)*rInv7;
    const real p4 = (f4-105*unscaled)*rInv9;
    const real p5 = (f5-945*unscaled)*rInv11;
    real cR = term1*p1 + term2*p2 + term3*p3 + term4*p4 + term5*p5;
    real cD1 = dkr*p2 - atom2.charge*p1 - qkr*p3;
    real cD2 = atom1.charge*p1 + dir*p2 + qir*p3;
    real cQ1 = 2*(dkr*p3 - atom2.charge*p2 - qkr*p4);
    real cQ2 = -2*(atom1.charge*p2 + dir*p3 + qir*p4);
    real3 w1 = (4*p3)*qr2 - (2*p2)*dipole2;
    real3 w2 = (4*p3)*qr1 + (2*p2)*dipole1;
    const real3 qxq = make_real3(atom1.qXY*atom2.qXZ - atom1.qXZ*atom2.qXY + atom1.qYY*atom2.qYZ - atom1.qYZ*atom2.qYY + atom1.qYZ*atom2.qZZ - atom1.qZZ*atom2.qYZ,
                                 atom1.qXZ*atom2.qXX - atom1.qXX*atom2.qXZ + atom1.qYZ*atom2.qXY - atom1.qXY*atom2.qYZ + atom1.qZZ*atom2.qXZ - atom1.qXZ*atom2.qZZ,
                                 atom1.qXX*atom2.qXY - atom1.qXY*atom2.qXX + atom1.qXY*atom2.qYY - atom1.qYY*atom2.qXY + atom1.qXZ*atom2.qYZ - atom1.qYZ*atom2.qXZ);
    const real3 common = cross(dipole1, (2*p2)*qr2 - p1*dipole2) - cross(w1, qr1) - (4*p2)*qxq;
    torque1 = common;
    torque2 = -common;
    force = make_real3(0);
#ifdef INCLUDE_ENERGY
    energy = term1*(f0-unscaled)*rInv + term2*p1 + term3*p2 + term4*p3 + term5*p4;
#endif

    // Induced dipoles interacting with permanent multipoles.  The dipoles produced by the two fields act with different
    // scale factors.

    auto addInducedDipoles = [&](real3 u1, real3 u2, real scale) {
        const real unscaledInduced = (SCALED ? 1-scale : (real) 0);
        const real scaledExp = (SCALED ? scale*expx : expx);
        const real x2 = x*x;
        const real d1 = (f1-(unscaledInduced+scaledExp))*rInv3;
        const real d2 = (f2-3*(unscaledInduced+(1+x)*scaledExp))*rInv5;
        const real d3 = (f3-15*(unscaledInduced+(1+x+((real) 0.6)*x2)*scaledExp))*rInv7;
        const real d4 = (f4-(105*unscaledInduced+(105+105*x+x2*(54+27*x))*scaledExp))*rInv9;
        const real uir = dot(u1, delta);
        const real ukr = dot(u2, delta);
        const real cU1 = atom2.charge*d1 - dkr*d2 + qkr*d3;
        const real cU2 = atom1.charge*d1 + dir*d2 + qir*d3;
        const real dipoleTerm1 = dot(dipole2, u1), dipoleTerm2 = dot(dipole1, u2);
        const real quadrupoleTerm1 = -2*dot(qr2, u1), quadrupoleTerm2 = 2*dot(qr1, u2);
        cR += d2*(dipoleTerm1+dipoleTerm2) + d3*(quadrupoleTerm1+quadrupoleTerm2) -
              ukr*(atom1.charge*d2 + dir*d3 + qir*d4) + uir*(atom2.charge*d2 - dkr*d3 + qkr*d4);
        cD1 += d2*ukr;
        cD2 += d2*uir;
        cQ1 += 2*d3*ukr;
        cQ2 -= 2*d3*uir;
        w1 -= (2*d2)*u2;
        w2 += (2*d2)*u1;
        torque1 += cross(u2, d1*dipole1 + (2*d2)*qr1);
        torque2 += cross(u1, d1*dipole2 - (2*d2)*qr2);
        force += cU1*u1 - cU2*u2;
#ifdef INCLUDE_ENERGY
        energy += 0.5f*(uir*cU1 - ukr*cU2 + d1*(dipoleTerm1+dipoleTerm2) + d2*(quadrupoleTerm1+quadrupoleTerm2));
#endif
    };
    if (SCALED && dScale != pScale) {
        addInducedDipoles(0.5f*inducedDipole1, 0.5f*inducedDipole2, pScale);
        addInducedDipoles(0.5f*inducedDipolePolar1, 0.5f*inducedDipolePolar2, dScale);
    }
    else
        addInducedDipoles(0.5f*(inducedDipole1+inducedDipolePolar1), 0.5f*(inducedDipole2+inducedDipolePolar2), dScale);
    w1 += cQ1*delta;
    w2 += cQ2*delta;
    const real3 a1 = cD1*dipole1 + multiplyQuadrupole(atom1, w1);
    const real3 a2 = cD2*dipole2 + multiplyQuadrupole(atom2, w2);
    torque1 += cross(a1, delta);
    torque2 += cross(a2, delta);
    force -= a1 + a2;

    // Induced dipoles interacting with induced dipoles.  They only contribute to the force.

#ifdef MUTUAL_POLARIZATION
    {
        const real r2 = 0.5f*(f2-3*(1+x)*expx)*rInv5;
        const real r3 = 0.5f*(f3-15*(1+x+((real) 0.6)*x*x)*expx)*rInv7;
        const real uir = dot(inducedDipole1, delta), uirp = dot(inducedDipolePolar1, delta);
        const real ukr = dot(inducedDipole2, delta), ukrp = dot(inducedDipolePolar2, delta);
        cR += r2*(dot(inducedDipole1, inducedDipolePolar2) + dot(inducedDipolePolar1, inducedDipole2)) - r3*(uir*ukrp + uirp*ukr);
        force -= r2*(ukrp*inducedDipole1 + ukr*inducedDipolePolar1 + uirp*inducedDipole2 + uir*inducedDipolePolar2);
    }
#endif
    force -= cR*delta;
}

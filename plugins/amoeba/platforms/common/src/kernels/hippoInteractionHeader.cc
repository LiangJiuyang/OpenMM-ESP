// Functions that are called from hippoInteraction.cu.

#if USE_HIPPO_ESP
DEVICE real lookupEspScale(real r, GLOBAL const float* RESTRICT table) {
    if (!(r >= 0))
        return 0;
    real espLookupX = r*(real) ESP_REAL_INV_DX;
    int espLookupIndex = min((int) floor(espLookupX), ESP_REAL_NUM_TABLE_POINTS);
    real espLookupCoeff2 = espLookupX-espLookupIndex;
    real espLookupCoeff1 = 1-espLookupCoeff2;
    return espLookupCoeff1*table[espLookupIndex] + espLookupCoeff2*table[espLookupIndex+1];
}
#if HIPPO_ESP_PACKED_BN0123_TABLE
DEVICE void lookupEspScaleBn0123(real r, GLOBAL const float4* RESTRICT table,
        real* RESTRICT scale0, real* RESTRICT scale1, real* RESTRICT scale2, real* RESTRICT scale3) {
    if (!(r >= 0)) {
        *scale0 = 0;
        *scale1 = 0;
        *scale2 = 0;
        *scale3 = 0;
        return;
    }
    real x = r*(real) ESP_REAL_INV_DX;
    int index = min((int) floor(x), ESP_REAL_NUM_TABLE_POINTS);
    real coeff2 = x-index;
    real coeff1 = 1-coeff2;
    float4 value1 = table[index];
    float4 value2 = table[index+1];
    *scale0 = coeff1*value1.x + coeff2*value2.x;
    *scale1 = coeff1*value1.y + coeff2*value2.y;
    *scale2 = coeff1*value1.z + coeff2*value2.z;
    *scale3 = coeff1*value1.w + coeff2*value2.w;
}
#endif
#endif

#if USE_HIPPO_ESP_DISPERSION
// 1/r^6 ESP dispersion: S6(x) and dS6/dx at x = r/rc in [0, 1), linear interpolation on a uniform table (x in [0, 1]).
DEVICE void lookupEspDispersionS6(real x, GLOBAL const float2* RESTRICT table, real* RESTRICT s6, real* RESTRICT ds6) {
    real t = max(x, (real) 0)*(real) ESP_DISP_NUM_TABLE_POINTS;
    int index = min((int) floor(t), ESP_DISP_NUM_TABLE_POINTS);
    real coeff2 = t-index;
    real coeff1 = 1-coeff2;
    float2 value1 = table[index];
    float2 value2 = table[index+1];
    *s6 = coeff1*value1.x + coeff2*value2.x;
    *ds6 = coeff1*value1.y + coeff2*value2.y;
}
#endif

DEVICE void formQIRotationMatrix(real3 deltaR, real rInv, real rotationMatrix[3][3]) {
    real3 vectorZ = deltaR*rInv;
    real3 vectorX = make_real3(0);
    if (fabs(vectorZ.y) > fabs(vectorZ.x))
        vectorX.x = 1;
    else
        vectorX.y = 1;

    vectorX -= vectorZ*dot(vectorZ, vectorX);
    vectorX = normalize(vectorX);
    real3 vectorY = cross(vectorZ, vectorX);

    rotationMatrix[0][0] = vectorX.x;
    rotationMatrix[0][1] = vectorX.y;
    rotationMatrix[0][2] = vectorX.z;
    rotationMatrix[1][0] = vectorY.x;
    rotationMatrix[1][1] = vectorY.y;
    rotationMatrix[1][2] = vectorY.z;
    rotationMatrix[2][0] = vectorZ.x;
    rotationMatrix[2][1] = vectorZ.y;
    rotationMatrix[2][2] = vectorZ.z;
}

DEVICE real3 rotateVectorToQI(real3 v, const real mat[3][3]) {
    return make_real3(mat[0][0]*v.x + mat[0][1]*v.y + mat[0][2]*v.z,
                      mat[1][0]*v.x + mat[1][1]*v.y + mat[1][2]*v.z,
                      mat[2][0]*v.x + mat[2][1]*v.y + mat[2][2]*v.z);
}

DEVICE real3 rotateVectorFromQI(real3 v, const real mat[3][3]) {
    return make_real3(mat[0][0]*v.x + mat[1][0]*v.y + mat[2][0]*v.z,
                      mat[0][1]*v.x + mat[1][1]*v.y + mat[2][1]*v.z,
                      mat[0][2]*v.x + mat[1][2]*v.y + mat[2][2]*v.z);
}

DEVICE void rotateQuadrupoleToQI(real qXX, real qXY, real qXZ, real qYY, real qYZ, 
            real* qiQXX, real* qiQXY, real* qiQXZ, real* qiQYY, real* qiQYZ, real* qiQZZ, const real mat[3][3]) {
    real qZZ = -qXX-qYY;
    *qiQXX = mat[0][0]*(mat[0][0]*qXX + 2*(mat[0][1]*qXY + mat[0][2]*qXZ)) + mat[0][1]*(mat[0][1]*qYY + 2*mat[0][2]*qYZ) + mat[0][2]*mat[0][2]*qZZ;
    *qiQYY = mat[1][0]*(mat[1][0]*qXX + 2*(mat[1][1]*qXY + mat[1][2]*qXZ)) + mat[1][1]*(mat[1][1]*qYY + 2*mat[1][2]*qYZ) + mat[1][2]*mat[1][2]*qZZ;
    *qiQXY = mat[0][0]*mat[1][0]*qXX + mat[0][1]*mat[1][1]*qYY + mat[0][2]*mat[1][2]*qZZ + (mat[0][0]*mat[1][1] + mat[0][1]*mat[1][0])*qXY + (mat[0][0]*mat[1][2] + mat[0][2]*mat[1][0])*qXZ + (mat[0][1]*mat[1][2] + mat[0][2]*mat[1][1])*qYZ;
    *qiQXZ = mat[0][0]*mat[2][0]*qXX + mat[0][1]*mat[2][1]*qYY + mat[0][2]*mat[2][2]*qZZ + (mat[0][0]*mat[2][1] + mat[0][1]*mat[2][0])*qXY + (mat[0][0]*mat[2][2] + mat[0][2]*mat[2][0])*qXZ + (mat[0][1]*mat[2][2] + mat[0][2]*mat[2][1])*qYZ;
    *qiQYZ = mat[1][0]*mat[2][0]*qXX + mat[1][1]*mat[2][1]*qYY + mat[1][2]*mat[2][2]*qZZ + (mat[1][0]*mat[2][1] + mat[1][1]*mat[2][0])*qXY + (mat[1][0]*mat[2][2] + mat[1][2]*mat[2][0])*qXZ + (mat[1][1]*mat[2][2] + mat[1][2]*mat[2][1])*qYZ;
    *qiQZZ = -*qiQXX-*qiQYY;
}

#ifndef HIPPO_DAMPING_FUNCTION
#define HIPPO_DAMPING_FUNCTION(name) DEVICE void name
#endif

// The damping functions for a pair of densities divide by powers of the difference between the exponents.  If its ratio to their
// mean is smaller than this, use the limit for equal exponents, evaluated at the mean.  Its error is of second order.  In single
// precision, a larger value would replace more rounding errors, but make the energy less accurate.  Rounding errors mostly cancel
// in the sum over all pairs.  The error of the limit does not, because it has the same sign for all of them.
#if defined(USE_MIXED_PRECISION) || defined(USE_DOUBLE_PRECISION)
#define HIPPO_EQUAL_EXPONENTS 5e-4
#else
#define HIPPO_EQUAL_EXPONENTS 1e-2f
#endif

HIPPO_DAMPING_FUNCTION(computeOverlapDampingFactors)(real alphaI, real alphaJ, real r,
                                  real* fdampI1, real* fdampI3, real* fdampI5, real* fdampI7, real* fdampI9,
                                  real* fdampJ1, real* fdampJ3, real* fdampJ5, real* fdampJ7, real* fdampJ9,
                                  real* fdampIJ1, real* fdampIJ3, real* fdampIJ5, real* fdampIJ7, real* fdampIJ9, real* fdampIJ11) {
    // Nearly equal damping exponents cause large cancellation. Promote inputs
    // before products; keep the real parameter buffers and output pointers.
    const mixed alphaIValue = (mixed) alphaI;
    const mixed alphaJValue = (mixed) alphaJ;
    const mixed radius = (mixed) r;

    mixed arI = alphaIValue*radius;
    mixed arI2 = arI*arI;
    mixed arI3 = arI2*arI;
    mixed arI4 = arI2*arI2;
    mixed arI5 = arI3*arI2;
    mixed arI6 = arI3*arI3;
#ifdef USE_MIXED_PRECISION
    mixed expARI = exp(-arI);
#else
    mixed expARI = EXP(-arI);
#endif
    mixed one = 1;
    mixed two = 2;
    mixed three = 3;
    mixed four = 4;
    mixed five = 5;
    mixed seven = 7;
    mixed eleven = 11;
    *fdampI1 = 1 - (1 + arI*(one/2))*expARI;
    *fdampI3 = 1 - (1 + arI + arI2*(one/2))*expARI;
    *fdampI5 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6))*expARI;
    *fdampI7 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(one/30))*expARI;
    *fdampI9 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(four/105) + arI5*(one/210))*expARI;
    mixed arJ = arI;
    mixed arJ2 = arI2;
    mixed arJ3 = arI3;
    mixed arJ4 = arI4;
    mixed arJ5 = arI5;
    mixed arJ6 = arI6;
    mixed expARJ = expARI;
    if (alphaIValue == alphaJValue) {
        *fdampJ1 = *fdampI1;
        *fdampJ3 = *fdampI3;
        *fdampJ5 = *fdampI5;
        *fdampJ7 = *fdampI7;
        *fdampJ9 = *fdampI9;
    }
    else {
        arJ = alphaJValue*radius;
        arJ2 = arJ*arJ;
        arJ3 = arJ2*arJ;
        arJ4 = arJ2*arJ2;
        arJ5 = arJ3*arJ2;
        arJ6 = arJ3*arJ3;
#ifdef USE_MIXED_PRECISION
        expARJ = exp(-arJ);
#else
        expARJ = EXP(-arJ);
#endif
        *fdampJ1 = 1 - (1 + arJ*(one/2))*expARJ;
        *fdampJ3 = 1 - (1 + arJ + arJ2*(one/2))*expARJ;
        *fdampJ5 = 1 - (1 + arJ + arJ2*(one/2) + arJ3*(one/6))*expARJ;
        *fdampJ7 = 1 - (1 + arJ + arJ2*(one/2) + arJ3*(one/6) + arJ4*(one/30))*expARJ;
        *fdampJ9 = 1 - (1 + arJ + arJ2*(one/2) + arJ3*(one/6) + 4*arJ4*(one/105) + arJ5*(one/210))*expARJ;
    }
    if (fabs(alphaIValue-alphaJValue) <= HIPPO_EQUAL_EXPONENTS*0.5f*(alphaIValue+alphaJValue)) {
        if (alphaIValue != alphaJValue) {
            arI = 0.5f*(arI+arJ);
            arI2 = arI*arI;
            arI3 = arI2*arI;
            arI4 = arI2*arI2;
            arI5 = arI3*arI2;
            arI6 = arI3*arI3;
#ifdef USE_MIXED_PRECISION
            expARI = exp(-arI);
#else
            expARI = EXP(-arI);
#endif
        }
        mixed arI7 = arI4*arI3;
        mixed arI8 = arI4*arI4;
        *fdampIJ1 = 1 - (1 + arI*(eleven/16) + arI2*(three/16) + arI3*(one/48))*expARI;
        *fdampIJ3 = 1 - (1 + arI + arI2*(one/2) + arI3*(seven/48) + arI4*(one/48))*expARI;
        *fdampIJ5 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(one/24) + arI5*(one/144))*expARI;
        *fdampIJ7 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(one/24) + arI5*(one/120) + arI6*(one/720))*expARI;
        *fdampIJ9 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(one/24) + arI5*(one/120) + arI6*(one/720) + arI7*(one/5040))*expARI;
        *fdampIJ11 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(one/24) + arI5*(one/120) + arI6*(one/720) + arI7*(one/5040) + arI8*(one/45360))*expARI;
    }
    else {
        mixed aI2 = alphaIValue*alphaIValue;
        mixed aJ2 = alphaJValue*alphaJValue;
        mixed A = aJ2/(aJ2-aI2);
        mixed B = aI2/(aI2-aJ2);
        mixed A2expARI = A*A*expARI;
        mixed B2expARJ = B*B*expARJ;
        *fdampIJ1 = 1 - (1 + 2*B + arI*(one/2))*A2expARI -
                        (1 + 2*A + arJ*(one/2))*B2expARJ;
        *fdampIJ3 = 1 - (1 + arI + arI2*(one/2))*A2expARI -
                        (1 + arJ + arJ2*(one/2))*B2expARJ -
                        (1 + arI)*2*B*A2expARI -
                        (1 + arJ)*2*A*B2expARJ;
        *fdampIJ5 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6))*A2expARI -
                        (1 + arJ + arJ2*(one/2) + arJ3*(one/6))*B2expARJ -
                        (1 + arI + arI2*(one/3))*2*B*A2expARI -
                        (1 + arJ + arJ2*(one/3))*2*A*B2expARJ;
        *fdampIJ7 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(one/30))*A2expARI -
                        (1 + arJ + arJ2*(one/2) + arJ3*(one/6) + arJ4*(one/30))*B2expARJ -
                        (1 + arI + arI2*(two/5) + arI3*(one/15))*2*B*A2expARI -
                        (1 + arJ + arJ2*(two/5) + arJ3*(one/15))*2*A*B2expARJ;
        *fdampIJ9 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*4*(one/105) + arI5*(one/210))*A2expARI -
                        (1 + arJ + arJ2*(one/2) + arJ3*(one/6) + arJ4*4*(one/105) + arJ5*(one/210))*B2expARJ -
                        (1 + arI + arI2*(three/7) + arI3*(two/21) + arI4*(one/105))*2*B*A2expARI -
                        (1 + arJ + arJ2*(three/7) + arJ3*(two/21) + arJ4*(one/105))*2*A*B2expARJ;
        *fdampIJ11 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(five/126) + arI5*(two/315) + arI6*(one/1890))*A2expARI -
                         (1 + arJ + arJ2*(one/2) + arJ3*(one/6) + arJ4*(five/126) + arJ5*(two/315) + arJ6*(one/1890))*B2expARJ -
                         (1 + arI + arI2*(four/9) + arI3*(one/9) + arI4*(one/63) + arI5*(one/945))*2*B*A2expARI -
                         (1 + arJ + arJ2*(four/9) + arJ3*(one/9) + arJ4*(one/63) + arJ5*(one/945))*2*A*B2expARJ;
    }
}
#if defined(HIPPO_WATER_DAMPING) || defined(HIPPO_PME_DAMPING)
DEVICE void computeOverlapDampingFactors(real alphaI, real alphaJ, real r,
                                  real* fdampI1, real* fdampI3, real* fdampI5, real* fdampI7, real* fdampI9,
                                  real* fdampJ1, real* fdampJ3, real* fdampJ5, real* fdampJ7, real* fdampJ9,
                                  real* fdampIJ1, real* fdampIJ3, real* fdampIJ5, real* fdampIJ7, real* fdampIJ9, real* fdampIJ11) {
#ifdef HIPPO_PME_DAMPING
    if (hippoPmeWater(alphaI, alphaJ, r, 47.075f, 47.909f)) {
        float mean = 0.5f*(alphaI+alphaJ);
        float x = mean*r;
        float ex = EXP(-x);
        int unlike = alphaI != alphaJ;
        float xi = alphaI*r, xj = alphaJ*r;
        hippoPmePoint(xi, unlike ? EXP(-xi) : ex, fdampI1, fdampI3, fdampI5, fdampI7, fdampI9);
        if (unlike)
            hippoPmePoint(xj, EXP(-xj), fdampJ1, fdampJ3, fdampJ5, fdampJ7, fdampJ9);
        else {
            *fdampJ1 = *fdampI1; *fdampJ3 = *fdampI3; *fdampJ5 = *fdampI5;
            *fdampJ7 = *fdampI7; *fdampJ9 = *fdampI9;
        }
        *fdampIJ1 = hippoPmeDensity0(unlike, x, ex);
        *fdampIJ3 = hippoPmeDensity1(unlike, x, ex);
        *fdampIJ5 = hippoPmeDensity2(unlike, x, ex);
        *fdampIJ7 = hippoPmeDensity3(unlike, x, ex);
        *fdampIJ9 = hippoPmeDensity4(unlike, x, ex);
        *fdampIJ11 = hippoPmeDensity5(unlike, x, ex);
        return;
    }
#else
    int i, j, bin;
    float t;
    if (hippoWaterInterval(r, alphaI, alphaJ, 47.075f, 47.909f, &i, &j, &bin, &t)) {
        const unsigned int* pointI = hippoWaterRow(0, i, bin, 5);
        *fdampI1 = hippoWaterFactor(pointI, 5, 0, t);
        *fdampI3 = hippoWaterFactor(pointI, 5, 1, t);
        *fdampI5 = hippoWaterFactor(pointI, 5, 2, t);
        *fdampI7 = hippoWaterFactor(pointI, 5, 3, t);
        *fdampI9 = hippoWaterFactor(pointI, 5, 4, t);
        const unsigned int* pointJ = hippoWaterRow(0, j, bin, 5);
        *fdampJ1 = hippoWaterFactor(pointJ, 5, 0, t);
        *fdampJ3 = hippoWaterFactor(pointJ, 5, 1, t);
        *fdampJ5 = hippoWaterFactor(pointJ, 5, 2, t);
        *fdampJ7 = hippoWaterFactor(pointJ, 5, 3, t);
        *fdampJ9 = hippoWaterFactor(pointJ, 5, 4, t);
        const unsigned int* pair = hippoWaterRow(HIPPO_WATER_PAIR_OFFSET, i+j, bin, 8);
        *fdampIJ1 = hippoWaterFactor(pair, 8, 0, t);
        *fdampIJ3 = hippoWaterFactor(pair, 8, 1, t);
        *fdampIJ5 = hippoWaterFactor(pair, 8, 2, t);
        *fdampIJ7 = hippoWaterFactor(pair, 8, 3, t);
        *fdampIJ9 = hippoWaterFactor(pair, 8, 4, t);
        *fdampIJ11 = hippoWaterFactor(pair, 8, 5, t);
        return;
    }
#endif
    computeOverlapDampingFactorsAccurate(alphaI, alphaJ, r, fdampI1, fdampI3, fdampI5, fdampI7, fdampI9, fdampJ1,
            fdampJ3, fdampJ5, fdampJ7, fdampJ9, fdampIJ1, fdampIJ3, fdampIJ5, fdampIJ7, fdampIJ9, fdampIJ11);
}
#endif


HIPPO_DAMPING_FUNCTION(computeDispersionDampingFactors)(real alphaI, real alphaJ, real r, real* fdamp, real* ddamp) {
    // Nearly equal damping exponents cause large cancellation. Promote inputs
    // before products; keep the real parameter buffers and output pointers.
    mixed alphaIValue = (mixed) alphaI;
    mixed alphaJValue = (mixed) alphaJ;
    if (fabs(alphaIValue-alphaJValue) <= HIPPO_EQUAL_EXPONENTS*0.5f*(alphaIValue+alphaJValue))
        alphaIValue = alphaJValue = 0.5f*(alphaIValue+alphaJValue);
    const mixed radius = (mixed) r;

    mixed arI = alphaIValue*radius;
    mixed arI2 = arI*arI;
    mixed arI3 = arI2*arI;
#ifdef USE_MIXED_PRECISION
    mixed expARI = exp(-arI);
#else
    mixed expARI = EXP(-arI);
#endif
    mixed fdamp3, fdamp5;
    mixed one = 1;
    mixed seven = 7;
    if (alphaIValue == alphaJValue) {
        mixed arI4 = arI3*arI;
        mixed arI5 = arI4*arI;
        fdamp3 = 1 - (1 + arI + arI2*(one/2) + arI3*(seven/48) + arI4*(one/48))*expARI;
        fdamp5 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6) + arI4*(one/24) + arI5*(one/144))*expARI;
        *ddamp = alphaIValue*(arI5 - 3*arI3 - 3*arI2)*expARI*(one/96);
    }
    else {
        mixed arJ = alphaJValue*radius;
        mixed arJ2 = arJ*arJ;
        mixed arJ3 = arJ2*arJ;
#ifdef USE_MIXED_PRECISION
        mixed expARJ = exp(-arJ);
#else
        mixed expARJ = EXP(-arJ);
#endif
        mixed aI2 = alphaIValue*alphaIValue;
        mixed aJ2 = alphaJValue*alphaJValue;
        mixed A = aJ2/(aJ2-aI2);
        mixed B = aI2/(aI2-aJ2);
        mixed A2expARI = A*A*expARI;
        mixed B2expARJ = B*B*expARJ;
        fdamp3 = 1 - (1 + arI + arI2*(one/2))*A2expARI -
                     (1 + arJ + arJ2*(one/2))*B2expARJ -
                     (1 + arI)*2*B*A2expARI -
                     (1 + arJ)*2*A*B2expARJ;
        fdamp5 = 1 - (1 + arI + arI2*(one/2) + arI3*(one/6))*A2expARI -
                     (1 + arJ + arJ2*(one/2) + arJ3*(one/6))*B2expARJ -
                     (1 + arI + arI2*(one/3))*2*B*A2expARI -
                     (1 + arJ + arJ2*(one/3))*2*A*B2expARJ;
        *ddamp = (arI2*alphaIValue*A2expARI*(radius*alphaIValue + 4*B - 1) +
                 (arJ2*alphaJValue*B2expARJ*(radius*alphaJValue + 4*A - 1)))*(one/4);
    }
    *fdamp = 1.5f*fdamp5 - 0.5f*fdamp3;
}
#if defined(HIPPO_WATER_DAMPING) || defined(HIPPO_PME_DAMPING)
DEVICE void computeDispersionDampingFactors(real alphaI, real alphaJ, real r, real* fdamp, real* ddamp) {
#ifdef HIPPO_PME_DAMPING
    if (hippoPmeWater(alphaI, alphaJ, r, 47.075f, 47.909f)) {
        float mean = 0.5f*(alphaI+alphaJ);
        float x = mean*r;
        float ex = EXP(-x);
        int unlike = alphaI != alphaJ;
        *fdamp = hippoPmeDensity6(unlike, x, ex);
        *ddamp = mean*hippoPmeDensity7(unlike, x, ex);
        return;
    }
#else
    int i, j, bin;
    float t;
    if (hippoWaterInterval(r, alphaI, alphaJ, 47.075f, 47.909f, &i, &j, &bin, &t)) {
        const unsigned int* pair = hippoWaterRow(HIPPO_WATER_PAIR_OFFSET, i+j, bin, 8);
        *fdamp = hippoWaterFactor(pair, 8, 6, t);
        *ddamp = hippoWaterFactor(pair, 8, 7, t);
        return;
    }
#endif
    computeDispersionDampingFactorsAccurate(alphaI, alphaJ, r, fdamp, ddamp);
}
#endif


HIPPO_DAMPING_FUNCTION(computeRepulsionDampingFactors)(real pauliAlphaI, real pauliAlphaJ, real r,
            real* fdamp1, real* fdamp3, real* fdamp5, real* fdamp7, real* fdamp9, real* fdamp11) {
    // Nearly equal damping exponents cause large cancellation. Promote inputs
    // before products; keep the real parameter buffers and output pointers.
    mixed pauliAlphaIValue = (mixed) pauliAlphaI;
    mixed pauliAlphaJValue = (mixed) pauliAlphaJ;
    if (fabs(pauliAlphaIValue-pauliAlphaJValue) <= HIPPO_EQUAL_EXPONENTS*0.5f*(pauliAlphaIValue+pauliAlphaJValue))
        pauliAlphaIValue = pauliAlphaJValue = 0.5f*(pauliAlphaIValue+pauliAlphaJValue);
    const mixed radius = (mixed) r;

    mixed r2 = radius*radius;
    mixed r3 = r2*radius;
    mixed r4 = r2*r2;
    mixed r5 = r3*r2;
    mixed r6 = r3*r3;
    mixed aI2 = 0.5f*pauliAlphaIValue;
    mixed arI2 = aI2*radius;
#ifdef USE_MIXED_PRECISION
    mixed expI = exp(-arI2);
#else
    mixed expI = EXP(-arI2);
#endif
    mixed aI2_2 = aI2*aI2;
    mixed aI2_3 = aI2_2*aI2;
    mixed aI2_4 = aI2_2*aI2_2;
    mixed aI2_5 = aI2_3*aI2_2;
    mixed aI2_6 = aI2_3*aI2_3;
    mixed fexp, fexp1, fexp2, fexp3, fexp4, fexp5, pre;
    mixed one = 1;
    mixed two = 2;
    mixed four = 4;
    mixed eight = 8;
    mixed twelve = 12;
    mixed sixteen = 16;
    if (pauliAlphaIValue == pauliAlphaJValue) {
        mixed r7 = r4*r3;
        mixed r8 = r4*r4;
        mixed aI2_7 = aI2_4*aI2_3;
        pre = 128;
        fexp = (radius + aI2*r2 + aI2_2*r3*(one/3))*expI;
        fexp1 = (aI2_2*r3 + aI2_3*r4)*expI*(one/3);
        fexp2 = aI2_4*expI*r5*(one/9);
        fexp3 = aI2_5*expI*r6*(one/45);
        fexp4 = (aI2_5*r6 + aI2_6*r7)*expI*(one/315);
        fexp5 = (aI2_5*r6 + aI2_6*r7 + aI2_7*r8*(one/3))*expI*(one/945);
    }
    else {
        mixed aJ2 = 0.5f*pauliAlphaJValue;
        mixed arJ2 = aJ2*radius;
#ifdef USE_MIXED_PRECISION
        mixed expJ = exp(-arJ2);
#else
        mixed expJ = EXP(-arJ2);
#endif
        mixed aJ2_2 = aJ2*aJ2;
        mixed aJ2_3 = aJ2_2*aJ2;
        mixed aJ2_4 = aJ2_2*aJ2_2;
        mixed aJ2_5 = aJ2_3*aJ2_2;
        mixed scale = 1/(aI2_2-aJ2_2);
        mixed aI2aJ2expI = aI2*aJ2*expI;
        mixed aI2aJ2expJ = aI2*aJ2*expJ;
        pre = 8192*aI2_3*aJ2_3*(scale*scale*scale*scale);
        mixed tmp = 4*aI2*aJ2*scale;
        fexp = (arI2-tmp)*expJ + (arJ2+tmp)*expI;
        fexp1 = (r2 - (4*aJ2*radius + 4)*scale)*aI2aJ2expJ +
                (r2 + (4*aI2*radius + 4)*scale)*aI2aJ2expI;
        fexp2 = (r2*(one/3) + aJ2*r3*(one/3) - ((four/3)*aJ2_2*r2 + 4*aJ2*radius + 4)*scale)*aI2aJ2expJ +
                (r2*(one/3) + aI2*r3*(one/3) + ((four/3)*aI2_2*r2 + 4*aI2*radius + 4)*scale)*aI2aJ2expI;
        fexp3 = (aJ2_2*r4*(one/15) + aJ2*r3*(one/5) + r2*(one/5) - ((four/15)*aJ2_3*r3 + (eight/5)*aJ2_2*r2 + 4*aJ2*radius + 4)*scale)*aI2aJ2expJ +
                (aI2_2*r4*(one/15) + aI2*r3*(one/5) + r2*(one/5) + ((four/15)*aI2_3*r3 + (eight/5)*aI2_2*r2 + 4*aI2*radius + 4)*scale)*aI2aJ2expI;
        fexp4 = (aJ2_3*r5*(one/105) + (two/35)*aJ2_2*r4 + aJ2*r3*(one/7) + r2*(one/7) - ((four/105)*aJ2_4*r4 + (eight/21)*aJ2_3*r3 + (twelve/7)*aJ2_2*r2 + 4*aJ2*radius + 4)*scale)*aI2aJ2expJ +
                (aI2_3*r5*(one/105) + (two/35)*aI2_2*r4 + aI2*r3*(one/7) + r2*(one/7) + ((four/105)*aI2_4*r4 + (eight/21)*aI2_3*r3 + (twelve/7)*aI2_2*r2 + 4*aI2*radius + 4)*scale)*aI2aJ2expI;
        fexp5 = (aJ2_4*r6*(one/945) + (two/189)*aJ2_3*r5 + aJ2_2*r4*(one/21) + aJ2*r3*(one/9) + r2*(one/9) - ((four/945)*aJ2_5*r5 + (four/63)*aJ2_4*r4 + (four/9)*aJ2_3*r3 + (sixteen/9)*aJ2_2*r2 + 4*aJ2*radius + 4)*scale)*aI2aJ2expJ +
                (aI2_4*r6*(one/945) + (two/189)*aI2_3*r5 + aI2_2*r4*(one/21) + aI2*r3*(one/9) + r2*(one/9) + ((four/945)*aI2_5*r5 + (four/63)*aI2_4*r4 + (four/9)*aI2_3*r3 + (sixteen/9)*aI2_2*r2 + 4*aI2*radius + 4)*scale)*aI2aJ2expI;
    }
    fexp = fexp/radius;
    fexp1 = fexp1/r3;
    fexp2 = 3*fexp2/r5;
    fexp3 = 15*fexp3/(r5*r2);
    fexp4 = 105*fexp4/(r5*r4);
    fexp5 = 945*fexp5/(r5*r6);
    *fdamp1 = 0.5f*pre*fexp*fexp;
    *fdamp3 = pre*fexp*fexp1;
    *fdamp5 = pre*(fexp*fexp2 + fexp1*fexp1);
    *fdamp7 = pre*(fexp*fexp3 + 3*fexp1*fexp2);
    *fdamp9 = pre*(fexp*fexp4 + 4*fexp1*fexp3 + 3*fexp2*fexp2);
    *fdamp11 = pre*(fexp*fexp5 + 5*fexp1*fexp4 + 10*fexp2*fexp3);
}
#if defined(HIPPO_WATER_DAMPING) || defined(HIPPO_PME_DAMPING)
DEVICE void computeRepulsionDampingFactors(real pauliAlphaI, real pauliAlphaJ, real r,
            real* fdamp1, real* fdamp3, real* fdamp5, real* fdamp7, real* fdamp9, real* fdamp11) {
#ifdef HIPPO_PME_DAMPING
    if (hippoPmeWater(pauliAlphaI, pauliAlphaJ, r, 43.097f, 46.450f)) {
        hippoPmePauli(pauliAlphaI != pauliAlphaJ, 0.25f*(pauliAlphaI+pauliAlphaJ), r,
                fdamp1, fdamp3, fdamp5, fdamp7, fdamp9, fdamp11);
        return;
    }
#else
    int i, j, bin;
    float t;
    if (hippoWaterInterval(r, pauliAlphaI, pauliAlphaJ, 43.097f, 46.450f, &i, &j, &bin, &t)) {
        const unsigned int* pair = hippoWaterRow(HIPPO_WATER_PAULI_OFFSET, i+j, bin, 6);
        *fdamp1 = hippoWaterFactor(pair, 6, 0, t);
        *fdamp3 = hippoWaterFactor(pair, 6, 1, t);
        *fdamp5 = hippoWaterFactor(pair, 6, 2, t);
        *fdamp7 = hippoWaterFactor(pair, 6, 3, t);
        *fdamp9 = hippoWaterFactor(pair, 6, 4, t);
        *fdamp11 = hippoWaterFactor(pair, 6, 5, t);
        return;
    }
#endif
    computeRepulsionDampingFactorsAccurate(pauliAlphaI, pauliAlphaJ, r, fdamp1, fdamp3, fdamp5, fdamp7, fdamp9,
            fdamp11);
}
#endif

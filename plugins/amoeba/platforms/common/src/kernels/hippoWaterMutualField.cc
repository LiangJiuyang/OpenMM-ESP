// The regular mutual field has two radial weights, shared by both dipoles in a pair.
// Tabulate their dimensionless numerators on the active C3 grid for OO, OH and HH.
#define HIPPO_WATER_O_ALPHA 47.075f
#define HIPPO_WATER_H_ALPHA 47.909f

KERNEL void buildWaterMutualFieldTable(GLOBAL const float2* RESTRICT split, GLOBAL float2* RESTRICT table) {
    const int rowSize = ESP_REAL_NUM_TABLE_POINTS+2;
    for (int i = GLOBAL_ID; i < 3*rowSize; i += GLOBAL_SIZE) {
        const int pair = i/rowSize;
        const int knot = min(i%rowSize, ESP_REAL_NUM_TABLE_POINTS);
        const float r = knot/(float) ESP_REAL_INV_DX;
        const float alpha1 = (pair == 2 ? HIPPO_WATER_H_ALPHA : HIPPO_WATER_O_ALPHA);
        const float alpha2 = (pair == 0 ? HIPPO_WATER_O_ALPHA : HIPPO_WATER_H_ALPHA);
        const float x = (0.5f*(alpha1+alpha2))*r;
        const float ex = EXP(-x);
        const float fdamp3 = hippoPmeDensity1(pair == 1, x, ex);
        const float fdamp5 = hippoPmeDensity2(pair == 1, x, ex);
        const float2 bn = split[knot];
        table[i] = make_float2((1-fdamp3)-bn.x, bn.y-3*(1-fdamp5));
    }
}

DEVICE bool computeWaterMutualField(float alpha1, float alpha2, float r, float invR, real3 delta,
        real3 mu1, real3 mu2, GLOBAL const float2* RESTRICT table, real3* field1, real3* field2) {
    if (!hippoPmeWater(alpha1, alpha2, r, HIPPO_WATER_O_ALPHA, HIPPO_WATER_H_ALPHA))
        return false;
    const float x = r*(float) ESP_REAL_INV_DX;
    const int index = min((int) x, ESP_REAL_NUM_TABLE_POINTS);
    const float t = x-index;
    const int pair = (alpha1 == HIPPO_WATER_H_ALPHA)+(alpha2 == HIPPO_WATER_H_ALPHA);
    const int offset = pair*(ESP_REAL_NUM_TABLE_POINTS+2)+index;
    const float2 a = table[offset], b = table[offset+1];
    const float invR2 = invR*invR, invR3 = invR*invR2;
    const float scale3 = fmaf(t, b.x-a.x, a.x)*invR3;
    const float scale5 = fmaf(t, b.y-a.y, a.y)*(invR3*invR2);
    *field1 = mu2*scale3 + delta*scale5*dot(mu2, delta);
    *field2 = mu1*scale3 + delta*scale5*dot(mu1, delta);
    return true;
}

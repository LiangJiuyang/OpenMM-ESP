// P5 HIPPO dispersion spreading. Compile after espDispersion.cc to use its grid and window helpers.

KERNEL void gridSpreadScalarEspZLanes(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT weight,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT grid,
#else
        GLOBAL real* RESTRICT grid,
#endif
        real4 recipX, real4 recipY, real4 recipZ, GLOBAL const real* RESTRICT spreadCoeffs) {
    // Adjacent z lanes write adjacent grid elements; retain every old contribution and its multiplication order.
    for (unsigned int term = GLOBAL_ID; term < (unsigned int)NUM_ATOMS*ESP_DISP_ORDER; term += GLOBAL_SIZE) {
        const int atom = term/ESP_DISP_ORDER, iz = term%ESP_DISP_ORDER;
        const real c6 = weight[atom];
        if (c6 == 0) continue;
        const real4 pos = posq[atom];
        real thetaX[ESP_DISP_ORDER], thetaY[ESP_DISP_ORDER];
        real w = pos.x*recipX.x+pos.y*recipY.x+pos.z*recipZ.x;
        const int gx = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_X);
        for (int i=0; i<ESP_DISP_ORDER; i++)
            thetaX[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        w = pos.y*recipY.y+pos.z*recipZ.y;
        const int gy = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Y);
        for (int i=0; i<ESP_DISP_ORDER; i++)
            thetaY[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        w = pos.z*recipZ.z;
        const int gz = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Z);
        const real thetaZ = espDispHorner(spreadCoeffs, iz*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        int z = gz+iz;z -= (z>=ESP_DISP_GRID_SIZE_Z ? ESP_DISP_GRID_SIZE_Z : 0);
        for (int ix=0; ix<ESP_DISP_ORDER; ix++) {
            int x=gx+ix;x -= (x>=ESP_DISP_GRID_SIZE_X ? ESP_DISP_GRID_SIZE_X : 0);
            const real tx=c6*thetaX[ix];
            for (int iy=0; iy<ESP_DISP_ORDER; iy++) {
                int y=gy+iy;y -= (y>=ESP_DISP_GRID_SIZE_Y ? ESP_DISP_GRID_SIZE_Y : 0);
                const real txy=tx*thetaY[iy];
                const real add=txy*thetaZ;
                const int index=(x*ESP_DISP_GRID_SIZE_Y+y)*ESP_DISP_GRID_SIZE_Z+z;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                ATOMIC_ADD(&grid[index], (mm_ulong)realToFixedPoint(add));
#else
                ATOMIC_ADD(&grid[index], add);
#endif
            }
        }
    }
}

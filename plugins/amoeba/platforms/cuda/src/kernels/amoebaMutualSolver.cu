// Kernels for iterating mutually polarized dipoles to convergence with the DIIS method.  They compute the same thing as
// the ones in multipoleInducedField.cc, but with fewer and shorter launches:
//
//  - The previous dipoles are stored in a ring buffer, so they never need to be moved.
//  - The kernel that records the errors also computes the products of the error vectors.  When the last thread block has
//    finished, it determines the coefficients.
//  - All rows of the DIIS matrix are eliminated in parallel.
//
// The matrix elements and coefficients are ordered by position in the ring buffer.

/**
 * Add the new errors to the DIIS matrix, solve it, and record the total squared errors.  This is called by all threads of
 * one block.
 */
__device__ inline void solveMutualDipoles(const volatile real* __restrict__ partialSums, real* __restrict__ matrix, float* __restrict__ coefficients,
        float2* __restrict__ errors, int iteration) {
    __shared__ real sums[SOLVER_BLOCK_SIZE];
    const int slot = iteration%MAX_PREV_DIIS_DIPOLES;
    const int numPrev = min(iteration+1, MAX_PREV_DIIS_DIPOLES);

    // The solution is subject to the constraint that the coefficients add up to 1, which is enforced with a Lagrange
    // multiplier.  This leads to an extra row and column with index 0.  Every thread of the first warp holds one row in
    // registers.  The first element is the right hand side.

    const int rank = numPrev+1;
    const int row = LOCAL_ID;
    real a[MAX_PREV_DIIS_DIPOLES+2];
    #pragma unroll
    for (int j = 0; j < MAX_PREV_DIIS_DIPOLES+2; j++)
        a[j] = 0;
    if (row > 0 && row < rank) {
        #pragma unroll
        for (int j = 0; j < MAX_PREV_DIIS_DIPOLES; j++)
            if (j < numPrev)
                a[j+2] = matrix[(row-1)*MAX_PREV_DIIS_DIPOLES+j];
    }

    // Combine the partial sums.

    const int threadsPerSum = min(LOCAL_SIZE/(numPrev+1), 32);
    const int sumIndex = LOCAL_ID/threadsPerSum;
    real sum = 0;
    if (sumIndex <= numPrev)
        #pragma unroll 4
        for (int i = LOCAL_ID-sumIndex*threadsPerSum; i < NUM_GROUPS; i += threadsPerSum)
            sum += partialSums[i+sumIndex*NUM_GROUPS];
    sums[LOCAL_ID] = sum;
    SYNC_THREADS;
    if (LOCAL_ID >= 32)
        return;

    // The rest of the calculation is done by a single warp.

    sum = 0;
    if (row <= numPrev)
        for (int i = 0; i < threadsPerSum; i++)
            sum += sums[row*threadsPerSum+i];
    __syncwarp();
    sums[row] = sum;
    __syncwarp();
    if (row == 0)
        errors[iteration%NUM_STORED_ERRORS] = make_float2((float) sums[slot], (float) sums[numPrev]);

    // Replace the row and column that belong to the new errors.

    real total = 0;
    if (row > 0 && row < rank) {
        const int i = row-1;
        #pragma unroll
        for (int j = 0; j < MAX_PREV_DIIS_DIPOLES; j++)
            if (j < numPrev) {
                if (i == slot || j == slot) {
                    a[j+2] = (i == slot ? sums[j] : sums[i]);
                    matrix[i*MAX_PREV_DIIS_DIPOLES+j] = a[j+2];
                }
                total += FABS(a[j+2]);
            }
        a[1] = -1;
    }

    // The mean absolute value of the matrix elements is used for preconditioning it, which is essential for doing the
    // computation in single precision.

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        total += __shfl_xor_sync(0xFFFFFFFF, total, offset);
    const real mean = total/(numPrev*numPrev);
    if (row == 0) {
        a[0] = -1;
        #pragma unroll
        for (int j = 0; j < MAX_PREV_DIIS_DIPOLES; j++)
            a[j+2] = (j < numPrev ? -mean : (real) 0);
    }

    // Eliminate one column after the other.  The remaining ones are moved every time, so the current one always is a[1].

    int pivotColumn = -1;
    real pivot = 1;
    bool singular = false;
    #pragma unroll 1
    for (int column = 0; column < rank; column++) {
        // Find the row with the largest element among those that have not been used yet.  The sizes are compared as integers,
        // which contain the index of the row in the lowest bits.

        unsigned int largest = (row < rank && pivotColumn == -1 ? (__float_as_uint(fabsf((float) a[1]))&~31u)+row : 0);
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            largest = max(largest, __shfl_xor_sync(0xFFFFFFFF, largest, offset));
        singular = (largest < 32);
        if (singular)
            break;
        const int pivotRow = largest&31;
        const real pivotElement = __shfl_sync(0xFFFFFFFF, a[1], pivotRow);
        if (row == pivotRow) {
            pivotColumn = column;
            pivot = a[1];
        }
        const real scale = (row == pivotRow ? (real) 0 : a[1]/pivotElement);
        a[0] -= scale*__shfl_sync(0xFFFFFFFF, a[0], pivotRow);
        #pragma unroll
        for (int j = 1; j <= MAX_PREV_DIIS_DIPOLES; j++)
            a[j] = a[j+1]-scale*__shfl_sync(0xFFFFFFFF, a[j+1], pivotRow);
        a[MAX_PREV_DIIS_DIPOLES+1] = 0;
    }

    // Record the coefficients.  If the matrix is singular, simply use the most recent dipoles.

    if (singular) {
        if (row < numPrev)
            coefficients[row] = (row == slot ? 1 : 0);
    }
    else if (pivotColumn > 0)
        coefficients[pivotColumn-1] = (float) (mean*a[0]/pivot);
}

/**
 * Compute new dipoles from the field, and record them along with their errors.  Every thread block also computes its
 * contribution to the products of the new errors with all recorded ones, followed by the sum of the squared errors in the
 * polar dipoles.  This resets the induced field to 0, so it is ready to be computed again.
 */
KERNEL void recordMutualDipoles(const mm_long* __restrict__ fixedField, const mm_long* __restrict__ fixedFieldPolar, mm_long* __restrict__ inducedField,
        mm_long* __restrict__ inducedFieldPolar, const float* __restrict__ polarizability, const real* __restrict__ inducedDipole,
        const real* __restrict__ inducedDipolePolar, real* __restrict__ prevDipoles, real* __restrict__ prevDipolesPolar, real* __restrict__ prevErrors,
        volatile real* __restrict__ partialSums, real* __restrict__ matrix, float* __restrict__ coefficients, float2* __restrict__ errors,
        int* __restrict__ numFinishedBlocks, int iteration) {
    __shared__ real warpSum[SOLVER_BLOCK_SIZE/32][MAX_PREV_DIIS_DIPOLES+1];
    __shared__ bool isLastBlock;
    const real fieldScale = 1/(real) 0x100000000;
    const int slot = iteration%MAX_PREV_DIIS_DIPOLES;
    const int numPrev = min(iteration+1, MAX_PREV_DIIS_DIPOLES);
    real sums[MAX_PREV_DIIS_DIPOLES];
    #pragma unroll
    for (int i = 0; i < MAX_PREV_DIIS_DIPOLES; i++)
        sums[i] = 0;
    real polarError = 0;
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const real scale = polarizability[atom]*fieldScale;
        real error[3];
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            const int fieldIndex = atom+i*PADDED_NUM_ATOMS;
            const int dipoleIndex = 3*atom+i;
            const int prevIndex = 3*(atom+slot*NUM_ATOMS)+i;
            const real dipole = scale*(fixedField[fieldIndex]+inducedField[fieldIndex]);
            const real dipolePolar = scale*(fixedFieldPolar[fieldIndex]+inducedFieldPolar[fieldIndex]);
            const real errorPolar = dipolePolar-inducedDipolePolar[dipoleIndex];
            inducedField[fieldIndex] = 0;
            inducedFieldPolar[fieldIndex] = 0;
            prevDipoles[prevIndex] = dipole;
            prevDipolesPolar[prevIndex] = dipolePolar;
            error[i] = dipole-inducedDipole[dipoleIndex];
            prevErrors[prevIndex] = error[i];
            polarError += errorPolar*errorPolar;
        }

        // Multiply the error with the previous ones.  Load all of them before using any, so there is only one delay.

        real previous[MAX_PREV_DIIS_DIPOLES][3];
        #pragma unroll
        for (int i = 0; i < MAX_PREV_DIIS_DIPOLES; i++)
            #pragma unroll
            for (int j = 0; j < 3; j++)
                previous[i][j] = (i < numPrev && i != slot ? prevErrors[3*(atom+i*NUM_ATOMS)+j] : (real) 0);
        #pragma unroll
        for (int i = 0; i < MAX_PREV_DIIS_DIPOLES; i++)
            #pragma unroll
            for (int j = 0; j < 3; j++)
                sums[i] += error[j]*(i == slot ? error[j] : previous[i][j]);
    }

    // Add up the sums of all threads in the block.

    const int warp = LOCAL_ID/32;
    #pragma unroll
    for (int i = 0; i <= MAX_PREV_DIIS_DIPOLES; i++) {
        if (i <= numPrev) {
            real sum = (i == numPrev ? polarError : sums[min(i, MAX_PREV_DIIS_DIPOLES-1)]);
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
                sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
            if (LOCAL_ID%32 == 0)
                warpSum[warp][i] = sum;
        }
    }
    SYNC_THREADS;
    if (LOCAL_ID <= numPrev) {
        real sum = 0;
        for (int i = 0; i < LOCAL_SIZE/32; i++)
            sum += warpSum[i][LOCAL_ID];
        partialSums[GROUP_ID+LOCAL_ID*NUM_GROUPS] = sum;
    }

    // The sums of all blocks must be visible to the last one.

    __threadfence();
    SYNC_THREADS;
    if (LOCAL_ID == 0)
        isLastBlock = (atomicAdd(numFinishedBlocks, 1) == NUM_GROUPS-1);
    SYNC_THREADS;
    if (isLastBlock) {
        if (LOCAL_ID == 0)
            *numFinishedBlocks = 0;
        solveMutualDipoles(partialSums, matrix, coefficients, errors, iteration);
    }
}

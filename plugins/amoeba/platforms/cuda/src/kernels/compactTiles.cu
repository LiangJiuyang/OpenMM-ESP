/**
 * Infrastructure for kernels that only evaluate the atom pairs inside the cutoff.
 *
 * Only about a fifth of the 32x32 pairs in a typical tile of the neighbor list are inside the cutoff.  A loop over all
 * of them leaves most threads of every warp idle, which is expensive when the interaction is a long calculation.  The
 * kernels built on this file list the active pairs of a tile first, so every thread always has one to work on.
 *
 * Each thread block processes one tile at a time.  It copies the data for the tile's 64 atoms to shared memory, where any
 * thread can read any atom.  Atoms 0 to 31 are the "columns", which are always the atoms of one block.  Atoms 32 to 63
 * are the "rows": the atoms that block interacts with, or the other block of a tile with exclusions.  There are only a few
 * tiles per warp of the GPU, and evaluating a pair takes thousands of clock cycles, so it is important that all warps of
 * a block work on the same tile.
 *
 * Forces are accumulated in shared memory with 32 bit integer atomics, which the hardware executes directly.  (Atomic
 * additions of floats or 64 bit integers in shared memory become loops around a compare and swap.)  Pairs whose values
 * could overflow must be added to the 64 bit global buffers instead.
 */

#define TILE_ATOMS (2*TILE_SIZE)
#define TILE_WARPS (THREAD_BLOCK_SIZE/TILE_SIZE)
#define TILE_PARTS (THREAD_BLOCK_SIZE/TILE_ATOMS)
#define COLUMNS_PER_WARP (TILE_SIZE/TILE_WARPS)
#define PERIODIC_PARAMETERS real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ
#define PERIODIC_ARGUMENTS periodicBoxSize, invPeriodicBoxSize, periodicBoxVecX, periodicBoxVecY, periodicBoxVecZ

// Every multiprocessor has 65536 registers, which its threads share.  This attribute makes the compiler use few enough of
// them that at least N blocks of a kernel can run on a multiprocessor at the same time.

#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4)
#define MIN_CONCURRENT_BLOCKS(N) __maxnreg__(65536/((N)*THREAD_BLOCK_SIZE*8)*8)
#else
#define MIN_CONCURRENT_BLOCKS(N)
#endif

template <int NUM_INPUTS, int NUM_OUTPUTS>
struct CompactTile {
    float4 input[NUM_INPUTS][TILE_ATOMS];
    int output[NUM_OUTPUTS][TILE_ATOMS];
    int atom[TILE_ATOMS];    // the global index of each atom
    unsigned short pairs[TILE_SIZE*TILE_SIZE];
    int numPairs[TILE_WARPS];
    int tile;
};

/**
 * This describes what one thread does with the atoms of a tile.
 */
struct CompactTileAtom {
    int index;          // the global index of the atom this thread loads and stores
    int slot;           // the index of this atom in the tile
    int part;           // if there are more threads than atoms, they share the values to load and store
    bool isUsed;        // whether the atom has any interactions
    bool isDiagonal;    // whether the tile is for the interactions of a block with itself
    unsigned int mask;  // the columns that interact with row threadIdx.x%TILE_SIZE
};

/**
 * Get the index of the next tile for this thread block to process.  Tiles contain very different numbers of pairs, so
 * they are handed out one at a time.
 */
template <int NUM_INPUTS, int NUM_OUTPUTS>
__device__ inline int claimTile(CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data, unsigned int* __restrict__ tileCounter) {
    if (threadIdx.x == 0)
        data.tile = atomicAdd(tileCounter, 1);
    __syncthreads();
    return data.tile;
}

/**
 * Look up the atoms in a tile.  The tiles with exclusions come first, followed by the ones in the neighbor list.
 * The masks of the former still need to be combined with the result of findPairsInCutoff().  If FIND_PAIRS_IN_ALL_TILES is
 * defined, the neighbor list has no masks, and this applies to all tiles.
 *
 * @param exclusions    the exclusion flags for the tiles with exclusions, or NULL to include the excluded pairs
 */
__device__ inline CompactTileAtom getTileAtom(int tile, const unsigned int* __restrict__ exclusions, const int2* __restrict__ exclusionTiles,
        const int* __restrict__ tiles, const int* __restrict__ interactingAtoms, const unsigned int* __restrict__ interactionMasks) {
    const int lane = threadIdx.x%TILE_SIZE;
    CompactTileAtom atom;
    atom.slot = threadIdx.x%TILE_ATOMS;
    atom.part = threadIdx.x/TILE_ATOMS;
    int column, row;
    if (tile < NUM_TILES_WITH_EXCLUSIONS) {
        const int2 blocks = exclusionTiles[tile];
        column = blocks.y*TILE_SIZE + lane;
        row = blocks.x*TILE_SIZE + lane;
        atom.isDiagonal = (blocks.x == blocks.y);
        atom.mask = (row < NUM_ATOMS ? (exclusions == NULL ? 0xffffffffu : exclusions[tile*TILE_SIZE+lane]) : 0);
        if (atom.isDiagonal)
            atom.mask &= (1u<<lane)-1;
    }
    else {
        const int index = (tile-NUM_TILES_WITH_EXCLUSIONS)*TILE_SIZE + lane;
        const int block = tiles[tile-NUM_TILES_WITH_EXCLUSIONS];
        column = block*TILE_SIZE + lane;
        row = interactingAtoms[index];
        atom.isDiagonal = false;
#ifdef FIND_PAIRS_IN_ALL_TILES
        atom.mask = (row < NUM_ATOMS ? 0xffffffffu : 0);
#else
        atom.mask = interactionMasks[index];
#endif
#if PADDED_NUM_ATOMS > NUM_ATOMS
        if (block == NUM_BLOCKS-1)
            atom.mask &= 0xffffffffu>>(PADDED_NUM_ATOMS-NUM_ATOMS);
#endif
    }
    atom.index = (atom.slot < TILE_SIZE ? column : row);
    atom.isUsed = (atom.slot < TILE_SIZE || atom.mask != 0);
    return atom;
}

/**
 * Load the data for a tile, and set its outputs to zero.  The threads must be synchronized before the data is used.
 *
 * @param load    load(atom, i) returns the i'th input of an atom.  The first one must begin with its position.
 */
template <int NUM_INPUTS, int NUM_OUTPUTS, typename LOAD>
__device__ inline void loadTile(CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data, const CompactTileAtom& atom, LOAD load) {
    if (atom.isUsed) {
        #pragma unroll
        for (int i = 0; i < NUM_INPUTS; i += TILE_PARTS)
            if (i+atom.part < NUM_INPUTS)
                data.input[i+atom.part][atom.slot] = load(atom.index, i+atom.part);
    }
    #pragma unroll
    for (int i = 0; i < NUM_OUTPUTS; i += TILE_PARTS)
        if (i+atom.part < NUM_OUTPUTS)
            data.output[i+atom.part][atom.slot] = 0;
    if (atom.part == 0)
        data.atom[atom.slot] = atom.index;
}

/**
 * Find which columns are within the cutoff of row threadIdx.x%TILE_SIZE.  Each warp only checks the columns for which it
 * will list the pairs.
 */
template <int NUM_INPUTS, int NUM_OUTPUTS>
__device__ inline unsigned int findPairsInCutoff(const CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data, unsigned int mask, PERIODIC_PARAMETERS) {
    const float4 pos = data.input[0][TILE_SIZE+threadIdx.x%TILE_SIZE];
    const int firstColumn = threadIdx.x/TILE_SIZE*COLUMNS_PER_WARP;
    unsigned int inside = 0;
    if (mask != 0) {
        #pragma unroll
        for (int i = 0; i < COLUMNS_PER_WARP; i++) {
            const float4 pos2 = data.input[0][firstColumn+i];
            real3 delta = make_real3(pos2.x-pos.x, pos2.y-pos.y, pos2.z-pos.z);
#ifdef USE_PERIODIC
            APPLY_PERIODIC_TO_DELTA(delta)
#endif
            inside |= (dot(delta, delta) < CUTOFF_SQUARED ? 1u<<i : 0u);
        }
    }
    return mask & (inside<<firstColumn);
}

/**
 * List the pairs selected by the masks.  Each warp does this for some of the columns.  Every pass takes at most one pair
 * from each row, and the rows start at different columns, so pairs that are evaluated together rarely write to the same atom.
 */
template <int NUM_INPUTS, int NUM_OUTPUTS>
__device__ inline void listPairs(CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data, unsigned int mask) {
    const int lane = threadIdx.x%TILE_SIZE, warp = threadIdx.x/TILE_SIZE;
    const int firstColumn = warp*COLUMNS_PER_WARP;
    unsigned short* pairs = &data.pairs[firstColumn*TILE_SIZE];
    int numPairs = 0;
    mask = (mask>>firstColumn) & (0xffffffffu>>(TILE_SIZE-COLUMNS_PER_WARP));
    const int shift = lane%COLUMNS_PER_WARP;
    mask = ((mask>>shift) | (mask<<(COLUMNS_PER_WARP-shift))) & (0xffffffffu>>(TILE_SIZE-COLUMNS_PER_WARP));
    while (true) {
        const unsigned int active = BALLOT(mask != 0);
        if (active == 0)
            break;
        if (mask != 0) {
            const int column = firstColumn + ((__ffs(mask)-1+lane)&(COLUMNS_PER_WARP-1));
            pairs[numPairs+__popc(active & ((1u<<lane)-1))] = (unsigned short) ((column<<5) + lane);
            mask &= mask-1;
        }
        numPairs += __popc(active);
    }
    if (lane == 0)
        data.numPairs[warp] = numPairs;
}

/**
 * This is used for looping over the pairs that have been listed.
 */
struct CompactPairs {
    int count;                 // the total number of pairs
    int last[TILE_WARPS];      // the number of pairs in the first i+1 lists
    int skipped[TILE_WARPS];   // the number of unused elements in the i'th list

    template <int NUM_INPUTS, int NUM_OUTPUTS>
    __device__ __forceinline__ CompactPairs(const CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data) : count(0) {
        #pragma unroll
        for (int i = 0; i < TILE_WARPS; i++) {
            const int numPairs = data.numPairs[i];
            count += numPairs;
            last[i] = count;
            skipped[i] = COLUMNS_PER_WARP*TILE_SIZE-numPairs;
        }
    }
    /** Get the position of a pair in the array. */
    __device__ __forceinline__ int getPosition(int pair) const {
        int position = pair;
        #pragma unroll
        for (int i = 0; i < TILE_WARPS-1; i++)
            position += (pair >= last[i] ? skipped[i] : 0);
        return position;
    }
};

/**
 * Evaluate the first N functions in a table of cubic polynomials.  See CubicTables.h.
 *
 * @param x        the distance in units of the length of a segment
 * @param stride   the number of functions in the table
 */
template <int N>
__device__ __forceinline__ void evaluateCubics(real x, const float4* __restrict__ table, int stride, real (&values)[N]) {
    const int segment = min((int) x, CUBIC_SEGMENTS-1);
    const real t = x-segment;
    table += segment*stride;
    #pragma unroll
    for (int i = 0; i < N; i++) {
        const float4 c = table[i];
        values[i] = c.x+t*(c.y+t*(c.z+t*c.w));
    }
}

/**
 * Add a vector to three consecutive outputs of an atom in a tile.
 *
 * @param bits     the number of fractional bits in the outputs
 */
template <int NUM_INPUTS, int NUM_OUTPUTS>
__device__ inline void addToTile(CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data, int firstOutput, int bits, int index, real3 v) {
    atomicAdd(&data.output[firstOutput][index], __float2int_rn(v.x*(1<<bits)));
    atomicAdd(&data.output[firstOutput+1][index], __float2int_rn(v.y*(1<<bits)));
    atomicAdd(&data.output[firstOutput+2][index], __float2int_rn(v.z*(1<<bits)));
}

/**
 * Add three consecutive outputs of a tile to a global buffer.
 *
 * @param part     the part of the threads that should do this
 * @param shift    the difference between the number of fractional bits in the buffer (32) and in the outputs
 */
template <int NUM_INPUTS, int NUM_OUTPUTS>
__device__ inline void storeTile(const CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data, int firstOutput, int part, int shift, const CompactTileAtom& atom,
        mm_ulong* __restrict__ buffers) {
    if (atom.isUsed && (TILE_PARTS == 1 || atom.part == part)) {
        #pragma unroll
        for (int i = 0; i < 3; i++)
            atomicAdd(&buffers[atom.index+i*PADDED_NUM_ATOMS], (mm_ulong) (((mm_long) data.output[firstOutput+i][atom.slot])<<shift));
    }
}

/**
 * Get the sum of the absolute values of a vector's components.  It is not finite if any component is not finite, so
 * comparing it to a limit also rejects those.
 */
__device__ inline real sumOfMagnitudes(real3 v) {
    return fabs(v.x)+fabs(v.y)+fabs(v.z);
}

/**
 * Add a vector for one atom to a global buffer.
 */
__device__ inline void storeVector(real3 v, int atom, mm_ulong* __restrict__ buffers) {
    atomicAdd(&buffers[atom], (mm_ulong) realToFixedPoint(v.x));
    atomicAdd(&buffers[atom+PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(v.y));
    atomicAdd(&buffers[atom+2*PADDED_NUM_ATOMS], (mm_ulong) realToFixedPoint(v.z));
}

/**
 * Reserve memory for storing the pairs of a tile (see StoredPairs.h).  The number of elements is rounded up so that the
 * memory accessed by every warp is aligned.
 *
 * @return the index of the first pair, or -1 if there is not enough memory
 */
template <int NUM_INPUTS, int NUM_OUTPUTS>
__device__ inline int reservePairs(CompactTile<NUM_INPUTS, NUM_OUTPUTS>& data, int tile, unsigned int numPairs, unsigned int* __restrict__ numStoredPairs,
        int2* __restrict__ storedTiles, unsigned int maxStoredPairs) {
    if (threadIdx.x == 0) {
        const unsigned int size = TILE_SIZE*((numPairs+TILE_SIZE-1)/TILE_SIZE);
        const unsigned int first = atomicAdd(numStoredPairs, size);
        if (first >= 0x80000000u)
            atomicMin(numStoredPairs, 0x80000000u); // This prevents an overflow of the counter.
        data.tile = (first+size <= maxStoredPairs ? (int) first : -1);
        storedTiles[tile] = make_int2(data.tile, numPairs);
    }
    __syncthreads();
    return data.tile;
}

/**
 * This is the part of the kernels that is common to all of them.  BEGIN_TILES processes every tile, and declares
 *
 *     data             the shared memory of the current tile
 *     tile             its index
 *     hasExclusions    whether it is one of the tiles with exclusions
 *     atom             the atom this thread loads and stores
 *     pairs            the pairs that have been listed
 *
 * It must be followed by BEGIN_PAIRS, which loops over the pairs in the tile, and declares
 *
 *     pair             the pair in the format used by listPairs()
 *     column, row      the indices of the two atoms in the tile
 *     pos1, pos2       their first inputs
 *     delta            the displacement from the column atom to the row atom
 *     r, rInv, r2      their distance, its inverse, and its square
 *
 * The neighbor list includes a few pairs just outside the cutoff.  OUTSIDE is executed for them.
 */
#define TILE_PARAMETERS unsigned int* __restrict__ tileCounters, int counterIndex, const unsigned int* __restrict__ exclusions, \
        const int2* __restrict__ exclusionTiles, const int* __restrict__ tiles, const int* __restrict__ interactingAtoms, \
        const unsigned int* __restrict__ interactionMasks, const unsigned int* __restrict__ interactionCount, unsigned int maxTiles, \
        PERIODIC_PARAMETERS

#define LOAD_TILES(INPUTS, OUTPUTS, EXCLUSIONS, LOAD) \
    if (interactionCount[0] > maxTiles) \
        return; /* There wasn't enough memory for the neighbor list. */ \
    const int numTiles = NUM_TILES_WITH_EXCLUSIONS+interactionCount[0]; \
    __shared__ CompactTile<INPUTS, OUTPUTS> data; \
    while (true) { \
        const int tile = claimTile(data, &tileCounters[counterIndex]); \
        if (tile >= numTiles) \
            break; \
        const bool hasExclusions = (tile < NUM_TILES_WITH_EXCLUSIONS); \
        CompactTileAtom atom = getTileAtom(tile, EXCLUSIONS, exclusionTiles, tiles, interactingAtoms, interactionMasks); \
        loadTile(data, atom, LOAD);

#ifdef FIND_PAIRS_IN_ALL_TILES
#define NEEDS_CUTOFF_CHECK true
#else
#define NEEDS_CUTOFF_CHECK hasExclusions
#endif

#define LIST_PAIRS \
        if (NEEDS_CUTOFF_CHECK) { \
            __syncthreads(); \
            atom.mask = findPairsInCutoff(data, atom.mask, PERIODIC_ARGUMENTS); \
        } \
        listPairs(data, atom.mask);

#define BEGIN_TILES(INPUTS, OUTPUTS, EXCLUSIONS, LOAD) \
    LOAD_TILES(INPUTS, OUTPUTS, EXCLUSIONS, LOAD) \
        LIST_PAIRS \
        __syncthreads(); \
        const CompactPairs pairs(data);

#ifdef USE_PERIODIC
#define COMPACT_TILE_APPLY_PERIODIC(delta) APPLY_PERIODIC_TO_DELTA(delta)
#else
#define COMPACT_TILE_APPLY_PERIODIC(delta)
#endif

#define LOAD_PAIR \
            const int column = pair>>5; \
            const int row = TILE_SIZE + (pair&31); \
            const float4 pos1 = data.input[0][column]; \
            const float4 pos2 = data.input[0][row]; \
            real3 delta = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z); \
            COMPACT_TILE_APPLY_PERIODIC(delta)

#define BEGIN_PAIRS(OUTSIDE) \
        for (int i = LOCAL_ID; i < pairs.count; i += THREAD_BLOCK_SIZE) { \
            const int pair = data.pairs[pairs.getPosition(i)]; \
            LOAD_PAIR \
            const real r2 = dot(delta, delta); \
            if (r2 >= CUTOFF_SQUARED) { \
                OUTSIDE \
                continue; \
            } \
            const real rInv = RSQRT(r2); \
            const real r = r2*rInv;

/**
 * BEGIN_STORED_TILES and BEGIN_STORED_PAIRS are used by kernels that process pairs stored by another kernel.  They declare
 * the same variables, except that r, rInv, and r2 are replaced by
 *
 *     coefficients     the values that were stored for the pair
 *
 * The argument of BEGIN_STORED_PAIRS is a function of r and rInv that returns the same values.  It is used for tiles that
 * could not be stored.
 */
#define STORED_PAIR_PARAMETERS , int2* __restrict__ storedTiles, unsigned short* __restrict__ storedPairs, float2* __restrict__ storedCoefficients

#define BEGIN_STORED_TILES(INPUTS, OUTPUTS, EXCLUSIONS, LOAD) \
    LOAD_TILES(INPUTS, OUTPUTS, EXCLUSIONS, LOAD) \
        const int firstPair = storedTiles[tile].x; \
        if (firstPair < 0) { \
            LIST_PAIRS \
        } \
        __syncthreads(); \
        const CompactPairs pairs(data); \
        const int numPairs = (firstPair < 0 ? pairs.count : storedTiles[tile].y);

#define BEGIN_STORED_PAIRS(...) \
        for (int i = LOCAL_ID; i < numPairs; i += THREAD_BLOCK_SIZE) { \
            const int pair = (firstPair < 0 ? data.pairs[pairs.getPosition(i)] : storedPairs[firstPair+i]); \
            LOAD_PAIR \
            float2 coefficients; \
            if (!STORE_COEFFICIENTS || firstPair < 0) { \
                const real r2 = dot(delta, delta); \
                if (r2 >= CUTOFF_SQUARED) \
                    continue; \
                const real rInv = RSQRT(r2); \
                const real r = r2*rInv; \
                coefficients = (__VA_ARGS__)(r, rInv); \
            } \
            else \
                coefficients = storedCoefficients[firstPair+i];

/**
 * Store the coefficients of a pair.  This is used inside BEGIN_PAIRS after the result of reservePairs() has been assigned
 * to firstPair.
 */
#ifndef STORE_PAIRS
#define STORE_PAIR(COEFFICIENTS)
#else
#define STORE_PAIR(COEFFICIENTS) \
            if (firstPair >= 0) { \
                storedPairs[firstPair+i] = (unsigned short) pair; \
                if (STORE_COEFFICIENTS) \
                    storedCoefficients[firstPair+i] = COEFFICIENTS; \
            }
#endif

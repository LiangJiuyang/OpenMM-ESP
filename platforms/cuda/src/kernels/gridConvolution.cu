/**
 * Convolution on the reciprocal space grid of ESP: the bricks produced by spreading are added up and transformed with an
 * FFT, the result is multiplied by a real function of the wave vector, and it is transformed back.  This is equivalent to
 * calling sumBricks() and an FFT library, but it takes advantage of things the library cannot know.
 *
 *  - The multiplier is zero outside of a sphere.  Wave vectors that lie outside are neither computed nor stored.
 *  - Steps that are independent of each other can be combined in a single kernel.  For small grids this matters more than
 *    the amount of work, because every kernel takes some microseconds even if it has almost nothing to do.
 *
 * There is one kernel for each axis.  The first one also adds up the bricks, and the one for x includes the multiplication
 * and the inverse transform.  For small grids INVERSE_PLANES is defined.  In that case the inverse transforms along y and z
 * are done by a single kernel, in which each thread block processes all points with the same x.
 *
 * The data is passed between the kernels in two arrays.  work1 contains the grid between the transforms along z and y, with
 * index [x][kz][y].  work2 contains it between the transforms along y and x, with index [column][x].  A column is a pair
 * (ky, kz) for which the multiplier is not zero for all kx.  columnIndex contains the index of the column for each pair, or -1.
 *
 * If REAL_GRID is defined the grid is real, and only kz >= 0 is stored.  Two lines along z are combined to the real and
 * imaginary parts of one complex line.  Otherwise the grid is complex.
 *
 * Each transform of length N = RADIX1*RADIX2 is done in two stages.  A thread block processes a batch of lines, and uses
 * shared memory to exchange data between the stages.  This file is compiled after gridBricks.cu.
 */

/**
 * Multiply by i or -i, depending on the sign of the exponent in the transform.
 */
template <int SIGN>
__device__ __forceinline__ float2 rotate(float2 a) {
    return (SIGN < 0 ? make_float2(a.y, -a.x) : make_float2(-a.y, a.x));
}

/**
 * Multiply by cos(x)+i*SIGN*sin(x), where w contains the cosine and sine.
 */
template <int SIGN>
__device__ __forceinline__ float2 applyTwiddle(float2 a, float2 w) {
    return make_float2(a.x*w.x-SIGN*a.y*w.y, a.y*w.x+SIGN*a.x*w.y);
}

/**
 * Discrete Fourier transform of a small number of values.  SIGN is the sign of the exponent.
 */
template <int N, int SIGN> struct DFT;

template <int SIGN> struct DFT<1, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
    }
};

template <int SIGN> struct DFT<2, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float2 a = v[0], b = v[1];
        v[0] = a+b;
        v[1] = a-b;
    }
};

template <int SIGN> struct DFT<4, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float2 a = v[0]+v[2], b = v[0]-v[2], c = v[1]+v[3], d = rotate<SIGN>(v[1]-v[3]);
        v[0] = a+c;
        v[1] = b+d;
        v[2] = a-c;
        v[3] = b-d;
    }
};

template <int SIGN> struct DFT<8, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float s = 0.707106781186547524f;
        float2 a[4] = {v[0], v[2], v[4], v[6]}, b[4] = {v[1], v[3], v[5], v[7]};
        DFT<4, SIGN>::transform(a);
        DFT<4, SIGN>::transform(b);
        b[1] = make_float2(s*(b[1].x-SIGN*b[1].y), s*(b[1].y+SIGN*b[1].x));
        b[2] = rotate<SIGN>(b[2]);
        b[3] = make_float2(s*(-b[3].x-SIGN*b[3].y), s*(-b[3].y+SIGN*b[3].x));
        for (int i = 0; i < 4; i++) {
            v[i] = a[i]+b[i];
            v[i+4] = a[i]-b[i];
        }
    }
};

/**
 * Transform with an odd prime length.  c and s contain the cosine and sine of 2*pi*i/N.
 */
template <int N, int SIGN>
__device__ __forceinline__ void transformPrime(float2* v, const float* c, const float* s) {
    float2 sum[N/2+1], diff[N/2+1];
    const float2 first = v[0];
#pragma unroll
    for (int j = 1; j <= N/2; j++) {
        sum[j] = v[j]+v[N-j];
        diff[j] = rotate<SIGN>(v[j]-v[N-j]);
        v[0] += sum[j];
    }
#pragma unroll
    for (int k = 1; k <= N/2; k++) {
        float2 even = first, odd = make_float2(0);
#pragma unroll
        for (int j = 1; j <= N/2; j++) {
            even += c[(j*k)%N]*sum[j];
            odd += s[(j*k)%N]*diff[j];
        }
        v[k] = even+odd;
        v[N-k] = even-odd;
    }
}

template <int SIGN> struct DFT<3, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float2 sum = v[1]+v[2], diff = 0.866025403784438647f*rotate<SIGN>(v[1]-v[2]);
        const float2 a = v[0]-0.5f*sum;
        v[0] += sum;
        v[1] = a+diff;
        v[2] = a-diff;
    }
};

template <int SIGN> struct DFT<5, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float c[] = {1.0f, 0.309016994374947424f, -0.809016994374947424f, -0.809016994374947424f, 0.309016994374947424f};
        const float s[] = {0.0f, 0.951056516295153572f, 0.587785252292473129f, -0.587785252292473129f, -0.951056516295153572f};
        transformPrime<5, SIGN>(v, c, s);
    }
};

template <int SIGN> struct DFT<7, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float c[] = {1.0f, 0.623489801858733531f, -0.222520933956314404f, -0.900968867902419126f, -0.900968867902419126f,
                -0.222520933956314404f, 0.623489801858733531f};
        const float s[] = {0.0f, 0.781831482468029809f, 0.974927912181823607f, 0.433883739117558120f, -0.433883739117558120f,
                -0.974927912181823607f, -0.781831482468029809f};
        transformPrime<7, SIGN>(v, c, s);
    }
};

template <int SIGN> struct DFT<11, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float c[] = {1.0f, 0.841253532831181169f, 0.415415013001886436f, -0.142314838273285140f, -0.654860733945285064f,
                -0.959492973614497390f, -0.959492973614497390f, -0.654860733945285064f, -0.142314838273285140f,
                0.415415013001886436f, 0.841253532831181169f};
        const float s[] = {0.0f, 0.540640817455597582f, 0.909631995354518371f, 0.989821441880932732f, 0.755749574354258283f,
                0.281732556841429698f, -0.281732556841429698f, -0.755749574354258283f, -0.989821441880932732f,
                -0.909631995354518371f, -0.540640817455597582f};
        transformPrime<11, SIGN>(v, c, s);
    }
};

template <int SIGN> struct DFT<13, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float c[] = {1.0f, 0.885456025653209896f, 0.568064746731155810f, 0.120536680255323008f, -0.354604887042535626f,
                -0.748510748171101098f, -0.970941817426052027f, -0.970941817426052027f, -0.748510748171101098f,
                -0.354604887042535626f, 0.120536680255323008f, 0.568064746731155810f, 0.885456025653209896f};
        const float s[] = {0.0f, 0.464723172043768545f, 0.822983865893656450f, 0.992708874098054098f, 0.935016242685414804f,
                0.663122658240795316f, 0.239315664287557669f, -0.239315664287557669f, -0.663122658240795316f,
                -0.935016242685414804f, -0.992708874098054098f, -0.822983865893656450f, -0.464723172043768545f};
        transformPrime<13, SIGN>(v, c, s);
    }
};

/**
 * Transform with length A*B, where A and B have no common factor.  In this case no multiplication by phase factors is
 * needed between the two steps (Good-Thomas algorithm).
 */
template <int A, int B, int SIGN>
__device__ __forceinline__ void transformCoprime(float2* v) {
    float2 u[A*B];
#pragma unroll
    for (int b = 0; b < B; b++) {
        float2 w[A];
#pragma unroll
        for (int a = 0; a < A; a++)
            w[a] = v[(B*a+A*b)%(A*B)];
        DFT<A, SIGN>::transform(w);
#pragma unroll
        for (int a = 0; a < A; a++)
            u[a*B+b] = w[a];
    }
#pragma unroll
    for (int a = 0; a < A; a++)
        DFT<B, SIGN>::transform(&u[a*B]);
#pragma unroll
    for (int i = 0; i < A*B; i++)
        v[i] = u[(i%A)*B+i%B];
}

/**
 * Transform with length A*B, for any A and B.  c and s contain the cosine and sine of 2*pi*i/(A*B).
 */
template <int A, int B, int SIGN>
__device__ __forceinline__ void transformComposite(float2* v, const float* c, const float* s) {
    float2 u[A*B];
#pragma unroll
    for (int b = 0; b < B; b++) {
        float2 w[A];
#pragma unroll
        for (int a = 0; a < A; a++)
            w[a] = v[B*a+b];
        DFT<A, SIGN>::transform(w);
        u[b] = w[0];
#pragma unroll
        for (int a = 1; a < A; a++)
            u[a*B+b] = (b == 0 ? w[a] : applyTwiddle<SIGN>(w[a], make_float2(c[a*b], s[a*b])));
    }
#pragma unroll
    for (int a = 0; a < A; a++)
        DFT<B, SIGN>::transform(&u[a*B]);
#pragma unroll
    for (int i = 0; i < A*B; i++)
        v[i] = u[(i%A)*B+i/A];
}

template <int SIGN> struct DFT<6, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<2, 3, SIGN>(v);}
};
template <int SIGN> struct DFT<10, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<2, 5, SIGN>(v);}
};
template <int SIGN> struct DFT<12, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<3, 4, SIGN>(v);}
};
template <int SIGN> struct DFT<14, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<2, 7, SIGN>(v);}
};
template <int SIGN> struct DFT<15, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<3, 5, SIGN>(v);}
};
template <int SIGN> struct DFT<18, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<2, 9, SIGN>(v);}
};
template <int SIGN> struct DFT<20, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<4, 5, SIGN>(v);}
};
template <int SIGN> struct DFT<21, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {transformCoprime<3, 7, SIGN>(v);}
};
template <int SIGN> struct DFT<9, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float c[] = {1.0f, 0.766044443118978035f, 0.173648177666930349f, -0.5f, -0.939692620785908384f};
        const float s[] = {0.0f, 0.642787609686539326f, 0.984807753012208059f, 0.866025403784438647f, 0.342020143325668733f};
        transformComposite<3, 3, SIGN>(v, c, s);
    }
};
template <int SIGN> struct DFT<16, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float c[] = {1.0f, 0.923879532511286756f, 0.707106781186547524f, 0.382683432365089772f, 0.0f, -0.382683432365089772f,
                -0.707106781186547524f, -0.923879532511286756f, -1.0f, -0.923879532511286756f};
        const float s[] = {0.0f, 0.382683432365089772f, 0.707106781186547524f, 0.923879532511286756f, 1.0f, 0.923879532511286756f,
                0.707106781186547524f, 0.382683432365089772f, 0.0f, -0.382683432365089772f};
        transformComposite<4, 4, SIGN>(v, c, s);
    }
};

template <int SIGN> struct DFT<25, SIGN> {
    __device__ __forceinline__ static void transform(float2* v) {
        const float c[] = {1.0f, 0.968583161128631119f, 0.876306680043863587f, 0.728968627421411523f, 0.535826794978996618f,
                0.309016994374947424f, 0.062790519529313376f, -0.187381314585724630f, -0.425779291565072649f, -0.637423989748689710f,
                -0.809016994374947424f, -0.929776485888251404f, -0.992114701314477832f, -0.992114701314477832f, -0.929776485888251404f,
                -0.809016994374947424f, -0.637423989748689710f};
        const float s[] = {0.0f, 0.248689887164854788f, 0.481753674101715275f, 0.684547105928688673f, 0.844327925502015078f,
                0.951056516295153572f, 0.998026728428271562f, 0.982287250728688682f, 0.904827052466019528f, 0.770513242775789231f,
                0.587785252292473129f, 0.368124552684677959f, 0.125333233564304245f, -0.125333233564304245f, -0.368124552684677959f,
                -0.587785252292473129f, -0.770513242775789231f};
        transformComposite<5, 5, SIGN>(v, c, s);
    }
};

/**
 * One line of data in shared memory, and the two stages of transforming it.  Thread i < R2 processes the points i+R2*j in
 * the first stage.  Thread i < R1 processes the points i+R1*j of the result in the second one.
 */
template <int N, int R1, int R2>
struct Line {
    float2 data[N+(N+1)%2];

    /**
     * v contains the points i+R2*j.  twiddle contains the cosine and sine of 2*pi*i/N.
     */
    template <int SIGN>
    __device__ __forceinline__ void firstStage(int i, float2 (&v)[R1], const float2* twiddle) {
        DFT<R1, SIGN>::transform(v);
        store(i, v, twiddle, SIGN);
    }
    __device__ __forceinline__ void store(int i, const float2 (&v)[R1], const float2* twiddle, int sign) {
        data[i*R1] = v[0];
#pragma unroll
        for (int j = 1; j < R1; j++)
            data[i*R1+j] = (sign < 0 ? applyTwiddle<-1>(v[j], twiddle[i*j]) : applyTwiddle<1>(v[j], twiddle[i*j]));
    }
    /**
     * On exit, v contains the points i+R1*j of the result.
     */
    template <int SIGN>
    __device__ __forceinline__ void secondStage(int i, float2 (&v)[R2]) const {
#pragma unroll
        for (int j = 0; j < R2; j++)
            v[j] = data[i+R1*j];
        DFT<R2, SIGN>::transform(v);
    }
};

union LineX {
    Line<GRID_SIZE_X, RADIX1_X, RADIX2_X> forward;
    Line<GRID_SIZE_X, RADIX2_X, RADIX1_X> inverse;
};
union LineY {
    Line<GRID_SIZE_Y, RADIX1_Y, RADIX2_Y> forward;
    Line<GRID_SIZE_Y, RADIX2_Y, RADIX1_Y> inverse;
};
union LineZ {
    Line<GRID_SIZE_Z, RADIX1_Z, RADIX2_Z> forward;
    Line<GRID_SIZE_Z, RADIX2_Z, RADIX1_Z> inverse;
};

// The number of threads that process one line.

#define THREADS_X (RADIX1_X > RADIX2_X ? RADIX1_X : RADIX2_X)
#define THREADS_Y (RADIX1_Y > RADIX2_Y ? RADIX1_Y : RADIX2_Y)
#define THREADS_Z (RADIX1_Z > RADIX2_Z ? RADIX1_Z : RADIX2_Z)

__constant__ const float2 twiddleX[] = {TWIDDLE_X};
__constant__ const float2 twiddleY[] = {TWIDDLE_Y};
__constant__ const float2 twiddleZ[] = {TWIDDLE_Z};

// The grid that is transformed.  LINES_PER_PLANE is the number of transforms along z for each value of x, and Y_PER_LINE is
// the number of values of y that are combined in each of them.

#ifdef REAL_GRID
typedef float GridValue;
#define Y_PER_LINE 2
#else
typedef float2 GridValue;
#define Y_PER_LINE 1
#endif
#define LINES_PER_PLANE ((GRID_SIZE_Y+Y_PER_LINE-1)/Y_PER_LINE)
#define PADDED_SIZE_Y (LINES_PER_PLANE*Y_PER_LINE)

/**
 * Get where a wave number is stored along one axis, or -1 if it is not needed.  MAX_K_* is the largest magnitude of the
 * ones that are needed, and NUM_K_* is their number.
 */
__device__ __forceinline__ int getStoredIndex(int k, int gridSize, int maxK, int numK) {
    return (numK == gridSize || k <= maxK ? k : (k >= gridSize-maxK ? k-gridSize+numK : -1));
}

/**
 * Add up the padded bricks for the points of some lines along z.  This is executed by all threads of a block.  Each thread
 * computes the points of one line that are in the same brick.  POSITION is a function that returns the x and y of a line.
 * Nothing is done if x is negative.  If y is outside of the grid, the density is zero.  STORE is a function that stores the
 * density at one point.
 */
template <class T, class POSITION, class STORE>
__device__ __forceinline__ void loadDensity(int numLines, const T* RESTRICT brickGrid, POSITION position, STORE store) {
    for (int i = LOCAL_ID; i < numLines*BRICKS_Z; i += LOCAL_SIZE) {
        const int line = i/BRICKS_Z;
        const int2 pos = position(line);
        if (pos.x < 0)
            continue;
        const BrickOverlap<OVERLAP_X> x(getBrick(pos.x, GRID_SIZE_X, BRICKS_X), GRID_SIZE_X, BRICKS_X);
        const BrickOverlap<OVERLAP_Y> y(getBrick(min(pos.y, GRID_SIZE_Y-1), GRID_SIZE_Y, BRICKS_Y), GRID_SIZE_Y, BRICKS_Y);
        const BrickOverlap<OVERLAP_Z> z(i-line*BRICKS_Z, GRID_SIZE_Z, BRICKS_Z);
        const T zero = {};
        T sum[BRICK_SIZE_Z];
#pragma unroll
        for (int j = 0; j < BRICK_SIZE_Z; j++)
            sum[j] = zero;
        for (int jx = 0; jx < OVERLAP_X; jx++) {
            const int px = pos.x-x.start+x.distance[jx];
            const int layer = getStoredLayer(x.index[jx]);
            for (int jy = 0; jy < OVERLAP_Y; jy++) {
                const int py = pos.y-y.start+y.distance[jy];
                if (px >= PADDED_BRICK_X || py >= PADDED_BRICK_Y)
                    continue;

                // Load all values before using the first one.  The number of loads that have to wait for a previous one
                // determines how long this takes.

                T value[OVERLAP_Z][BRICK_SIZE_Z];
#pragma unroll
                for (int jz = 0; jz < OVERLAP_Z; jz++) {
                    const int brick = (layer*BRICKS_Y+y.index[jy])*BRICKS_Z+z.index[jz];
                    const T* source = &brickGrid[brick*PADDED_BRICK_SIZE+(px*BRICK_STRIDE_Y+py)*BRICK_STRIDE_Z+z.distance[jz]];
#pragma unroll
                    for (int j = 0; j < BRICK_SIZE_Z; j++)
                        value[jz][j] = source[j];
                }
#pragma unroll
                for (int jz = 0; jz < OVERLAP_Z; jz++)
#pragma unroll
                    for (int j = 0; j < BRICK_SIZE_Z; j++)
                        sum[j] += (j+z.distance[jz] < PADDED_BRICK_Z ? value[jz][j] : zero);
            }
        }
#pragma unroll
        for (int j = 0; j < BRICK_SIZE_Z; j++)
            if (j < z.size)
                store(line, z.start+j, pos.y < GRID_SIZE_Y ? sum[j] : zero);
    }
    SYNC_THREADS;
}

/**
 * Store the density in the input of a transform along z.  In a complex grid, a real density is the real part.
 */
__device__ __forceinline__ void storeDensity(float2& dest, int line, float value) {
#ifdef REAL_GRID
    if (line%2 == 0)
        dest.x = value;
    else
        dest.y = value;
#else
    dest = make_float2(value, 0);
#endif
}
__device__ __forceinline__ void storeDensity(float2& dest, int line, float2 value) {
    dest = value;
}

/**
 * Transform a line along z.  This is executed by all threads of a block.  On entry, the line contains the density.  STORE
 * is a function that stores the result for one kz and y.
 */
template <class STORE>
__device__ __forceinline__ void forwardTransformLineZ(LineZ& line, int thread, bool active, int y, STORE store) {
    float2 u[RADIX1_Z];
    if (active && thread < RADIX2_Z) {
#pragma unroll
        for (int j = 0; j < RADIX1_Z; j++)
            u[j] = line.forward.data[thread+RADIX2_Z*j];
        DFT<RADIX1_Z, -1>::transform(u);
    }
    SYNC_THREADS;
    if (active && thread < RADIX2_Z)
        line.forward.store(thread, u, twiddleZ, -1);
    SYNC_THREADS;
    float2 v[RADIX2_Z];
    if (active && thread < RADIX1_Z)
        line.forward.secondStage<-1>(thread, v);
#ifdef REAL_GRID
    // Separate the transforms of the two real lines.

    SYNC_THREADS;
    if (active && thread < RADIX1_Z)
#pragma unroll
        for (int j = 0; j < RADIX2_Z; j++)
            line.forward.data[thread+RADIX1_Z*j] = v[j];
    SYNC_THREADS;
    if (active)
        for (int k = thread; k < NUM_K_Z; k += THREADS_Z) {
            const float2 a = line.forward.data[k], b = line.forward.data[k == 0 ? 0 : GRID_SIZE_Z-k];
            store(k, y, make_float2(0.5f*(a.x+b.x), 0.5f*(a.y-b.y)));
            store(k, y+1, make_float2(0.5f*(a.y+b.y), 0.5f*(b.x-a.x)));
        }
#else
    if (active && thread < RADIX1_Z)
#pragma unroll
        for (int j = 0; j < RADIX2_Z; j++) {
            const int k = getStoredIndex(thread+RADIX1_Z*j, GRID_SIZE_Z, MAX_K_Z, NUM_K_Z);
            if (k != -1)
                store(k, y, v[j]);
        }
#endif
    SYNC_THREADS;
}

/**
 * Transform the density along y.  LOAD is a function that returns the input for one y.
 */
template <class LOAD>
__device__ __forceinline__ void forwardTransformLineY(LineY& line, int thread, bool active, int x, int kz, LOAD load, float2* RESTRICT work2,
        const int* RESTRICT columnIndex) {
    if (active && thread < RADIX2_Y) {
        float2 v[RADIX1_Y];
#pragma unroll
        for (int j = 0; j < RADIX1_Y; j++)
            v[j] = load(thread+RADIX2_Y*j);
        line.forward.firstStage<-1>(thread, v, twiddleY);
    }
    SYNC_THREADS;
    if (active && thread < RADIX1_Y) {
        float2 v[RADIX2_Y];
        line.forward.secondStage<-1>(thread, v);
#pragma unroll
        for (int j = 0; j < RADIX2_Y; j++) {
            const int ky = getStoredIndex(thread+RADIX1_Y*j, GRID_SIZE_Y, MAX_K_Y, NUM_K_Y);
            const int column = (ky == -1 ? -1 : columnIndex[kz*NUM_K_Y+ky]);
            if (column != -1)
                work2[column*GRID_SIZE_X+x] = v[j];
        }
    }
    SYNC_THREADS;
}

/**
 * Transform the result back along y.  STORE is a function that stores the result for one y.
 */
template <class STORE>
__device__ __forceinline__ void inverseTransformLineY(LineY& line, int thread, bool active, int x, int kz, const float2* RESTRICT work2,
        const int* RESTRICT columnIndex, STORE store) {
    if (active && thread < RADIX1_Y) {
        float2 v[RADIX2_Y];
#pragma unroll
        for (int j = 0; j < RADIX2_Y; j++) {
            const int ky = getStoredIndex(thread+RADIX1_Y*j, GRID_SIZE_Y, MAX_K_Y, NUM_K_Y);
            const int column = (ky == -1 ? -1 : columnIndex[kz*NUM_K_Y+ky]);
            v[j] = (column == -1 ? make_float2(0) : work2[column*GRID_SIZE_X+x]);
        }
        line.inverse.firstStage<1>(thread, v, twiddleY);
    }
    SYNC_THREADS;
    if (active && thread < RADIX2_Y) {
        float2 v[RADIX1_Y];
        line.inverse.secondStage<1>(thread, v);
#pragma unroll
        for (int j = 0; j < RADIX1_Y; j++)
            store(thread+RADIX2_Y*j, v[j]);
    }
    SYNC_THREADS;
}

/**
 * Transform the result back along z, and write it to the grid.  LOAD is a function that returns the input for one kz and y.
 */
template <class LOAD>
__device__ __forceinline__ void inverseTransformLineZ(LineZ& line, int thread, bool active, int x, int y, LOAD load, GridValue* RESTRICT grid) {
    if (active && thread < RADIX1_Z) {
        float2 v[RADIX2_Z];
#pragma unroll
        for (int j = 0; j < RADIX2_Z; j++) {
            const int k = thread+RADIX1_Z*j;
#ifdef REAL_GRID
            // The transform of a real line for -k is the complex conjugate of the one for k.

            const int stored = (k <= MAX_K_Z ? k : GRID_SIZE_Z-k);
            v[j] = make_float2(0);
            if (stored <= MAX_K_Z) {
                // If there is an odd number of lines, the last one is not combined with another one.

                const float2 a = load(stored, y), b = (y+1 < GRID_SIZE_Y ? load(stored, y+1) : make_float2(0));
                if (stored == 0 || 2*stored == GRID_SIZE_Z)
                    v[j] = make_float2(a.x, b.x);
                else if (k <= MAX_K_Z)
                    v[j] = make_float2(a.x-b.y, a.y+b.x);
                else
                    v[j] = make_float2(a.x+b.y, b.x-a.y);
            }
#else
            const int stored = getStoredIndex(k, GRID_SIZE_Z, MAX_K_Z, NUM_K_Z);
            v[j] = (stored == -1 ? make_float2(0) : load(stored, y));
#endif
        }
        line.inverse.firstStage<1>(thread, v, twiddleZ);
    }
    SYNC_THREADS;
    if (active && thread < RADIX2_Z) {
        GridValue* dest = &grid[(x*GRID_SIZE_Y+y)*GRID_SIZE_Z];
        float2 v[RADIX1_Z];
        line.inverse.secondStage<1>(thread, v);
#pragma unroll
        for (int j = 0; j < RADIX1_Z; j++) {
            const int z = thread+RADIX2_Z*j;
#ifdef REAL_GRID
            dest[z] = v[j].x;
            if (y+1 < GRID_SIZE_Y)
                dest[z+GRID_SIZE_Z] = v[j].y;
#else
            dest[z] = v[j];
#endif
        }
    }
    SYNC_THREADS;
}

/**
 * Transform along x, multiply, and transform back.  If COMPUTE_ENERGY is defined, this can also compute the sum of
 * 0.5*multiplier*|density|^2 over all wave vectors.  columnWeight is 0.5 for the columns that contain both k and -k, and 1 for
 * the ones that represent two wave vectors because -k is not stored.
 */
KERNEL void convolveX(GLOBAL float2* RESTRICT work2, GLOBAL const float* RESTRICT multiplier, int numColumns
#ifdef COMPUTE_ENERGY
        , GLOBAL const float* RESTRICT columnWeight, GLOBAL mixed* RESTRICT energyBuffer, int includeEnergy
#endif
        ) {
#ifdef COMPUTE_ENERGY
    mixed energy = 0;
#endif
    LOCAL LineX lines[BATCH_X];
    const int indexInBatch = LOCAL_ID/THREADS_X;
    const int thread = LOCAL_ID-indexInBatch*THREADS_X;
    LineX& line = lines[indexInBatch];
    for (int first = GROUP_ID*BATCH_X; first < numColumns; first += NUM_GROUPS*BATCH_X) {
        const int column = first+indexInBatch;
        const bool active = (column < numColumns);
        float2* data = &work2[column*GRID_SIZE_X];
        if (active && thread < RADIX2_X) {
            float2 v[RADIX1_X];
#pragma unroll
            for (int j = 0; j < RADIX1_X; j++)
                v[j] = data[thread+RADIX2_X*j];
            line.forward.firstStage<-1>(thread, v, twiddleX);
        }
        SYNC_THREADS;
        float2 v[RADIX2_X];
        if (active && thread < RADIX1_X) {
            line.forward.secondStage<-1>(thread, v);
#pragma unroll
            for (int j = 0; j < RADIX2_X; j++) {
                const int kx = getStoredIndex(thread+RADIX1_X*j, GRID_SIZE_X, MAX_K_X, NUM_K_X);
                const float scale = (kx == -1 ? 0.0f : multiplier[column*NUM_K_X+kx]);
#ifdef COMPUTE_ENERGY
                if (includeEnergy)
                    energy += columnWeight[column]*scale*((mixed) v[j].x*v[j].x+(mixed) v[j].y*v[j].y);
#endif
                v[j] *= scale;
            }
        }
        SYNC_THREADS;
        if (active && thread < RADIX1_X)
            line.inverse.firstStage<1>(thread, v, twiddleX);
        SYNC_THREADS;
        if (active && thread < RADIX2_X) {
            float2 v[RADIX1_X];
            line.inverse.secondStage<1>(thread, v);
#pragma unroll
            for (int j = 0; j < RADIX1_X; j++)
                data[thread+RADIX2_X*j] = v[j];
        }
        SYNC_THREADS;
    }
#ifdef COMPUTE_ENERGY
    if (includeEnergy) {
        // There may be more threads than elements in the energy buffer, so add up the energy of each warp.  The last warp of
        // a block can be incomplete.

        const int numLanes = min(32, (int) LOCAL_SIZE-(int) LOCAL_ID/32*32);
        for (int distance = 16; distance > 0; distance /= 2) {
            const mixed other = __shfl_xor_sync(0xffffffffu>>(32-numLanes), energy, distance);
            if ((LOCAL_ID%32^distance) < numLanes)
                energy += other;
        }
        if (LOCAL_ID%32 == 0)
            energyBuffer[GROUP_ID*ENERGY_ELEMENTS_PER_GROUP+LOCAL_ID/32] += energy;
    }
#endif
}

/**
 * Add up the bricks, and do the forward transform along z.  This is done for numPlanes consecutive values of x.  If they go past
 * the end of the grid, they continue with the first ones.
 */
template <class T>
__device__ __forceinline__ void forwardTransformLinesZ(const T* RESTRICT brickGrid, float2* RESTRICT work1, int firstPlane, int numPlanes) {
    LOCAL LineZ lines[BATCH_Z];
    const int indexInBatch = LOCAL_ID/THREADS_Z;
#ifdef RING_LAYERS
    auto getX = [&](int plane) { return firstPlane+plane-(firstPlane+plane < GRID_SIZE_X ? 0 : GRID_SIZE_X); };
#else
    // All planes are processed at once.  The compiler generates faster code if it knows this.

    numPlanes = GRID_SIZE_X;
    auto getX = [&](int plane) { return plane; };
#endif
    for (int first = GROUP_ID*BATCH_Z; first < numPlanes*LINES_PER_PLANE; first += NUM_GROUPS*BATCH_Z) {
        loadDensity(BATCH_Z*Y_PER_LINE, brickGrid, [&](int line) {
                    const int index = first+line/Y_PER_LINE;
                    const int plane = index/LINES_PER_PLANE;
                    const int y = (index-plane*LINES_PER_PLANE)*Y_PER_LINE+line%Y_PER_LINE;
                    return make_int2(plane < numPlanes ? getX(plane) : -1, y);
                }, [&](int line, int z, T value) { storeDensity(lines[line/Y_PER_LINE].forward.data[z], line, value); });
        const int index = first+indexInBatch;
        const int plane = index/LINES_PER_PLANE;
        const int x = getX(plane);
        forwardTransformLineZ(lines[min(indexInBatch, BATCH_Z-1)], LOCAL_ID-indexInBatch*THREADS_Z, indexInBatch < BATCH_Z && index < numPlanes*LINES_PER_PLANE,
                (index-plane*LINES_PER_PLANE)*Y_PER_LINE, [&](int kz, int y, float2 value) { work1[(x*NUM_K_Z+kz)*PADDED_SIZE_Y+y] = value; });
    }
}

KERNEL void forwardTransformZ(GLOBAL const GridValue* RESTRICT brickGrid, GLOBAL float2* RESTRICT work1, int firstPlane, int numPlanes) {
    forwardTransformLinesZ(brickGrid, work1, firstPlane, numPlanes);
}

/**
 * The same, but the density is the real part of a complex grid.
 */
KERNEL void forwardTransformRealPartZ(GLOBAL const float* RESTRICT brickGrid, GLOBAL float2* RESTRICT work1, int firstPlane, int numPlanes) {
    forwardTransformLinesZ(brickGrid, work1, firstPlane, numPlanes);
}

/**
 * Forward transform along y.
 */
KERNEL void forwardTransformY(GLOBAL const float2* RESTRICT work1, GLOBAL float2* RESTRICT work2, GLOBAL const int* RESTRICT columnIndex) {
    LOCAL LineY lines[BATCH_Y];
    const int indexInBatch = LOCAL_ID/THREADS_Y;
    for (int first = GROUP_ID*BATCH_Y; first < NUM_K_Z*GRID_SIZE_X; first += NUM_GROUPS*BATCH_Y) {
        const int index = first+indexInBatch;
        const int kz = index/GRID_SIZE_X;
        const int x = index-kz*GRID_SIZE_X;
        forwardTransformLineY(lines[indexInBatch], LOCAL_ID-indexInBatch*THREADS_Y, index < NUM_K_Z*GRID_SIZE_X, x, kz,
                [&](int y) { return work1[(x*NUM_K_Z+kz)*PADDED_SIZE_Y+y]; }, work2, columnIndex);
    }
}

/**
 * Inverse transform along y and z.
 */
#ifdef INVERSE_PLANES
#define LINES_PER_BLOCK (PLANE_BATCH_Y > PLANE_BATCH_Z ? PLANE_BATCH_Y : PLANE_BATCH_Z)

union LineYZ {
    LineY y;
    LineZ z;
};

KERNEL void inverseTransform(GLOBAL const float2* RESTRICT work2, GLOBAL const int* RESTRICT columnIndex, GLOBAL GridValue* RESTRICT grid) {
    LOCAL float2 plane[NUM_K_Z][PADDED_SIZE_Y+(PADDED_SIZE_Y+1)%2];
    LOCAL LineYZ lines[LINES_PER_BLOCK];
    for (int x = GROUP_ID; x < GRID_SIZE_X; x += NUM_GROUPS) {
        for (int first = 0; first < NUM_K_Z; first += PLANE_BATCH_Y) {
            const int indexInBatch = LOCAL_ID/THREADS_Y;
            const int kz = first+indexInBatch;
            inverseTransformLineY(lines[min(indexInBatch, PLANE_BATCH_Y-1)].y, LOCAL_ID-indexInBatch*THREADS_Y, indexInBatch < PLANE_BATCH_Y && kz < NUM_K_Z,
                    x, kz, work2, columnIndex, [&](int y, float2 value) { plane[kz][y] = value; });
        }
        for (int first = 0; first < LINES_PER_PLANE; first += PLANE_BATCH_Z) {
            const int indexInBatch = LOCAL_ID/THREADS_Z;
            const int index = first+indexInBatch;
            inverseTransformLineZ(lines[min(indexInBatch, PLANE_BATCH_Z-1)].z, LOCAL_ID-indexInBatch*THREADS_Z, indexInBatch < PLANE_BATCH_Z && index < LINES_PER_PLANE,
                    x, index*Y_PER_LINE, [&](int kz, int y) { return plane[kz][y]; }, grid);
        }
    }
}
#else
KERNEL void inverseTransformY(GLOBAL const float2* RESTRICT work2, GLOBAL const int* RESTRICT columnIndex, GLOBAL float2* RESTRICT work1) {
    LOCAL LineY lines[BATCH_Y];
    const int indexInBatch = LOCAL_ID/THREADS_Y;
    for (int first = GROUP_ID*BATCH_Y; first < NUM_K_Z*GRID_SIZE_X; first += NUM_GROUPS*BATCH_Y) {
        const int index = first+indexInBatch;
        const int kz = index/GRID_SIZE_X;
        const int x = index-kz*GRID_SIZE_X;
        inverseTransformLineY(lines[indexInBatch], LOCAL_ID-indexInBatch*THREADS_Y, index < NUM_K_Z*GRID_SIZE_X, x, kz, work2, columnIndex,
                [&](int y, float2 value) { work1[(x*NUM_K_Z+kz)*PADDED_SIZE_Y+y] = value; });
    }
}

KERNEL void inverseTransformZ(GLOBAL const float2* RESTRICT work1, GLOBAL GridValue* RESTRICT grid) {
    LOCAL LineZ lines[BATCH_Z];
    const int indexInBatch = LOCAL_ID/THREADS_Z;
    for (int first = GROUP_ID*BATCH_Z; first < GRID_SIZE_X*LINES_PER_PLANE; first += NUM_GROUPS*BATCH_Z) {
        const int index = first+indexInBatch;
        const int x = index/LINES_PER_PLANE;
        inverseTransformLineZ(lines[indexInBatch], LOCAL_ID-indexInBatch*THREADS_Z, index < GRID_SIZE_X*LINES_PER_PLANE, x, (index-x*LINES_PER_PLANE)*Y_PER_LINE,
                [&](int kz, int y) { return work1[(x*NUM_K_Z+kz)*PADDED_SIZE_Y+y]; }, grid);
    }
}
#endif

/**
 * Set all elements of a grid in reciprocal space to 1.  The force then applies its own convolution kernel to this grid,
 * which turns the elements into the values of the multiplier.
 */
KERNEL void initMultiplierGrid(GLOBAL float2* RESTRICT grid, int size) {
    for (int i = GLOBAL_ID; i < size; i += GLOBAL_SIZE)
        grid[i] = make_float2(1, 0);
}

/**
 * Extract the multiplier for the wave vectors that are needed.
 */
KERNEL void storeMultiplier(GLOBAL const float2* RESTRICT grid, GLOBAL float* RESTRICT multiplier, GLOBAL const int* RESTRICT columnIndex) {
#ifdef REAL_GRID
    const int sizeZ = GRID_SIZE_Z/2+1;
#else
    const int sizeZ = GRID_SIZE_Z;
#endif
    for (int i = GLOBAL_ID; i < GRID_SIZE_X*GRID_SIZE_Y*sizeZ; i += GLOBAL_SIZE) {
        const int x = i/(GRID_SIZE_Y*sizeZ);
        const int y = i/sizeZ-x*GRID_SIZE_Y;
        const int z = i-(x*GRID_SIZE_Y+y)*sizeZ;
        const int kx = getStoredIndex(x, GRID_SIZE_X, MAX_K_X, NUM_K_X);
        const int ky = getStoredIndex(y, GRID_SIZE_Y, MAX_K_Y, NUM_K_Y);
#ifdef REAL_GRID
        const int kz = (z <= MAX_K_Z ? z : -1);
#else
        const int kz = getStoredIndex(z, GRID_SIZE_Z, MAX_K_Z, NUM_K_Z);
#endif
        if (kx != -1 && ky != -1 && kz != -1) {
            const int column = columnIndex[kz*NUM_K_Y+ky];
            if (column != -1)
                multiplier[column*NUM_K_X+kx] = grid[i].x;
        }
    }
}

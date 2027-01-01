// prototype: float32 products in MKL's exact order (K cut into blocks of 192, FMA chain per block from 0, blocks added left to right)
#include <immintrin.h>
#include <omp.h>
#include <cstddef>
#include <cstring>
constexpr int KC = 192;
constexpr int NR = 32;

template <int MR>
static inline __attribute__((always_inline)) void micro(const float *__restrict A, long lda, const float *__restrict Bp, int kb,
                                                        float *__restrict C, long ldc, bool first) {
    __m512 c0[MR], c1[MR];
#pragma GCC unroll 16
    for (int i = 0; i < MR; i++) { c0[i] = _mm512_setzero_ps(); c1[i] = _mm512_setzero_ps(); }
#pragma GCC unroll 4
    for (int k = 0; k < kb; k++) {
        __m512 b0 = _mm512_loadu_ps(Bp + (long)k * NR);
        __m512 b1 = _mm512_loadu_ps(Bp + (long)k * NR + 16);
#pragma GCC unroll 16
        for (int i = 0; i < MR; i++) {
            __m512 a = _mm512_set1_ps(A[(long)i * lda + k]);
            c0[i] = _mm512_fmadd_ps(a, b0, c0[i]);
            c1[i] = _mm512_fmadd_ps(a, b1, c1[i]);
        }
    }
#pragma GCC unroll 16
    for (int i = 0; i < MR; i++) {
        float *cp = C + (long)i * ldc;
        if (first) { _mm512_storeu_ps(cp, c0[i]); _mm512_storeu_ps(cp + 16, c1[i]); }
        else {
            _mm512_storeu_ps(cp, _mm512_add_ps(_mm512_loadu_ps(cp), c0[i]));
            _mm512_storeu_ps(cp + 16, _mm512_add_ps(_mm512_loadu_ps(cp + 16), c1[i]));
        }
    }
}

static inline void tile_rows(const float *A, long lda, const float *Bp, int kb, float *C, long ldc, bool first, int M) {
    int m = 0;
    for (; m + 12 <= M; m += 12) micro<12>(A + (long)m * lda, lda, Bp, kb, C + (long)m * ldc, ldc, first);
    const float *a = A + (long)m * lda; float *c = C + (long)m * ldc;
    switch (M - m) {
        case 1: micro<1>(a, lda, Bp, kb, c, ldc, first); break;
        case 2: micro<2>(a, lda, Bp, kb, c, ldc, first); break;
        case 3: micro<3>(a, lda, Bp, kb, c, ldc, first); break;
        case 4: micro<4>(a, lda, Bp, kb, c, ldc, first); break;
        case 5: micro<5>(a, lda, Bp, kb, c, ldc, first); break;
        case 6: micro<6>(a, lda, Bp, kb, c, ldc, first); break;
        case 7: micro<7>(a, lda, Bp, kb, c, ldc, first); break;
        case 8: micro<8>(a, lda, Bp, kb, c, ldc, first); break;
        case 9: micro<9>(a, lda, Bp, kb, c, ldc, first); break;
        case 10: micro<10>(a, lda, Bp, kb, c, ldc, first); break;
        case 11: micro<11>(a, lda, Bp, kb, c, ldc, first); break;
        default: break;
    }
}

extern "C" void pack_w(const float *W, float *Wp, int N, int K) {  // W [N,K] -> Wp [N/32][K][32]
    for (int p = 0; p < N / NR; p++)
        for (int k = 0; k < K; k++)
            for (int j = 0; j < NR; j++) Wp[((long)p * K + k) * NR + j] = W[(long)(p * NR + j) * K + k];
}

extern "C" void gemm(const float *A, long lda, const float *Wp, float *C, long ldc, int M, int N, int K, int nthreads) {
    int panels = N / NR;
#pragma omp parallel num_threads(nthreads)
    {
        int t = omp_get_thread_num(), nt = omp_get_num_threads();
        int p0 = (int)((long)panels * t / nt), p1 = (int)((long)panels * (t + 1) / nt);
        for (int k0 = 0; k0 < K; k0 += KC) {
            int kb = K - k0 < KC ? K - k0 : KC;
            for (int p = p0; p < p1; p++)
                tile_rows(A + k0, lda, Wp + ((long)p * K + k0) * NR, kb, C + (long)p * NR, ldc, k0 == 0, M);
        }
    }
}

#include <math.h>
#include <stddef.h>
/* reference model of MKL's float32 sgemm order: K cut into blocks of KC, each block a sequential chain from 0,
   block results added left to right.  x[M,K] row-major, w[N,K] row-major (F.linear), y[M,N]. mode 0: fmaf, 1: mul+add */
void emu(const float *x, const float *w, float *y, int M, int N, int K, int KC, int mode) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float total = 0.f;
            for (int k0 = 0; k0 < K; k0 += KC) {
                int k1 = k0 + KC < K ? k0 + KC : K;
                float acc = 0.f;
                if (mode == 0) { for (int k = k0; k < k1; k++) acc = fmaf(x[(size_t)m*K+k], w[(size_t)n*K+k], acc); }
                else { for (int k = k0; k < k1; k++) acc = acc + x[(size_t)m*K+k] * w[(size_t)n*K+k]; }
                total = (k0 == 0) ? acc : total + acc;
            }
            y[(size_t)m*N+n] = total;
        }
}

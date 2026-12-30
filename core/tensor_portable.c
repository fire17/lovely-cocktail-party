// Portable single-threaded FP32 tensor primitives for the Love Conv-TasNet separator.
// Used on Linux and Windows targets; macOS keeps core/accelerate.c with Apple Accelerate.
// Exact FP32 weights, activations, and caller-owned slab layout as accelerate.c.
// Uses a single-pass 3x4 AVX2+FMA micro-kernel when compiled with -mavx2 -mfma
// (host-only default: VOICE_PORTABLE_ARCH=native), with a clean ISO C11 scalar
// fallback on other architectures or when compiled with -DVL_PORTABLE_SCALAR=1
// (portable build: VOICE_PORTABLE_ARCH=generic).
// Strictly single-threaded (respects AGENTS.md shared-laptop CPU bounds).
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__) && !defined(VL_PORTABLE_SCALAR)
#include <immintrin.h>
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

typedef size_t N;

// Cache- and register-blocked row-major GEMM: C[t, out] = keep*C + A[t, in] * B[out, in]^T
// Note: in is always a multiple of 32 (32, 128, or 512) and out is a multiple of 128 (128, 512, 1024).
static void product_nt(N t, N in, N out, const float *restrict a,
                       const float *restrict b, float *restrict c, float keep) {
#if defined(__AVX2__) && defined(__FMA__) && !defined(VL_PORTABLE_SCALAR)
    if ((in & 7) == 0 && (out & 3) == 0) {
        // Single-pass 3x4 AVX2+FMA micro-kernel: 12 YMM accumulators + 4 scratch YMMs = 16 YMMs.
        // Reads each A row once per 4 B columns and each B column once per 3 A rows (3x less bandwidth).
        N j = 0;
        for (; j + 2 < t; j += 3) {
            const float *a0 = a + (j + 0) * in;
            const float *a1 = a + (j + 1) * in;
            const float *a2 = a + (j + 2) * in;
            float *c0 = c + (j + 0) * out;
            float *c1 = c + (j + 1) * out;
            float *c2 = c + (j + 2) * out;
            for (N o = 0; o < out; o += 4) {
                const float *b0 = b + (o + 0) * in;
                const float *b1 = b + (o + 1) * in;
                const float *b2 = b + (o + 2) * in;
                const float *b3 = b + (o + 3) * in;
                __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps(), r02 = _mm256_setzero_ps(), r03 = _mm256_setzero_ps();
                __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps(), r12 = _mm256_setzero_ps(), r13 = _mm256_setzero_ps();
                __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps(), r22 = _mm256_setzero_ps(), r23 = _mm256_setzero_ps();
                for (N k = 0; k < in; k += 8) {
                    __m256 va0 = _mm256_loadu_ps(a0 + k);
                    __m256 va1 = _mm256_loadu_ps(a1 + k);
                    __m256 va2 = _mm256_loadu_ps(a2 + k);
                    __m256 vb = _mm256_loadu_ps(b0 + k);
                    r00 = _mm256_fmadd_ps(va0, vb, r00);
                    r10 = _mm256_fmadd_ps(va1, vb, r10);
                    r20 = _mm256_fmadd_ps(va2, vb, r20);
                    vb = _mm256_loadu_ps(b1 + k);
                    r01 = _mm256_fmadd_ps(va0, vb, r01);
                    r11 = _mm256_fmadd_ps(va1, vb, r11);
                    r21 = _mm256_fmadd_ps(va2, vb, r21);
                    vb = _mm256_loadu_ps(b2 + k);
                    r02 = _mm256_fmadd_ps(va0, vb, r02);
                    r12 = _mm256_fmadd_ps(va1, vb, r12);
                    r22 = _mm256_fmadd_ps(va2, vb, r22);
                    vb = _mm256_loadu_ps(b3 + k);
                    r03 = _mm256_fmadd_ps(va0, vb, r03);
                    r13 = _mm256_fmadd_ps(va1, vb, r13);
                    r23 = _mm256_fmadd_ps(va2, vb, r23);
                }
                if (keep == 0.0f) {
                    c0[o + 0] = hsum256_ps(r00); c0[o + 1] = hsum256_ps(r01); c0[o + 2] = hsum256_ps(r02); c0[o + 3] = hsum256_ps(r03);
                    c1[o + 0] = hsum256_ps(r10); c1[o + 1] = hsum256_ps(r11); c1[o + 2] = hsum256_ps(r12); c1[o + 3] = hsum256_ps(r13);
                    c2[o + 0] = hsum256_ps(r20); c2[o + 1] = hsum256_ps(r21); c2[o + 2] = hsum256_ps(r22); c2[o + 3] = hsum256_ps(r23);
                } else {
                    c0[o + 0] = keep * c0[o + 0] + hsum256_ps(r00);
                    c0[o + 1] = keep * c0[o + 1] + hsum256_ps(r01);
                    c0[o + 2] = keep * c0[o + 2] + hsum256_ps(r02);
                    c0[o + 3] = keep * c0[o + 3] + hsum256_ps(r03);
                    c1[o + 0] = keep * c1[o + 0] + hsum256_ps(r10);
                    c1[o + 1] = keep * c1[o + 1] + hsum256_ps(r11);
                    c1[o + 2] = keep * c1[o + 2] + hsum256_ps(r12);
                    c1[o + 3] = keep * c1[o + 3] + hsum256_ps(r13);
                    c2[o + 0] = keep * c2[o + 0] + hsum256_ps(r20);
                    c2[o + 1] = keep * c2[o + 1] + hsum256_ps(r21);
                    c2[o + 2] = keep * c2[o + 2] + hsum256_ps(r22);
                    c2[o + 3] = keep * c2[o + 3] + hsum256_ps(r23);
                }
            }
        }
        for (; j < t; j++) {
            const float *aj = a + j * in;
            float *cj = c + j * out;
            for (N o = 0; o < out; o++) {
                const float *bo = b + o * in;
                __m256 acc = _mm256_setzero_ps();
                for (N k = 0; k < in; k += 8) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(aj + k), _mm256_loadu_ps(bo + k), acc);
                }
                float sum = hsum256_ps(acc);
                cj[o] = (keep == 0.0f) ? sum : (keep * cj[o] + sum);
            }
        }
        return;
    }
#endif
    for (N j = 0; j < t; j++) {
        const float *aj = a + j * in;
        float *cj = c + j * out;
        for (N o = 0; o < out; o++) {
            const float *bo = b + o * in;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            N k = 0;
            for (; k + 3 < in; k += 4) {
                s0 += aj[k] * bo[k];
                s1 += aj[k + 1] * bo[k + 1];
                s2 += aj[k + 2] * bo[k + 2];
                s3 += aj[k + 3] * bo[k + 3];
            }
            float sum = (s0 + s1) + (s2 + s3);
            for (; k < in; k++) sum += aj[k] * bo[k];
            cj[o] = (keep == 0.0f) ? sum : (keep * cj[o] + sum);
        }
    }
}

// Row-major GEMM with strided A: C[t, 32] = A[t, 512 (stride lda)] * B[512, 32]
static void product_nn_strided(N t, const float *restrict a, N lda,
                               const float *restrict b, float *restrict c) {
    for (N j = 0; j < t; j++) {
        const float *aj = a + j * lda;
        float *cj = c + j * 32;
#if defined(__AVX2__) && defined(__FMA__) && !defined(VL_PORTABLE_SCALAR)
        __m256 v0 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps();
        __m256 v3 = _mm256_setzero_ps();
        for (N k = 0; k < 512; k++) {
            __m256 av = _mm256_set1_ps(aj[k]);
            const float *bk = b + k * 32;
            v0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 0), v0);
            v1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 8), v1);
            v2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 16), v2);
            v3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 24), v3);
        }
        _mm256_storeu_ps(cj + 0, v0);
        _mm256_storeu_ps(cj + 8, v1);
        _mm256_storeu_ps(cj + 16, v2);
        _mm256_storeu_ps(cj + 24, v3);
#else
        memset(cj, 0, 32 * sizeof(float));
        for (N k = 0; k < 512; k++) {
            float av = aj[k];
            const float *bk = b + k * 32;
            for (N o = 0; o < 32; o++) cj[o] += av * bk[o];
        }
#endif
    }
}

static inline void bias(N t, N width, float *restrict x, const float *restrict b) {
    for (N j = 0; j < t; j++) {
        float *xj = x + j * width;
        for (N k = 0; k < width; k++) xj[k] += b[k];
    }
}

// Fold global scalar normalization into channel-wise gain and shift (512 channels).
static void norm(N t, float *restrict x, const float *restrict g, const float *restrict b) {
    double sum = 0.0;
    double sq_sum = 0.0;
    N total = t * 512;
    for (N i = 0; i < total; i++) {
        double v = (double)x[i];
        sum += v;
        sq_sum += v * v;
    }
    double mean_d = sum / (double)total;
    double var_d = sq_sum / (double)total - mean_d * mean_d;
    float mean = (float)mean_d;
    float inv = 1.0f / sqrtf(fmaxf((float)var_d, 0.0f) + 1e-8f);
    float gain[512], shift[512];
    for (int i = 0; i < 512; i++) {
        gain[i] = g[i] * inv;
        shift[i] = b[i] - mean * gain[i];
    }
#if defined(__AVX2__) && defined(__FMA__) && !defined(VL_PORTABLE_SCALAR)
    for (N j = 0; j < t; j++) {
        float *p = x + 512 * j;
        for (int i = 0; i < 512; i += 8) {
            __m256 vx = _mm256_loadu_ps(p + i);
            __m256 vg = _mm256_loadu_ps(gain + i);
            __m256 vs = _mm256_loadu_ps(shift + i);
            _mm256_storeu_ps(p + i, _mm256_fmadd_ps(vx, vg, vs));
        }
    }
#else
    for (N j = 0; j < t; j++) {
        float *p = x + 512 * j;
        for (int i = 0; i < 512; i++) p[i] = p[i] * gain[i] + shift[i];
    }
#endif
}

static inline float activate_f32(float v, float alpha) {
    return v < 0.0f ? v * alpha : v;
}

static void prelu(N t, float *restrict x, const float *restrict b, float alpha) {
#if defined(__AVX2__) && defined(__FMA__) && !defined(VL_PORTABLE_SCALAR)
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vz = _mm256_setzero_ps();
    for (N j = 0; j < t; j++) {
        float *p = x + 512 * j;
        for (int i = 0; i < 512; i += 8) {
            __m256 v = _mm256_add_ps(_mm256_loadu_ps(p + i), _mm256_loadu_ps(b + i));
            __m256 neg = _mm256_mul_ps(v, va);
            __m256 mask = _mm256_cmp_ps(v, vz, _CMP_LT_OQ);
            _mm256_storeu_ps(p + i, _mm256_blendv_ps(v, neg, mask));
        }
    }
#else
    for (N j = 0; j < t; j++) {
        float *p = x + 512 * j;
        for (int i = 0; i < 512; i++) p[i] = activate_f32(p[i] + b[i], alpha);
    }
#endif
}

void vl_analysis(const float *x, N n, const float *w, N wn, float *z, N zn) {
    (void)wn; (void)zn;
    N t = n / 16 - 1;
    float *r = z + 512 * t;
    float *skip = r + 128 * t;
    float *a = skip + 128 * t;
    float *frames = a + 512 * t;
    for (N j = 0; j < t; j++) memcpy(frames + j * 32, x + j * 16, 32 * sizeof(float));
    product_nt(t, 32, 512, frames, w, z, 0.0f);
    w += 16384;
    memcpy(a, z, t * 512 * sizeof(float));
    norm(t, a, w, w + 512);
    w += 1024;
    product_nt(t, 512, 128, a, w, r, 0.0f);
    bias(t, 128, r, w + 65536);
    memset(skip, 0, t * 128 * sizeof(float));
}

void vl_project(N t, const float *w, N wn, float *z, N zn) {
    (void)wn; (void)zn;
    float *a = z + 768 * t;
    product_nt(t, 128, 512, z + 512 * t, w, a, 0.0f);
    w += 65536;
    prelu(t, a, w, w[512]);
    w += 513;
    norm(t, a, w, w + 512);
}

void vl_temporal(N t, N d, const float *restrict w, N wn, float *restrict z, N zn) {
    (void)wn; (void)zn;
    const float *a = z + 768 * t;
    float *b = z + 1280 * t;
    static const float zeros[512] = {0};
    const float *w0 = w;
    const float *w1 = w + 512;
    const float *w2 = w + 1024;
    const float *wb = w + 1536;
    float alpha = w[2048];
#if defined(__AVX2__) && defined(__FMA__) && !defined(VL_PORTABLE_SCALAR)
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vz = _mm256_setzero_ps();
    for (N j = 0; j < t; j++) {
        const float *l = j >= d ? a + (j - d) * 512 : zeros;
        const float *p = a + j * 512;
        const float *r = j + d < t ? a + (j + d) * 512 : zeros;
        float *q = b + 512 * j;
        for (N k = 0; k < 512; k += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(l + k), _mm256_loadu_ps(w0 + k));
            v = _mm256_fmadd_ps(_mm256_loadu_ps(p + k), _mm256_loadu_ps(w1 + k), v);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(r + k), _mm256_loadu_ps(w2 + k), v);
            v = _mm256_add_ps(v, _mm256_loadu_ps(wb + k));
            __m256 neg = _mm256_mul_ps(v, va);
            __m256 mask = _mm256_cmp_ps(v, vz, _CMP_LT_OQ);
            _mm256_storeu_ps(q + k, _mm256_blendv_ps(v, neg, mask));
        }
    }
#else
    for (N j = 0; j < t; j++) {
        const float *l = j >= d ? a + (j - d) * 512 : zeros;
        const float *p = a + j * 512;
        const float *r = j + d < t ? a + (j + d) * 512 : zeros;
        float *q = b + 512 * j;
        for (N k = 0; k < 512; k++) {
            float v = l[k] * w0[k] + p[k] * w1[k] + r[k] * w2[k] + wb[k];
            q[k] = activate_f32(v, alpha);
        }
    }
#endif
    norm(t, b, w + 2049, w + 2561);
}

void vl_accumulate(N t, int skip, const float *w, N wn, float *z, N zn) {
    (void)wn; (void)zn;
    float *c = z + (skip ? 640 : 512) * t;
    product_nt(t, 512, 128, z + 1280 * t, w, c, 1.0f);
    bias(t, 128, c, w + 65536);
}

void vl_synthesis(N t, const float *restrict w, N wn, float *restrict z, N zn,
                  float *restrict y, N yn) {
    (void)wn; (void)zn;
    float *skip = z + 640 * t;
    float *a = z + 768 * t;
    float *frames = z + 512 * t;
    float alpha = w[0];
    for (N j = 0; j < t * 128; j++) {
        if (skip[j] < 0.0f) skip[j] *= alpha;
    }
    product_nt(t, 128, 1024, skip, w + 1, a, 0.0f);
    w += 1 + 131072;
    for (N i = 0; i < 2; i++) {
        float *lane = y + i * (yn / 2);
        const float *wi = w + 512 * i;
        for (N j = 0; j < t; j++) {
            float *v = a + 1024 * j + i * 512;
            const float *zj = z + j * 512;
            for (N k = 0; k < 512; k++) {
                v[k] = fmaxf(0.0f, v[k] + wi[k]) * zj[k];
            }
        }
        product_nn_strided(t, a + 512 * i, 1024, w + 1024, frames);
        memset(lane, 0, (yn / 2) * sizeof(float));
        for (N j = 0; j < t; j++) {
            const float *fj = frames + j * 32;
            float *dst = lane + j * 16;
            for (int k = 0; k < 32; k++) dst[k] += fj[k];
        }
    }
}


/* trans: transparent vs opaque render order.
 * Scene: N transparent billboards in front of an opaque backdrop.
 *   fix A: draw opaque, sort transparents back-to-front, draw. Cheap, but
 *          interpenetrating objects have no valid total order.
 *   fix B: draw opaque, transparent depth prepass, draw transparents unsorted.
 *          Always correct, pays one extra depth-only pass.
 * Measures both, derives per-unit cost coefficients, finds the crossover N*,
 * and estimates the sort failure ratio vs overlap (Monte Carlo + theory). */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#define PX       4096.0f  /* screen pixels (64x64 tile) */
#define S0       0.05f    /* base screen radius of one billboard */
#define SMAX     0.30f    /* cap so scenes stay sane at high overlap */
#define R0       0.02f    /* base depth half-extent (fraction of view depth) */
#define REPS     11       /* first 2 are warmup, median of the rest */
#define WARMUP   2
#define NKEEP    (REPS - WARMUP)
#define MAXN     1024
#define CAL      2000000L

static uint64_t rs;
static uint64_t xr(void) { uint64_t x = rs; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rs = x; return x; }
static float frand(void) { return (float)((xr() >> 11) * (1.0 / 9007199254740992.0)); }

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static volatile float sink;

/* full shading fragment: fresnel + GGX-ish distribution */
static float full_frag(float x) {
    float c = 1.0f - x; if (c < 0.0f) c = 0.0f;
    float c2 = c * c, m5 = c2 * c2 * c;
    float f = 0.04f + 0.96f * m5;
    float a2 = 0.09f;
    float dn = x * x * (a2 - 1.0f) + 1.0f;
    float d = a2 / (3.14159265f * dn * dn);
    return f * d * sqrtf(x + 0.5f);
}

/* depth-only fragment: position math, no shading */
static float depth_frag(float x) { return x * 1.0001f + 0.5f; }

typedef struct { float z; int idx; } ZEnt;
static int zcmp(const void* a, const void* b) {
    float d = ((const ZEnt*)a)->z - ((const ZEnt*)b)->z;
    return (d > 0) - (d < 0);
}

static int dcmp(const void* a, const void* b) {
    double d = *(const double*)a - *(const double*)b;
    return (d > 0) - (d < 0);
}
static double median(double* v, int n) {
    qsort(v, n, sizeof(double), dcmp);
    return v[n / 2];
}

static float sx[MAXN], sy[MAXN], sz[MAXN];
static ZEnt zbuf[MAXN];

static void gen_scene(int n, float k, uint64_t seed, float* s_out, float* r_out) {
    rs = seed;
    float s = k * S0; if (s > SMAX) s = SMAX;
    for (int i = 0; i < n; i++) { sx[i] = frand(); sy[i] = frand(); sz[i] = frand(); }
    *s_out = s; *r_out = k * R0;
}

int main(void) {
    /* ---- unit calibration ---- */
    double t0, t1, acc;
    t0 = now_ns(); acc = 0.0f;
    for (long i = 0; i < CAL; i++) acc += full_frag((float)(i & 1023) / 1024.0f);
    t1 = now_ns(); sink = (float)acc;
    double c_full_cal = (t1 - t0) / CAL;

    t0 = now_ns(); acc = 0.0f;
    for (long i = 0; i < CAL; i++) acc += depth_frag((float)(i & 1023) / 1024.0f);
    t1 = now_ns(); sink = (float)acc;
    double c_depth_cal = (t1 - t0) / CAL;

    /* opaque backdrop: shade half the tile with full fragments */
    int op_px = (int)(PX * 0.5);
    t0 = now_ns(); acc = 0.0f;
    for (int i = 0; i < op_px; i++) acc += full_frag((float)(i & 1023) / 1024.0f);
    t1 = now_ns(); sink = (float)acc;
    double t_opaque = t1 - t0;

    printf("unit,full_frag_ns=%.4f,depth_frag_ns=%.4f,opaque_ns=%.1f\n",
           c_full_cal, c_depth_cal, t_opaque);

    /* ---- timing grid ---- */
    static const float ks[] = {0.5f, 1.0f, 2.0f, 4.0f, 8.0f};
    static const int ns[] = {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    int nk = 5, nn = 10;

    double a_sort_t = 0, a_sort_n = 0;   /* sort time vs n*log2(n) */
    double a_frag_t = 0, a_frag_n = 0;   /* full frags vs n*cov */
    double a_dep_t = 0, a_dep_n = 0;     /* depth frags vs n*cov */

    double m_n[64], m_fixA[64], m_fixB[64], m_cov[64];
    int ncfg = 0;

    for (int ki = 0; ki < nk; ki++) {
        for (int ni = 0; ni < nn; ni++) {
            float k = ks[ki]; int n = ns[ni];
            float s, r;
            gen_scene(n, k, 0x9e3779b97f4a7c15ULL ^ (uint64_t)(k * 64) ^ (uint64_t)n, &s, &r);
            float cov = 3.14159265f * s * s * PX;

            double r_fixA[REPS], r_fixB[REPS], r_sort[REPS], r_frag[REPS], r_dep[REPS];

            for (int rep = 0; rep < REPS; rep++) {
                /* fix A sort: back-to-front by view depth */
                t0 = now_ns();
                for (int i = 0; i < n; i++) { zbuf[i].z = sz[i]; zbuf[i].idx = i; }
                qsort(zbuf, n, sizeof(ZEnt), zcmp);
                t1 = now_ns();
                double t_sort = t1 - t0;

                /* transparent color pass: full frags over each billboard */
                t0 = now_ns(); acc = 0.0f;
                for (int i = 0; i < n; i++)
                    for (int px = 0; px < (int)cov; px++)
                        acc += full_frag((float)(px & 1023) / 1024.0f);
                t1 = now_ns(); sink = (float)acc;
                double t_frag = t1 - t0;

                /* fix B prepass: depth-only frags over each billboard */
                t0 = now_ns(); acc = 0.0f;
                for (int i = 0; i < n; i++)
                    for (int px = 0; px < (int)cov; px++)
                        acc += depth_frag((float)(px & 1023) / 1024.0f);
                t1 = now_ns(); sink = (float)acc;
                double t_dep = t1 - t0;

                r_fixA[rep] = t_opaque + t_sort + t_frag;
                r_fixB[rep] = t_opaque + t_dep + t_frag;
                r_sort[rep] = t_sort; r_frag[rep] = t_frag; r_dep[rep] = t_dep;
            }
            /* median over kept reps (drop warmup) */
            double m_sort = median(r_sort + WARMUP, NKEEP);
            double m_frag = median(r_frag + WARMUP, NKEEP);
            double m_dep  = median(r_dep + WARMUP, NKEEP);
            double meanA  = median(r_fixA + WARMUP, NKEEP);
            double meanB  = median(r_fixB + WARMUP, NKEEP);
            double vA = 0, vB = 0;
            for (int rep = WARMUP; rep < REPS; rep++) {
                vA += (r_fixA[rep] - meanA) * (r_fixA[rep] - meanA);
                vB += (r_fixB[rep] - meanB) * (r_fixB[rep] - meanB);
            }
            double rseA = sqrt(vA / (NKEEP - 1)) / sqrt(NKEEP) / meanA;
            double rseB = sqrt(vB / (NKEEP - 1)) / sqrt(NKEEP) / meanB;

            printf("timing,k=%.1f,n=%d,fixA_ns=%.0f,fixB_ns=%.0f,rseA=%.4f,rseB=%.4f,"
                   "sort_ns=%.0f,frag_ns=%.0f,depth_ns=%.0f,cov_px=%.0f\n",
                   k, n, meanA, meanB, rseA, rseB, m_sort, m_frag, m_dep, cov);

            double lg = log2((double)n);
            a_sort_t += m_sort; a_sort_n += n * lg;
            a_frag_t += m_frag; a_frag_n += n * cov;
            a_dep_t += m_dep; a_dep_n += n * cov;

            m_n[ncfg] = n; m_fixA[ncfg] = meanA; m_fixB[ncfg] = meanB;
            m_cov[ncfg] = cov; ncfg++;
        }
    }

    /* ---- coefficients ---- */
    double c_sort = a_sort_t / a_sort_n;   /* ns per n*log2(n) sort unit */
    double c_frag = a_frag_t / a_frag_n;   /* ns per full fragment */
    double c_dep = a_dep_t / a_dep_n;      /* ns per depth fragment */

    double worst = 0;
    for (int c = 0; c < ncfg; c++) {
        double n = m_n[c], lg = log2(n), cov = m_cov[c];
        double predA = t_opaque + c_sort * n * lg + c_frag * n * cov;
        double predB = t_opaque + (c_dep + c_frag) * n * cov;
        double eA = fabs(predA - m_fixA[c]) / m_fixA[c];
        double eB = fabs(predB - m_fixB[c]) / m_fixB[c];
        if (eA > worst) worst = eA;
        if (eB > worst) worst = eB;
    }
    printf("costcoef,c_sort_ns=%.4f,c_full_ns=%.4f,c_depth_ns=%.4f,worst_err=%.4f\n",
           c_sort, c_frag, c_dep, worst);

    /* ---- sort failure ratio (Monte Carlo) ----
     * an interacting pair = screen overlap; it fails when depth intervals
     * also overlap, so no per-object total order can shade it correctly. */
    for (int ki = 0; ki < nk; ki++) {
        float k = ks[ki], s, r;
        long inter = 0, fail = 0;
        int scenes = 4000, n = 64;
        for (int sc = 0; sc < scenes; sc++) {
            gen_scene(n, k, 0x1234567ULL + (uint64_t)sc * 7919 + ki, &s, &r);
            double d2max = 4.0f * s * s, dw = 2.0f * r;
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++) {
                    float dx = sx[i] - sx[j], dy = sy[i] - sy[j];
                    if (dx * dx + dy * dy < d2max) {
                        inter++;
                        float dz = sz[i] - sz[j]; if (dz < 0) dz = -dz;
                        if (dz < dw) fail++;
                    }
                }
        }
        double ratio = (double)fail / inter;
        double se = sqrt(ratio * (1 - ratio) / inter);
        double w = 2.0 * k * R0; if (w > 1.0) w = 1.0;
        double theory = 2 * w - w * w;   /* P(|z1-z2| < w), uniform z on [0,1] */
        printf("failratio,k=%.1f,ratio=%.4f,se=%.5f,theory=%.4f,rel_err=%.4f\n",
               k, ratio, se, theory, fabs(ratio - theory) / theory);
    }

    /* ---- crossover: N* where the two fixes cost the same ----
     * c_sort*N*log2(N) = c_dep*N*cov(k)  =>  log2(N*) = (c_dep/c_sort)*cov(k) */
    for (int ki = 0; ki < nk; ki++) {
        float k = ks[ki];
        float s = k * S0; if (s > SMAX) s = SMAX;
        double cov = 3.14159265f * s * s * PX;
        double lg = (c_dep / c_sort) * cov;
        double n_star = pow(2.0, lg);
        printf("crossover,k=%.1f,cov_px=%.0f,log2_n_star=%.2f,n_star=%.4g\n",
               k, cov, lg, n_star);
    }
    return 0;
}

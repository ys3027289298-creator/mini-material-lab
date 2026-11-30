/* thinfilm: procedural thin-film interference with thickness-adaptive
 * spectral sampling. Self-contained C11, `make test` runs the self-check.
 *
 * Physics (normal incidence):
 *   OPD Delta = 2*n*d ; phase phi(lam) = 2*pi*Delta/lam
 * Two-beam Airy reflectance with SIGNED Fresnel amplitudes (the sign of
 * r1*r2 carries the half-wave reversal at the first interface):
 *   R = (r1^2 + r2^2 + 2 r1 r2 cos phi) /
 *       (1 + (r1 r2)^2 + 2 r1 r2 cos phi)
 *
 * The spectral integral is sampled UNIFORM IN WAVENUMBER (1/lam), where the
 * phase is linear, with midpoint cells so nodes never touch the band edge.
 * Sample count scales with the fringe count M = Delta*(1/lam1-1/lam2);
 * below Nyquist (N < 2M) the cosine aliases and the color is wrong.
 */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

#define TF_LAM_MIN 360.0f      /* nm, band edges where sensors ~ 0 */
#define TF_LAM_MAX 830.0f

/* Gaussian RGB sensors: center (nm), 1-sigma width (nm). */
static const float SENSOR_C[3] = {610.0f, 550.0f, 450.0f};
static const float SENSOR_S[3] = {38.0f, 35.0f, 32.0f};

/* Fresnel amplitude at normal incidence, signed (n1 -> n2). */
static float fresnel_amp(float n1, float n2) {
    return (n1 - n2) / (n1 + n2);
}

/* Airy reflectance for one wavelength. r1, r2 are signed amplitudes. */
static float airy_reflectance(float lam, float opd, float r1, float r2) {
    float phi = 2.0f * M_PI * opd / lam;
    float c = cosf(phi);
    float p = r1 * r2;
    float num = r1 * r1 + r2 * r2 + 2.0f * p * c;
    float den = 1.0f + p * p + 2.0f * p * c;
    return num / den;
}

static float sensor_w(int ch, float lam) {
    float z = (lam - SENSOR_C[ch]) / SENSOR_S[ch];
    return expf(-0.5f * z * z);
}

/* Number of cosine fringes across the band for a given OPD. */
static float fringe_count(float opd) {
    return opd * (1.0f / TF_LAM_MIN - 1.0f / TF_LAM_MAX);
}

/* Round up to the next power of two (GPU-friendly loop trip counts). */
static int next_pow2(float x) {
    int n = 1;
    while (n < x) n <<= 1;
    return n;
}

/*
 * Thickness-adaptive sample count validated to keep the linear-RGB relative
 * error under `tol` across OPD in [0, 12000] nm. Returns one of 16/32/64 for
 * the render-grade tolerances; tighter offline work uses a larger base.
 *   tol 1e-2 -> (base 8,  slope 0.0026)
 *   tol 1e-3 -> (base 10, slope 0.0026)   [recommended default]
 *   tol 1e-4 -> (base 20, slope 0.0033)
 */
static int adaptive_samples(float opd, float tol) {
    float base, slope;
    if (tol <= 1.0e-4f)      { base = 20.0f; slope = 0.0033f; }
    else if (tol <= 1.0e-3f) { base = 10.0f; slope = 0.0026f; }
    else                     { base = 8.0f;  slope = 0.0026f; }
    if (opd <= 0.0f) return next_pow2(base);
    return next_pow2(base + slope * opd);
}

/*
 * Integrate R(lam)*sensor over the band in wavenumber space with midpoint
 * cells. rgb[3] is normalized against a white (R=1) reference -> linear RGB.
 * Returns 0 on success, -1 on invalid sample count.
 */
static int thinfilm_rgb(float opd, int n, float r1, float r2, float rgb[3]) {
    if (n < 2) return -1;
    float kmin = 1.0f / TF_LAM_MAX;
    float kmax = 1.0f / TF_LAM_MIN;
    float dk = (kmax - kmin) / n;                 /* midpoint cell width */
    float acc[3] = {0, 0, 0}, white[3] = {0, 0, 0};
    for (int i = 0; i < n; ++i) {
        float k = kmin + (i + 0.5f) * dk;
        float lam = 1.0f / k;
        float dlam = dk / (k * k);                /* |d lam/dk| = 1/k^2 */
        float R = airy_reflectance(lam, opd, r1, r2);
        for (int ch = 0; ch < 3; ++ch) {
            float w = sensor_w(ch, lam);
            acc[ch] += w * R * dlam;
            white[ch] += w * dlam;
        }
    }
    for (int ch = 0; ch < 3; ++ch) rgb[ch] = acc[ch] / white[ch];
    return 0;
}

/* ------------------------------ self test ------------------------------- */
static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static float rel_err(const float a[3], const float b[3]) {
    float num = 0, den = 0;
    for (int ch = 0; ch < 3; ++ch) {
        float d = a[ch] - b[ch];
        num += d * d;
        den += b[ch] * b[ch];
    }
    return sqrtf(num) / sqrtf(den > 1e-12f ? den : 1e-12f);
}

int main(void) {
    /* soap film: air -> n=1.333 -> air */
    float nfilm = 1.333f;
    float r1 = fresnel_amp(1.0f, nfilm);          /* negative: phase flip */
    float r2 = fresnel_amp(nfilm, 1.0f);          /* positive */
    check("signs_carry_half_wave_shift", r1 < 0.0f && r2 > 0.0f);

    /* zero thickness cancels the film: destructive interference -> dark */
    float rgb0[3];
    thinfilm_rgb(1.0e-6f, 64, r1, r2, rgb0);
    check("zero_thickness_is_dark",
          rgb0[0] < 0.02f && rgb0[1] < 0.02f && rgb0[2] < 0.02f);

    /* adaptive count never under-samples vs Nyquist over the practical range */
    int nyquist_ok = 1, pow2_ok = 1;
    for (int d = 0; d <= 12000; d += 100) {
        float opd = (float)d;
        int n = adaptive_samples(opd, 1.0e-3f);
        if (n < 2.0f * fringe_count(opd)) nyquist_ok = 0;
        if (n & (n - 1)) pow2_ok = 0;              /* must be power of two */
    }
    check("adaptive_meets_nyquist", nyquist_ok);
    check("adaptive_is_pow2", pow2_ok);

    /* accuracy vs a 1024-sample reference across the OPD range */
    const float tols[3] = {1.0e-2f, 1.0e-3f, 1.0e-4f};
    for (int t = 0; t < 3; ++t) {
        float worst = 0.0f;
        for (int d = 0; d <= 12000; d += 200) {
            float opd = (float)d;
            float ref[3], got[3];
            thinfilm_rgb(opd, 1024, r1, r2, ref);
            int n = adaptive_samples(opd, tols[t]);
            thinfilm_rgb(opd, n, r1, r2, got);
            float e = rel_err(got, ref);
            if (e > worst) worst = e;
        }
        char name[64];
        snprintf(name, sizeof name, "worst_error_tol_%g", tols[t]);
        check(name, worst <= tols[t]);
        printf("  (worst relative RGB error = %.3e)\n", worst);
    }

    /* adaptive uses far fewer samples on average than the fixed worst case */
    long sum_adapt = 0;
    int fixed = adaptive_samples(8000.0f, 1.0e-3f);
    int cnt = 0;
    for (int d = 0; d <= 8000; d += 50) {
        sum_adapt += adaptive_samples((float)d, 1.0e-3f);
        cnt++;
    }
    double mean_adapt = (double)sum_adapt / cnt;
    printf("fixed_worst=%d mean_adaptive=%.2f saving=%.1f%%\n",
           fixed, mean_adapt, 100.0 * (1.0 - mean_adapt / fixed));
    check("mean_saving_positive", mean_adapt < fixed);

    printf(failures ? "THINFILM: FAIL (%d)\n" : "THINFILM: PASS\n", failures);
    return failures ? 1 : 0;
}

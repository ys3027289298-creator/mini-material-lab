
/* sss: two-wavelength calibration of subsurface scattering radius.
 *
 * Model: the observable spot falloff at wavelength L is a single exponential
 *   I(r, L) = I0(L) * exp(-k(L) * r)
 * whose attenuation coefficient stacks two causes:
 *   k(L) = 1/r_s + sigma_a(L)
 *   - 1/r_s : diffusion from the (wavelength-independent) scattering radius
 *   - sigma_a(L) : absorption, known spectral ratio rho = sigma_a(L2)/sigma_a(L1)
 * One wavelength gives one equation for two unknowns (underdetermined).
 * Two wavelengths close the system:
 *   s   = (rho*k1 - k2) / (rho - 1),  r_s = 1/s,  sigma_a1 = k1 - s
 */
#include <stdio.h>
#include <math.h>

/* spot falloff curve: product of diffusion and absorption exponentials */
static float falloff(float r, float rs, float sigma_a, float i0) {
    if (r < 0.0f || rs <= 0.0f || sigma_a < 0.0f) return -1.0f;
    return i0 * expf(-(1.0f / rs + sigma_a) * r);
}

/* fit k and i0 of I = i0 * exp(-k r) by least squares on log intensity */
static int fit_attenuation(const float* r, const float* intensity, int n,
                           float* out_k, float* out_i0) {
    if (n < 2) return -1;
    float sr = 0.0f, sy = 0.0f, srr = 0.0f, sry = 0.0f;
    for (int i = 0; i < n; i++) {
        if (intensity[i] <= 0.0f) return -2;
        float y = logf(intensity[i]);
        sr += r[i];
        sy += y;
        srr += r[i] * r[i];
        sry += r[i] * y;
    }
    float det = n * srr - sr * sr;
    if (fabsf(det) < 1e-12f) return -3;
    *out_k = -(n * sry - sr * sy) / det;
    *out_i0 = expf((sy * srr - sr * sry) / det);
    return 0;
}

/* solve scattering radius and absorption from two wavelengths.
 * rho = sigma_a(L2)/sigma_a(L1) must be known from transmission spectroscopy. */
static int solve_radius(float k1, float k2, float rho,
                        float* out_rs, float* out_sa1) {
    if (k1 <= 0.0f || k2 <= 0.0f || rho <= 1.0f) return -1;
    float s = (rho * k1 - k2) / (rho - 1.0f);
    if (s <= 0.0f) return -2; /* absorption alone explains both curves */
    *out_rs = 1.0f / s;
    *out_sa1 = k1 - s;
    return 0;
}

/* single-wavelength estimate: attributes all attenuation to scattering */
static float naive_radius(float k1) {
    return 1.0f / k1;
}

/* deterministic tiny PRNG so the self-test is reproducible */
static unsigned rng_state = 12345u;
static float frand(void) { /* uniform in [-1, 1] */
    rng_state = rng_state * 1664525u + 1013904223u;
    return (float)(rng_state >> 8) / 8388608.0f - 1.0f;
}

/* synthesize a measured falloff curve with multiplicative noise */
static int measure(float rs, float sigma_a, float i0, float noise,
                   float r0, float r1, int n, float* out_r, float* out_i) {
    if (n < 2) return -1;
    for (int i = 0; i < n; i++) {
        float r = r0 + (r1 - r0) * (float)i / (float)(n - 1);
        float v = falloff(r, rs, sigma_a, i0);
        if (v < 0.0f) return -2;
        out_r[i] = r;
        out_i[i] = v * (1.0f + noise * frand());
    }
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    /* ground truth: skin-like material, radius in mm, coefficients in 1/mm */
    const float RS_TRUE = 2.0f;      /* scattering radius */
    const float SA1_TRUE = 0.10f;    /* absorption at L1 = 650nm */
    const float RHO = 2.5f;          /* sigma_a(450nm) / sigma_a(650nm) */
    const float SA2_TRUE = RHO * SA1_TRUE;
    const int N = 24;                /* radial samples per wavelength */
    const float R0 = 0.5f, R1 = 6.0f; /* sample span ~0.25..3 decay lengths */
    const float NOISE = 0.005f;

    float r[N], i1[N], i2[N];
    check("measure_ok",
          measure(RS_TRUE, SA1_TRUE, 1.0f, NOISE, R0, R1, N, r, i1) == 0 &&
          measure(RS_TRUE, SA2_TRUE, 1.0f, NOISE, R0, R1, N, r, i2) == 0);

    float k1 = 0.0f, k2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    check("fit_ok",
          fit_attenuation(r, i1, N, &k1, &a1) == 0 &&
          fit_attenuation(r, i2, N, &k2, &a2) == 0);
    printf("k1_650nm=%.4f k2_450nm=%.4f (true %.4f %.4f)\n",
           k1, k2, 1.0f / RS_TRUE + SA1_TRUE, 1.0f / RS_TRUE + SA2_TRUE);

    float rs = 0.0f, sa1 = 0.0f;
    check("solve_ok", solve_radius(k1, k2, RHO, &rs, &sa1) == 0);
    float rs_err = fabsf(rs - RS_TRUE) / RS_TRUE;
    printf("rs_solved=%.4fmm (true %.4f) err=%.2f%%\n", rs, RS_TRUE, rs_err * 100.0f);
    printf("sigma_a_650nm=%.4f sigma_a_450nm=%.4f (true %.4f %.4f)\n",
           sa1, RHO * sa1, SA1_TRUE, SA2_TRUE);
    check("radius_err_within_20pct", rs_err <= 0.20f);
    check("radius_err_within_5pct", rs_err <= 0.05f);

    /* single wavelength: error equals absorption share of total attenuation */
    float rs_naive = naive_radius(k1);
    float naive_err = fabsf(rs_naive - RS_TRUE) / RS_TRUE;
    printf("rs_single_wavelength=%.4fmm err=%.2f%%\n", rs_naive, naive_err * 100.0f);
    check("naive_underestimates", rs_naive < RS_TRUE);

    /* error range across absorption fraction f = sigma_a / (1/rs + sigma_a) */
    printf("single_wavelength_error_range:\n");
    for (int f = 5; f <= 50; f += 15) {
        float frac = (float)f / 100.0f;
        float s = 1.0f / RS_TRUE;
        float sa = frac / (1.0f - frac) * s;
        float est = naive_radius(s + sa);
        printf("  absorption_share=%d%% -> rs_err=%.1f%%\n",
               f, fabsf(est - RS_TRUE) / RS_TRUE * 100.0f);
    }

    /* degeneracy: one curve, many (rs, sigma_a) pairs fit equally well */
    float iA[N], iB[N];
    measure(2.0f, 0.10f, 1.0f, 0.0f, R0, R1, N, r, iA);
    measure(4.0f, 0.35f, 1.0f, 0.0f, R0, R1, N, r, iB); /* same k = 0.6 */
    float maxdiff = 0.0f;
    for (int i = 0; i < N; i++) maxdiff = fmaxf(maxdiff, fabsf(iA[i] - iB[i]));
    check("single_wavelength_degenerate", maxdiff < 1e-5f);

    /* bad inputs rejected */
    float x = 0.0f, y = 0.0f;
    check("solve_bad_rho", solve_radius(0.6f, 0.75f, 1.0f, &x, &y) == -1);
    check("solve_absorption_only", solve_radius(0.3f, 0.75f, 2.5f, &x, &y) == -2);
    check("falloff_bad_rs", falloff(1.0f, 0.0f, 0.1f, 1.0f) < 0.0f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

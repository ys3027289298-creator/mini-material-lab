
/* interp: roughness interpolation in two spaces.
 *
 * r = perceptual roughness, the artist slider.
 * a = alpha = r*r, the GGX linear-roughness, the physical quantity.
 * Perceptual interpolation lerps r; physical interpolation lerps alpha.
 * The two give different middle values because r -> alpha is quadratic.
 */
#include <stdio.h>
#include <math.h>

/* which quantity is read out when measuring transition uniformity */
enum { MEASURE_R_PERC = 0, MEASURE_R_PHYS = 1, MEASURE_ALPHA_PHYS = 2 };

/* lerp in perceptual space: the slider itself moves uniformly */
static int rough_perceptual(float t, float r0, float r1, float* out) {
    if (r0 < 0.0f || r1 < 0.0f || r0 > 1.0f || r1 > 1.0f) return -1;
    if (r1 < r0) return -2;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    *out = (1.0f - t) * r0 + t * r1;
    return 0;
}

/* lerp in physical space: alpha = r^2 moves uniformly, then map back to r */
static int rough_physical(float t, float r0, float r1, float* out) {
    if (r0 < 0.0f || r1 < 0.0f || r0 > 1.0f || r1 > 1.0f) return -1;
    if (r1 < r0) return -2;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    float a0 = r0 * r0;
    float a1 = r1 * r1;
    *out = sqrtf((1.0f - t) * a0 + t * a1);
    return 0;
}

/* physical interpolation expressed directly in alpha */
static int alpha_physical(float t, float r0, float r1, float* out) {
    if (r0 < 0.0f || r1 < 0.0f || r0 > 1.0f || r1 > 1.0f) return -1;
    if (r1 < r0) return -2;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    *out = (1.0f - t) * r0 * r0 + t * r1 * r1;
    return 0;
}

/* difference between the two curves at t, measured in r:
 * delta_r(t) = sqrt((1-t)r0^2 + t r1^2) - ((1-t)r0 + t r1) >= 0 */
static int discrepancy_r(float t, float r0, float r1, float* out) {
    float rp = 0.0f, rph = 0.0f;
    if (rough_physical(t, r0, r1, &rph) != 0) return -1;
    if (rough_perceptual(t, r0, r1, &rp) != 0) return -1;
    *out = rph - rp;
    return 0;
}

/* golden-section maximizer of delta_r over [0,1]; the curve is unimodal */
static int peak_discrepancy(float r0, float r1, float* peak_t, float* peak_val) {
    if (r0 < 0.0f || r1 < 0.0f || r0 > 1.0f || r1 > 1.0f) return -1;
    if (r1 < r0) return -2;
    if (r1 == r0) { *peak_t = 0.0f; *peak_val = 0.0f; return 0; }

    const float gr = 0.61803398875f;
    float lo = 0.0f, hi = 1.0f;
    float x1 = hi - gr * (hi - lo);
    float x2 = lo + gr * (hi - lo);
    float f1 = 0.0f, f2 = 0.0f;
    discrepancy_r(x1, r0, r1, &f1);
    discrepancy_r(x2, r0, r1, &f2);
    for (int i = 0; i < 80; i++) {
        if (f1 < f2) {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + gr * (hi - lo);
            discrepancy_r(x2, r0, r1, &f2);
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - gr * (hi - lo);
            discrepancy_r(x1, r0, r1, &f1);
        }
    }
    *peak_t = 0.5f * (lo + hi);
    discrepancy_r(*peak_t, r0, r1, peak_val);
    return 0;
}

/* relative max discrepancy, normalized by the slider span:
 * E = max_t delta_r(t)/(r1-r0) = (r1-r0)/(4(r1+r0)), E = 0.25 when r0 = 0.
 * the same relative maximum holds when both curves are read in alpha. */
static int relative_error(float r0, float r1, float* out) {
    if (r0 < 0.0f || r1 < 0.0f || r0 > 1.0f || r1 > 1.0f) return -1;
    if (r1 < r0) return -2;
    if (r1 == r0) { *out = 0.0f; return 0; }
    float pv = 0.0f, pt = 0.0f;
    peak_discrepancy(r0, r1, &pt, &pv);
    *out = pv / (r1 - r0);
    return 0;
}

/* closed form of the relative error, no search: validates the peak search */
static int relative_error_closed(float r0, float r1, float* out) {
    if (r0 < 0.0f || r1 < 0.0f || r0 > 1.0f || r1 > 1.0f) return -1;
    if (r1 < r0) return -2;
    if (r1 == r0) { *out = 0.0f; return 0; }
    if (r0 == 0.0f) { *out = 0.25f; return 0; }
    *out = (r1 - r0) / (4.0f * (r1 + r0));
    return 0;
}

/* transition uniformity over n equal t steps, measured in the chosen space.
 * each step size is normalized by the mean step (span/n), so the result is
 * smallest-step/largest-step: 1 means every visible increment is equal. */
static int uniformity(int mode, float r0, float r1, int n, float* out) {
    if (n < 2) return -1;
    if (r0 < 0.0f || r1 < 0.0f || r0 > 1.0f || r1 > 1.0f) return -2;
    if (r1 < r0) return -3;

    float x_prev = 0.0f, x_last = 0.0f;
    if (mode == MEASURE_ALPHA_PHYS) {
        alpha_physical(0.0f, r0, r1, &x_prev);
        alpha_physical(1.0f, r0, r1, &x_last);
    } else if (mode == MEASURE_R_PHYS) {
        rough_physical(0.0f, r0, r1, &x_prev);
        rough_physical(1.0f, r0, r1, &x_last);
    } else {
        rough_perceptual(0.0f, r0, r1, &x_prev);
        rough_perceptual(1.0f, r0, r1, &x_last);
    }
    float span = x_last - x_prev;
    if (span == 0.0f) { *out = 1.0f; return 0; }

    float mn = 1.0f, mx = 0.0f;
    for (int i = 1; i <= n; i++) {
        float t = (float)i / (float)n;
        float x = 0.0f;
        if (mode == MEASURE_ALPHA_PHYS) {
            alpha_physical(t, r0, r1, &x);
        } else if (mode == MEASURE_R_PHYS) {
            rough_physical(t, r0, r1, &x);
        } else {
            rough_perceptual(t, r0, r1, &x);
        }
        float step = (x - x_prev) / (span / (float)n);
        if (step < mn) mn = step;
        if (step > mx) mx = step;
        x_prev = x;
    }
    *out = mn / mx;
    return 0;
}

/* choose the interpolation space from a discrepancy budget tol (e.g. 0.2).
 * the two curves are interchangeable only when
 * (r1-r0)/(4(r1+r0)) <= tol, i.e. r1 <= r0*(1+4tol)/(1-4tol).
 * within budget either space works and perceptual keeps the slider even;
 * outside budget they differ, so physical space is required for material
 * mixing that must keep alpha (the microfacet quantity) uniform.
 * returns 0 = perceptual, 1 = physical, < 0 = bad input. */
static int select_space(float r0, float r1, float tol, int* space) {
    if (tol <= 0.0f || tol >= 0.5f) return -1;
    float e = 0.0f;
    if (relative_error(r0, r1, &e) != 0) return -2;
    *space = (e <= tol) ? 0 : 1;
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    float rp = 0.0f, rph = 0.0f;

    /* endpoints coincide in both spaces */
    check("perc_endpoint0", rough_perceptual(0.0f, 0.0f, 1.0f, &rp) == 0 && rp == 0.0f);
    check("phys_endpoint0", rough_physical(0.0f, 0.0f, 1.0f, &rph) == 0 && rph == 0.0f);
    check("perc_endpoint1", rough_perceptual(1.0f, 0.2f, 0.4f, &rp) == 0 && fabsf(rp - 0.4f) < 1e-6f);
    check("phys_endpoint1", rough_physical(1.0f, 0.2f, 0.4f, &rph) == 0 && fabsf(rph - 0.4f) < 1e-6f);

    /* midpoint values: full range and a narrow range */
    rough_perceptual(0.5f, 0.0f, 1.0f, &rp);
    rough_physical(0.5f, 0.0f, 1.0f, &rph);
    check("mid_full_perc", fabsf(rp - 0.5f) < 1e-6f);
    check("mid_full_phys", fabsf(rph - 0.70710678f) < 1e-5f);
    rough_perceptual(0.5f, 0.2f, 0.4f, &rp);
    rough_physical(0.5f, 0.2f, 0.4f, &rph);
    check("mid_narrow_perc", fabsf(rp - 0.3f) < 1e-6f);
    check("mid_narrow_phys", fabsf(rph - 0.31622777f) < 1e-5f);

    /* physical curve never sits below the perceptual curve and stays monotone */
    int ordered = 1, monotone = 1;
    float prev = 0.0f;
    rough_physical(0.0f, 0.0f, 1.0f, &prev);
    for (int i = 1; i <= 50; i++) {
        float t = (float)i / 50.0f;
        rough_perceptual(t, 0.0f, 1.0f, &rp);
        rough_physical(t, 0.0f, 1.0f, &rph);
        if (rph + 1e-7f < rp) ordered = 0;
        if (rph < prev - 1e-7f) monotone = 0;
        prev = rph;
    }
    check("phys_above_perc", ordered);
    check("phys_monotone", monotone);

    /* input validation */
    check("bad_range", rough_physical(0.5f, 1.2f, 0.0f, &rph) == -1);
    check("reversed", rough_perceptual(0.5f, 0.8f, 0.2f, &rp) == -2);
    int space = -1;
    check("bad_tol", select_space(0.2f, 0.4f, 0.6f, &space) == -1);

    /* discrepancy curve: peak t and peak relative error vs closed form */
    float pt = 0.0f, pv = 0.0f, e = 0.0f, ec = 0.0f;
    peak_discrepancy(0.0f, 1.0f, &pt, &pv);
    check("peak_t_full", fabsf(pt - 0.25f) < 1e-3f);
    check("peak_val_full", fabsf(pv - 0.25f) < 1e-3f);
    relative_error(0.0f, 1.0f, &e);
    relative_error_closed(0.0f, 1.0f, &ec);
    check("rel_err_full", fabsf(e - 0.25f) < 1e-3f);
    check("rel_err_matches_closed_full", fabsf(e - ec) < 1e-4f);

    peak_discrepancy(0.2f, 0.4f, &pt, &pv);
    relative_error(0.2f, 0.4f, &e);
    relative_error_closed(0.2f, 0.4f, &ec);
    check("peak_t_narrow", fabsf(pt - (5.0f / 12.0f)) < 1e-3f);
    check("rel_err_narrow", fabsf(e - (1.0f / 12.0f)) < 1e-3f);
    check("rel_err_matches_closed_narrow", fabsf(e - ec) < 1e-4f);
    check("narrow_within_two_tenths", e <= 0.2f);
    relative_error(0.0f, 1.0f, &e);
    check("full_beyond_two_tenths", e > 0.2f);
    relative_error(0.1f, 0.3f, &e);
    check("r1_le_3r0_rule", fabsf(e - 0.125f) < 1e-3f);

    /* uniformity: each interpolation is perfectly uniform in its own space.
     * float accumulation leaves a small residue, so compare against 1 loosely. */
    float u = 0.0f;
    uniformity(MEASURE_R_PERC, 0.0f, 1.0f, 16, &u);
    check("perc_uniform_in_r", fabsf(u - 1.0f) < 1e-5f);
    uniformity(MEASURE_ALPHA_PHYS, 0.0f, 1.0f, 16, &u);
    check("phys_uniform_in_alpha_full", fabsf(u - 1.0f) < 1e-5f);
    uniformity(MEASURE_ALPHA_PHYS, 0.2f, 0.4f, 16, &u);
    check("phys_uniform_in_alpha_narrow", fabsf(u - 1.0f) < 1e-5f);

    /* physical curve read in r: analytical limit U = r0/r1; at finite n the
     * discrete value approaches it from above, so bound against limit + step. */
    uniformity(MEASURE_R_PHYS, 0.2f, 0.4f, 16, &u);
    check("phys_r_uniform_narrow", u > 0.5f && u < 0.55f);
    /* full range r0 = 0: the first step is the smallest, ~1/(2 sqrt(n)) */
    uniformity(MEASURE_R_PHYS, 0.0f, 1.0f, 16, &u);
    check("phys_r_uniform_full_firststep",
          fabsf(u - (1.0f / (2.0f * sqrtf(16.0f)))) < 0.01f);

    /* space selection from the two-tenths discrepancy budget */
    check("select_narrow_perceptual",
          select_space(0.2f, 0.4f, 0.2f, &space) == 0 && space == 0);
    check("select_full_physical",
          select_space(0.0f, 1.0f, 0.2f, &space) == 0 && space == 1);

    /* demo tables */
    const float ranges[2][2] = {{0.0f, 1.0f}, {0.2f, 0.4f}};
    for (int k = 0; k < 2; k++) {
        float r0 = ranges[k][0], r1 = ranges[k][1];
        relative_error(r0, r1, &e);
        int sp = -1;
        select_space(r0, r1, 0.2f, &sp);
        float ur = 0.0f, ua = 0.0f;
        uniformity(MEASURE_R_PHYS, r0, r1, 16, &ur);
        uniformity(MEASURE_ALPHA_PHYS, r0, r1, 16, &ua);
        printf("\nrange [%.1f,%.1f]  E=%.4f  space=%s  U_r=%.3f U_alpha=%.3f\n",
               r0, r1, e, sp == 0 ? "perceptual" : "physical", ur, ua);
        printf("  t     r_perc  r_phys  delta_r\n");
        for (int i = 0; i <= 4; i++) {
            float t = (float)i / 4.0f;
            float d = 0.0f;
            rough_perceptual(t, r0, r1, &rp);
            rough_physical(t, r0, r1, &rph);
            discrepancy_r(t, r0, r1, &d);
            printf("  %.2f   %.4f  %.4f  %.4f\n", t, rp, rph, d);
        }
    }

    /* ASCII curves over the full range: # = physical r=sqrt(t), o = perceptual r=t */
    printf("\nfull [0,1] curves (# physical r=sqrt(t), o perceptual r=t)\n");
    for (int row = 10; row >= 0; row--) {
        float y = (float)row / 10.0f;
        char line[43];
        for (int i = 0; i < 42; i++) line[i] = ' ';
        line[42] = '\0';
        int cp = (int)lroundf(y * y * 40.0f);   /* t = r^2 for the physical curve */
        int co = (int)lroundf(y * 40.0f);       /* t = r for the perceptual curve */
        line[cp] = '#';
        line[co] = (co == cp) ? '#' : 'o';
        printf("%.1f |%s\n", y, line);
    }
    printf("   +----------------------------------------\n");
    printf("    0                   t                  1\n");

    printf("\nall_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

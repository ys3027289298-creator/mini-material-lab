
/* bands: tonal quantization (posterization) into N discrete layers.
 *
 * Two failure modes are modeled here:
 *   1. contour rings on a curved surface - layer spacing vs. display quantum
 *      and the screen-space ring gap on a diffuse sphere.
 *   2. layer drift under exposure change - absolute thresholds (quantize after
 *      lighting, fixed thresholds) vs. exposure-normalized thresholds (quantize
 *      after lighting but thresholds scale with exposure).
 *
 * Model:
 *   material response m in [0, R], R = lighting range
 *   exposure factor e in [1/E, 1], E = exposure range ratio (E stops -> 2^stops)
 *   post-lighting signal x = e * m, display value d = x / R in [0, 1]
 *   display quantum q (8-bit: 1/255)
 */
#include <stdio.h>
#include <math.h>

/* signal-space layer spacing: range split into N equal steps */
static float layer_spacing(float range, int n) {
    return range / (float)n;
}

/* minimum layer count that hides the steps: spacing must not exceed one
 * display quantum, N_min = ceil(R / q) */
static int min_layers(float range, float quantum) {
    return (int)ceilf(range / quantum);
}

/* screen radius (in pixels) of the k-th layer boundary on a diffuse sphere of
 * radius a: m = n.l = sqrt(1 - (r/a)^2), boundary m_k = R*k/N */
static float contour_radius(float a, int k, int n) {
    float u = (float)k / (float)n;                 /* normalized m_k / R */
    return a * sqrtf(1.0f - u * u);
}

/* exact screen-space gap between boundary k-1 and k (pixels) */
static float contour_gap_exact(float a, int k, int n) {
    return contour_radius(a, k - 1, n) - contour_radius(a, k, n);
}

/* differential approximation: dr/dm * dm, dm = R/N.
 * g ~ a*k / (N^2 * sqrt(1 - (k/N)^2)); R cancels out */
static float contour_gap_approx(float a, int k, int n) {
    float u = (float)k / (float)n;
    return a * (float)k / ((float)n * (float)n * sqrtf(1.0f - u * u));
}

/* layer index of a response m at exposure e.
 * normalized=0: absolute thresholds, fixed in display-code space (drifts)
 * normalized=1: thresholds scaled by exposure (material-relative, no drift) */
static int layer_index(float m, float range, int n, float e, int normalized) {
    float pos = normalized ? m / range : e * m / range;
    int idx = (int)floorf((float)n * pos);
    if (idx < 0) idx = 0;
    if (idx >= n) idx = n - 1;
    return idx;
}

/* analytic worst-case absolute-threshold drift when exposure drops from 1 to
 * 1/E: j changes by (N*m/R)*(1 - 1/E), maximized at m -> R */
static float drift_abs_analytic(int n, float e_ratio) {
    return (float)n * (1.0f - 1.0f / e_ratio);
}

/* simulated worst-case drift over a dense material-response grid */
static int drift_sim(float range, int n, float e_lo, float e_hi, int normalized) {
    int worst = 0;
    int samples = 10000;
    for (int i = 1; i < samples; i++) {
        float m = range * (float)i / (float)samples;
        int j_lo = layer_index(m, range, n, e_lo, normalized);
        int j_hi = layer_index(m, range, n, e_hi, normalized);
        int d = j_hi - j_lo;
        if (d > worst) worst = d;
    }
    return worst;
}

/* dark-end spacing at the dimmest exposure (e = 1/E) under normalized
 * thresholds, measured in display quanta: g_dark = R / (q*E*N) */
static float dark_gap_quanta(float range, float quantum, int n, float e_ratio) {
    return range / (quantum * e_ratio * (float)n);
}

/* number of dark layers that collapse into the black code value at e = 1/E.
 * layer k sits at display value k/(E*N) (R=1 convention, generalized with R);
 * it is lost when R*k/(E*N) < q, i.e. k < q*E*N/R */
static int dark_lost_analytic(float range, float quantum, int n, float e_ratio) {
    float limit = quantum * e_ratio * (float)n / range;
    int lost = (int)ceilf(limit) - 1;
    return lost > 0 ? lost : 0;
}

/* simulation: count layer boundaries landing on display code 0 at e = 1/E,
 * and count the distinct display codes the N plateaus actually occupy */
static void dark_lost_sim(float range, float quantum, int n, float e_ratio,
                          int* lost, int* distinct) {
    float e = 1.0f / e_ratio;
    int prev_code = -1;
    *lost = 0;
    *distinct = 0;
    for (int k = 1; k <= n; k++) {
        float m = range * (float)k / (float)n;
        int code = (int)floorf(e * m / range / quantum);
        if (code == 0) (*lost)++;
        if (code != prev_code) { (*distinct)++; prev_code = code; }
    }
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static int within20(float analytic, float measured) {
    if (analytic < 1.0f) return measured <= 1.0f;
    return fabsf(measured - analytic) / analytic <= 0.20f;
}

int main(void) {
    const float R = 1.0f;          /* lighting range, normalized */
    const float q = 1.0f / 255.0f; /* 8-bit display quantum */
    const float a = 200.0f;        /* sphere radius in pixels */

    /* ---- problem 1: spacing vs. quantum level ---- */
    check("spacing_formula", fabsf(layer_spacing(R, 64) - 1.0f / 64.0f) < 1e-6f);

    int nmin = min_layers(R, q);
    check("min_layers_value", nmin == 255);
    check("min_layers_bandfree",
          layer_spacing(R, nmin) <= q && layer_spacing(R, nmin - 1) > q);

    /* sphere contours: rings pack toward the silhouette */
    int n = 32;
    check("contour_silhouette_subpixel", contour_gap_exact(a, 1, n) < 1.0f);
    /* ring gap grows from the silhouette toward the center: g1 < g2 < ... */
    int monotone = 1;
    for (int k = 2; k <= n; k++) {
        if (!(contour_gap_exact(a, k - 1, n) < contour_gap_exact(a, k, n)))
            monotone = 0;
    }
    check("contour_bunches_at_silhouette", monotone);
    check("contour_pack_ratio",
          contour_gap_exact(a, 1, n) * 100.0f < contour_gap_exact(a, n, n));

    /* differential approximation within 20% away from either pole, where the
     * finite step R/N is small relative to the distance to the edge */
    int approx_ok = 1;
    for (int k = n / 4; k <= 3 * n / 4; k++) {
        float ex = contour_gap_exact(a, k, n);
        if (fabsf(contour_gap_approx(a, k, n) - ex) / ex > 0.20f) approx_ok = 0;
    }
    check("contour_approx_within20", approx_ok);

    /* ---- problem 2: layer drift ---- */
    float E = 8.0f;
    int sim_abs = drift_sim(R, n, 1.0f / E, 1.0f, 0);
    check("drift_abs_within20", within20(drift_abs_analytic(n, E), (float)sim_abs));
    check("drift_norm_zero", drift_sim(R, n, 1.0f / E, 1.0f, 1) == 0);

    /* drift grows with exposure range and with layer count */
    check("drift_grows_exposure",
          drift_sim(R, n, 1.0f / 32.0f, 1.0f, 0) > sim_abs);
    check("drift_grows_layers",
          drift_sim(R, 128, 1.0f / E, 1.0f, 0) > sim_abs);

    /* ---- dark-end loss under normalized thresholds ---- */
    check("dark_gap_formula",
          fabsf(dark_gap_quanta(R, q, 64, 8.0f) - 255.0f / 512.0f) < 1e-4f);

    int loss_cases_ok = 1;
    const float cases[][2] = { {8, 8}, {64, 8}, {64, 32}, {256, 8}, {256, 32} };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int cn = (int)cases[i][0];
        float ce = cases[i][1];
        int lost_a = dark_lost_analytic(R, q, cn, ce);
        int lost_s = 0, distinct = 0;
        dark_lost_sim(R, q, cn, ce, &lost_s, &distinct);
        if (!within20((float)lost_a, (float)lost_s)) loss_cases_ok = 0;
    }
    check("dark_loss_within20", loss_cases_ok);

    /* wider exposure range loses more dark layers at fixed N */
    int l8 = 0, d8 = 0, l32 = 0, d32 = 0;
    dark_lost_sim(R, q, 64, 8.0f, &l8, &d8);
    dark_lost_sim(R, q, 64, 32.0f, &l32, &d32);
    check("dark_loss_grows_exposure", l32 > l8 && d32 < d8);

    /* ---- report ---- */
    printf("\n");
    printf("range R=%.3f  quantum q=1/%d  sphere radius=%.0fpx\n",
           R, (int)lroundf(1.0f / q), a);
    printf("min_layers_bandfree N_min=ceil(R/q)=%d (spacing %.5f vs q %.5f)\n",
           nmin, layer_spacing(R, nmin), q);
    printf("\n");
    printf(" N    E  spacing   sp/q   abs_drift  norm_drift  dark_gap(q)  lost  distinct\n");
    const int rows_n[] = { 8, 8, 32, 64, 64, 256, 256 };
    const float rows_e[] = { 4, 8, 8, 8, 32, 8, 32 };
    for (unsigned i = 0; i < sizeof(rows_n) / sizeof(rows_n[0]); i++) {
        int cn = rows_n[i];
        float ce = rows_e[i];
        float sp = layer_spacing(R, cn);
        int da = drift_sim(R, cn, 1.0f / ce, 1.0f, 0);
        int dn = drift_sim(R, cn, 1.0f / ce, 1.0f, 1);
        float gap = dark_gap_quanta(R, q, cn, ce);
        int lost = 0, distinct = 0;
        dark_lost_sim(R, q, cn, ce, &lost, &distinct);
        printf("%3d %4.0f  %.5f  %6.2f  %9d  %10d  %11.3f  %4d  %8d\n",
               cn, ce, sp, sp / q, da, dn, gap, lost, distinct);
    }
    printf("\n");
    printf("sphere contour gaps (N=%d, a=%.0fpx): silhouette=%.3fpx, center=%.1fpx\n",
           n, a, contour_gap_exact(a, 1, n), contour_gap_exact(a, n, n));

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

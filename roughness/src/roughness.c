/* roughness: GGX peak vs roughness, highlight size, and a resolution
   ceiling for a spatially varying roughness map. Self-testing like the
   sibling modules (brdf/, layers/, detail/).

   The story. Same plastic can read as metal because the roughness is wrong,
   not the colour: GGX peaks at 1/(pi alpha^2), so alpha 0.2 -> 0.05 raises
   the peak 16x and turns a broad sheen into a point.

   A real material's roughness is a map, not a constant. Variation inside a
   highlight's footprint is invisible (the highlight averages it), but
   variation at the per-texel scale makes each highlight land on a different
   value and the highlight breaks into noise. Define

       F = f_map / f_hl,   f_hl = 1 / L

   where f_map is the map's highest representable variation frequency and L
   is the highlight's angular size (its FWHM). F > 1 means the map can vary
   faster than a highlight resolves: fragmented. The resolution ceiling is
   then the texel density R at which F = 1, i.e. R = f_hl. */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979
#endif

/* GGX / Trowbridge-Reitz normal distribution, identical to brdf/ */
static int ggx_d(double n_dot_h, double alpha, double* out) {
    if (alpha <= 0.0) return -1;
    if (n_dot_h < 0.0) n_dot_h = 0.0;
    if (n_dot_h > 1.0) n_dot_h = 1.0;
    double a2 = alpha * alpha;
    double d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    *out = a2 / (M_PI * d * d);
    return 0;
}

/* peak: D at n.h = 1, the reciprocal of alpha^2 times 1/pi */
static int ggx_peak(double alpha, double* out) {
    if (alpha <= 0.0) return -1;
    *out = 1.0 / (M_PI * alpha * alpha);
    return 0;
}

/* exact angular full width at half maximum (radians). D = peak/2 gives
   sin^2(theta/2) = alpha^2 (sqrt2-1)/(1-alpha^2); the half angle is the
   arcsine of the square root of that, and the width is twice it. */
static int ggx_fwhm(double alpha, double* out) {
    if (alpha <= 0.0 || alpha >= 1.0) return -1;
    double s2 = alpha * alpha * (sqrt(2.0) - 1.0) / (1.0 - alpha * alpha);
    *out = 2.0 * asin(sqrt(s2));
    return 0;
}

/* small-alpha limit: 2 sqrt(sqrt2 - 1) alpha = 1.2872 alpha */
static double ggx_fwhm_small(double alpha) {
    return 2.0 * sqrt(sqrt(2.0) - 1.0) * alpha;
}

/* relative peak error from a roughness swing alpha0(1-a) .. alpha0(1+a):
   peak ~ alpha^-2, so r = (1+a)^2/(1-a)^2 - 1 */
static double peak_contrast(double a) {
    double lo = 1.0 - a, hi = 1.0 + a;
    return (hi * hi) / (lo * lo) - 1.0;
}

/* amplitude that produces a target peak contrast, inverse of peak_contrast */
static double amplitude_for_contrast(double r) {
    double q = sqrt(1.0 + r);
    return (q - 1.0) / (q + 1.0);
}

/* highlight bandwidth: an object of angular size L has spatial frequency 1/L */
static double highlight_bandwidth(double L) {
    return 1.0 / L;
}

/* fragmentation degree: map frequency over highlight frequency.
   F <= 1 uniform, F ~ 1 flickers, F > 1 breaks into noise. */
static int fragmentation_degree(double f_map, double L, double* out) {
    if (f_map <= 0.0 || L <= 0.0) return -1;
    *out = f_map * L;
    return 0;
}

/* resolution ceiling in texels per radian: F = 1 at f_map = 1/L */
static int resolution_ceiling(double L, double* out) {
    if (L <= 0.0) return -1;
    *out = 1.0 / L;
    return 0;
}

/* texels around a full 2*pi parameter wrap at that texel density */
static double texels_around_sphere(double L) {
    return 2.0 * M_PI / L;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}
static void check_near(const char* name, double got, double want, double tol) {
    int ok = fabs(got - want) <= tol * fabs(want);
    printf("%s=%d\n", name, ok);
    if (!ok) failures++;
}

/* the run: alpha0 = 0.05, peak budget 20%, three amplitudes filling it */
#define ALPHA0 0.05
#define BUDGET 0.20

int main(void) {
    double d = 0.0;

    /* --- peak expression and the 16x example ---------------------------- */
    double p02 = 0.0, p005 = 0.0, d02 = 0.0, d005 = 0.0;
    check("peak_ok", ggx_peak(0.2, &p02) == 0);
    ggx_peak(0.05, &p005);
    check_near("peak_value", p02, 1.0 / (M_PI * 0.04), 1e-12);
    check_near("peak_ratio_0p2_to_0p05", p005 / p02, 16.0, 1e-12);
    ggx_d(1.0, 0.2, &d02);
    ggx_d(1.0, 0.05, &d005);
    check_near("ggx_d_matches_peak", d02, p02, 1e-9);
    check_near("ggx_d_ratio_16x", d005 / d02, 16.0, 1e-6);
    check("peak_rejects_zero", ggx_peak(0.0, &d) == -1);

    /* --- exact FWHM and its small-alpha limit --------------------------- */
    double f = 0.0;
    check("fwhm_ok", ggx_fwhm(0.05, &f) == 0);
    check_near("fwhm_small_alpha", f, ggx_fwhm_small(0.05), 3e-3);
    double f01 = 0.0;
    ggx_fwhm(0.1, &f01);
    check_near("fwhm_constant", f01 / 0.1, 1.2872, 1e-2);
    {
        /* solve D(cos(theta/2)) = peak/2 numerically and compare */
        double peak = 0.0;
        ggx_peak(0.2, &peak);
        double lo = 0.0, hi = 1.2;
        for (int i = 0; i < 100; i++) {
            double mid = 0.5 * (lo + hi);
            double dm = 0.0;
            ggx_d(cos(0.5 * mid), 0.2, &dm);
            if (dm > 0.5 * peak) lo = mid; else hi = mid;
        }
        double fd = 0.0;
        ggx_fwhm(0.2, &fd);
        check_near("fwhm_exact_root", 0.5 * (lo + hi), fd, 1e-6);
    }

    /* --- 20% peak budget fixes the amplitude scale ---------------------- */
    double a_budget = amplitude_for_contrast(BUDGET);
    check_near("budget_amplitude", a_budget, 0.04555, 1e-3);
    check_near("budget_roundtrip", peak_contrast(a_budget), BUDGET, 1e-9);
    check("contrast_monotone", peak_contrast(0.30) > peak_contrast(0.10) &&
                               peak_contrast(0.10) > peak_contrast(0.03));

    /* --- fragmentation and the resolution ceiling ----------------------- */
    {
        double F = 0.0;
        check("frag_ok", fragmentation_degree(20.0, 0.05, &F) == 0);
        check_near("frag_value", F, 1.0, 1e-12);
        check("frag_rejects_zero", fragmentation_degree(0.0, 0.05, &F) == -1);

        double R = 0.0;
        check("ceiling_ok", resolution_ceiling(0.05, &R) == 0);
        check_near("ceiling_value", R, 20.0, 1e-12);
        /* at the ceiling a full-wrap map holds 2*pi*R texels */
        check_near("ceiling_texels", texels_around_sphere(0.05), 2.0 * M_PI * 20.0, 1e-12);

        /* a highlight at F = 1: one map cycle per highlight */
        double arg = 0.0;
        fragmentation_degree(R, 0.05, &arg);
        check_near("ceiling_is_F_one", arg, 1.0, 1e-12);
    }

    /* --- three amplitude tiers within the budget ------------------------ */
    printf("%-6s %8s %8s %9s %9s %8s %8s %7s\n",
           "tier", "a", "dPeak", "L(mrad)", "f_hl", "N_cap", "F@256", "verdict");
    double tiers[3] = { a_budget / 3.0, 2.0 * a_budget / 3.0, a_budget };
    const double R_ref = 256.0 / (2.0 * M_PI); /* 256-wide equirect wrap */
    double N_caps[3] = { 0.0, 0.0, 0.0 };
    for (int t = 0; t < 3; t++) {
        double a = tiers[t];
        double c = peak_contrast(a);
        /* the largest alpha in the strip drives the smallest highlight */
        double L = 0.0;
        ggx_fwhm(ALPHA0 * (1.0 + a), &L);
        double f_hl = highlight_bandwidth(L);
        double Rc = 0.0;
        resolution_ceiling(L, &Rc);
        double Nc = texels_around_sphere(L);
        N_caps[t] = Nc;
        double F_ref = 0.0;
        fragmentation_degree(R_ref, L, &F_ref);
        const char* verdict = F_ref > 1.0 ? "noisy" : "uniform";
        printf("%-6d %8.4f %7.1f%% %9.2f %9.2f %8.1f %8.2f %7s\n",
               t + 1, a, c * 100.0, L * 1e3, f_hl, Nc, F_ref, verdict);

        /* every tier is inside the 20% peak budget */
        char nm[64];
        snprintf(nm, sizeof nm, "tier_%d_within_budget", t);
        check(nm, c <= BUDGET + 1e-9);
        /* ceiling holds F = 1 exactly */
        snprintf(nm, sizeof nm, "tier_%d_ceiling", t);
        double at = 0.0;
        fragmentation_degree(Rc, L, &at);
        check(nm, fabs(at - 1.0) < 1e-12);
        /* half the ceiling is uniform, double is noise */
        snprintf(nm, sizeof nm, "tier_%d_below_ceiling", t);
        fragmentation_degree(0.5 * Rc, L, &at);
        check(nm, at < 1.0);
        snprintf(nm, sizeof nm, "tier_%d_above_ceiling", t);
        fragmentation_degree(2.0 * Rc, L, &at);
        check(nm, at > 1.0);
    }

    /* the ceiling is essentially set by alpha0, not the variation amplitude:
       across the whole budget N_cap moves less than 4% */
    {
        double spread = (N_caps[0] - N_caps[2]) / N_caps[2];
        check("ceiling_amplitude_insensitive", spread < 0.04);
        /* and it is a tight ~96-texel wrap, not a large budget */
        check_near("ceiling_texels_near_96", N_caps[2], 93.2, 0.02);
    }

    /* at the 256-wide reference every tier fragments; at 64-wide none do */
    for (int t = 0; t < 3; t++) {
        double L = 0.0;
        ggx_fwhm(ALPHA0 * (1.0 + tiers[t]), &L);
        double F64 = 0.0, F256 = 0.0;
        fragmentation_degree(64.0 / (2.0 * M_PI), L, &F64);
        fragmentation_degree(256.0 / (2.0 * M_PI), L, &F256);
        char nm[64];
        snprintf(nm, sizeof nm, "tier_%d_64wide_uniform", t);
        check(nm, F64 < 1.0);
        snprintf(nm, sizeof nm, "tier_%d_256wide_noisy", t);
        check(nm, F256 > 1.0);
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

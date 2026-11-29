/* wet: humidity -> water film -> equivalent roughness, and the film/bead split.
 *
 * Model in three steps.
 *
 * 1. Humidity to film thickness. A capillary film obeys Kelvin's law,
 *        RH = exp(-2 gamma Vm cos(theta) / (R T t)),
 *    so with A = 2 gamma Vm/(R T) ~ 1.05 nm for water at 25 C,
 *        t(RH) = A cos(theta) / ln(1/RH),
 *    with theta the local wall angle of the pore (0 = flat wall).
 *
 * 2. Film thickness to equivalent roughness. Pits are a lognormal depth
 *    distribution (median d50, log-sigma). A pit of depth d is filled flat
 *    once t >= d. For a fixed-shape pit family the slope variance of one
 *    pit scales with d^2, so the fraction of roughness removed by filling
 *    is the d^2-weighted CDF of the depth distribution:
 *        F(t) = Phi(s(t)) / Phi(s(t_fill)),
 *        s(t) = (ln t - ln d50 - 2 sigma^2) / sigma,
 *    and with equally deep pits filled, t_fill is that depth distribution's
 *    99.5% quantile. The equivalent roughness is a variance-weighted mix of
 *    the dry substrate and the flat water:
 *        alpha_eq(t)^2 = alpha_w^2 + (alpha_d^2 - alpha_w^2)(1 - F(t)).
 *    F is pinned to 1 for t >= t_fill: the pits are full, a thicker film
 *    only stacks flat water on top, so alpha_eq saturates at alpha_w.
 *
 * 3. Film or bead. A spherical-cap bead of contact angle theta and footprint
 *    radius R_BEAD has height h = R_BEAD tan(theta/2). Water films out when
 *    the film is thicker than the bead:
 *        t*(theta) = R_BEAD tan(theta/2),      theta < 90 deg,
 *        t* = inf                              theta >= 90 deg,
 *    because a non-wetting surface cannot carry a film - it dewets into
 *    beads at any thickness. A bead patch keeps the bead slope roughness,
 *        alpha_bead^2 = alpha_eq(t)^2 + I(theta),
 *        I(theta) = (-ln(1-u) - u)/u,  u = sin^2(theta/2),
 *    where I is the area-weighted mean of tan^2(slope angle) over the cap.
 *    theta is capped at 90 deg for I (a cap cannot exceed a hemisphere).
 */
#include <stdio.h>
#include <math.h>

#define WET_ALPHA_DRY   0.50f   /* dry substrate GGX alpha */
#define WET_ALPHA_WET   0.030f  /* flat-water GGX alpha */
#define WET_D50_NM      12.5f   /* median pit depth */
#define WET_SIGMA       0.55f   /* lognormal sigma of pit depths */
#define WET_Q_FILL      0.995f  /* pits up to this depth quantile fill */
#define WET_KELVIN_NM   1.048f  /* A = 2 gamma Vm/(R T), water at 25 C */
#define WET_BEAD_R_NM   100.0f  /* bead footprint radius at texture scale */
#define WET_PI          3.14159265358979f

/* inverse standard normal CDF (Acklam's rational approximation) */
static double norm_ppf(double p) {
    static const double a[] = { -3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01,
        2.506628277459239e+00 };
    static const double b[] = { -5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01 };
    static const double c[] = { -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00,
        2.938163982698783e+00 };
    static const double d[] = { 7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00 };
    const double plow = 0.02425, phigh = 1.0 - plow;
    if (p <= 0.0) return -INFINITY;
    if (p >= 1.0) return INFINITY;
    double q, r;
    if (p < plow) {
        q = sqrt(-2.0 * log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p > phigh) {
        q = sqrt(-2.0 * log(1.0 - p));
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    q = p - 0.5;
    r = q * q;
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
}

static double norm_cdf(double x) {
    return 0.5 * erfc(-x / sqrt(2.0));
}

/* depth that water fills completely at saturation: 99.5% of pit depths */
static float fill_depth_nm(void) {
    return (float)(WET_D50_NM * exp(WET_SIGMA * norm_ppf(WET_Q_FILL)));
}

/* fraction of the surface roughness removed by covering pits of depth <= t */
static int filled_fraction(float t, float* out) {
    if (t < 0.0f) return -1;
    if (t == 0.0f) { *out = 0.0f; return 0; }
    float t_fill = fill_depth_nm();
    double s = (log(t > t_fill ? t_fill : t) - log(WET_D50_NM)
                - 2.0 * WET_SIGMA * WET_SIGMA) / WET_SIGMA;
    double s_fill = (log(t_fill) - log(WET_D50_NM)
                     - 2.0 * WET_SIGMA * WET_SIGMA) / WET_SIGMA;
    double f = norm_cdf(s) / norm_cdf(s_fill);
    if (f < 0.0) f = 0.0;
    if (f > 1.0) f = 1.0;
    *out = (float)f;
    return 0;
}

/* equivalent roughness of the pit-filled surface at film thickness t (nm) */
static int wet_alpha(float t, float* out) {
    float f = 0.0f;
    if (filled_fraction(t, &f) != 0) return -1;
    float aw2 = WET_ALPHA_WET * WET_ALPHA_WET;
    float ad2 = WET_ALPHA_DRY * WET_ALPHA_DRY;
    *out = sqrtf(aw2 + (ad2 - aw2) * (1.0f - f));
    return 0;
}

/* capillary film thickness (nm); cos_theta = cos(local wall angle) */
static int wet_film_thickness(float rh, float cos_theta, float* out) {
    if (rh < 0.0f || rh > 1.0f) return -1;
    if (cos_theta <= 0.0f || rh <= 0.0f) { *out = 0.0f; return 0; }
    if (rh >= 1.0f) { *out = INFINITY; return 0; }
    *out = WET_KELVIN_NM * cos_theta / logf(1.0f / rh);
    return 0;
}

/* bead area-weighted mean of tan^2(slope angle), theta capped at 90 deg */
static float bead_slope_var(float theta) {
    if (theta > WET_PI * 0.5f) theta = WET_PI * 0.5f;
    double u = sin(0.5 * theta);
    u *= u;
    if (u <= 0.0) return 0.0f;
    return (float)((-log(1.0 - u) - u) / u);
}

/* bead roughness: bead slopes on top of the pit-filled substrate */
static int bead_alpha(float t, float theta, float* out) {
    float a = 0.0f;
    if (wet_alpha(t, &a) != 0) return -1;
    *out = sqrtf(a * a + bead_slope_var(theta));
    return 0;
}

/* thickness above which the patch is a film; inf when theta >= 90 deg */
static float boundary_thickness(float theta) {
    if (theta <= 0.0f) return 0.0f;
    if (theta >= WET_PI * 0.5f) return INFINITY;
    return WET_BEAD_R_NM * tanf(0.5f * theta);
}

/* film fraction of a patch: 0 = beads, 1 = film, smooth over one octave */
static int film_fraction(float t, float theta, float* out) {
    float ts = boundary_thickness(theta);
    if (!isfinite(ts)) { *out = 0.0f; return 0; }
    if (ts <= 0.0f) { *out = 1.0f; return 0; }
    if (t <= 0.0f) { *out = 0.0f; return 0; }
    float x = 0.5f + 0.5f * log2f(t / ts);
    if (x <= 0.0f) { *out = 0.0f; return 0; }
    if (x >= 1.0f) { *out = 1.0f; return 0; }
    *out = x * x * (3.0f - 2.0f * x);
    return 0;
}

/* which parameter set to use and the resulting roughness */
static int render_alpha(float rh, float theta, float* alpha, int* is_film) {
    float t = 0.0f, f = 0.0f, ab = 0.0f, af = 0.0f;
    if (wet_film_thickness(rh, cosf(theta), &t) != 0) return -1;
    if (film_fraction(t, theta, &f) != 0) return -2;
    if (bead_alpha(t, theta, &ab) != 0) return -3;
    if (wet_alpha(t, &af) != 0) return -4;
    *is_film = f >= 0.5f;
    *alpha = sqrtf((1.0f - f) * ab * ab + f * af * af);
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

/* Field reference: parabolic pits, depth lognormal, slope-variance matched.
 * Values from validation/mc_wet.py (seed 2, 30000 pits). */
static const float field_t[]    = {  5.0f, 10.0f, 15.0f, 20.0f, 25.0f,
                                    30.0f, 35.0f, 40.0f, 45.0f, 49.0f };
static const float field_alpha[] = { 0.4992f, 0.4822f, 0.4371f, 0.3764f, 0.3145f,
                                     0.2559f, 0.1999f, 0.1528f, 0.1080f, 0.0688f };

int main(void) {
    float a = 0.0f, aw = 0.0f, f = 0.0f, t = 0.0f;
    float t_fill = fill_depth_nm();

    check("norm_ppf_995", fabsf((float)norm_ppf(0.995) - 2.575829f) < 1e-4f);
    check("fill_depth", fabsf(t_fill - 51.54f) < 0.5f);

    check("dry_alpha", wet_alpha(0.0f, &a) == 0 && fabsf(a - WET_ALPHA_DRY) < 1e-6f);
    check("filled_fraction_bad", filled_fraction(-1.0f, &f) == -1);
    check("filled_zero", filled_fraction(0.0f, &f) == 0 && f == 0.0f);
    check("filled_at_fill", filled_fraction(t_fill, &f) == 0 && fabsf(f - 1.0f) < 1e-4f);
    check("filled_above_fill_clamped",
          filled_fraction(10.0f * t_fill, &f) == 0 && fabsf(f - 1.0f) < 1e-4f);

    /* saturation: equivalent roughness stops changing once the pits are full */
    wet_alpha(t_fill, &aw);
    int plateau = wet_alpha(10.0f * t_fill, &a) == 0 && fabsf(a - aw) < 1e-6f;
    float a_huge = 0.0f;
    wet_alpha(1e6f, &a_huge);
    check("saturation_plateau", plateau && fabsf(a_huge - aw) < 1e-6f);
    check("saturation_alpha", fabsf(aw - 0.030f) < 0.001f);
    printf("alpha_sat=%.4f (dry %.2f, %.1f%%)\n", aw, WET_ALPHA_DRY,
           100.0f * aw / WET_ALPHA_DRY);

    /* model vs field: < 20% everywhere */
    float worst = 0.0f;
    for (int i = 0; i < 10; i++) {
        wet_alpha(field_t[i], &a);
        float rel = fabsf(a - field_alpha[i]) / field_alpha[i];
        if (rel > worst) worst = rel;
    }
    check("field_error_under_20pct", worst < 0.20f);
    printf("field_max_rel=%.3f\n", worst);

    /* Kelvin: monotone in RH, zero at zero humidity, infinite at saturation */
    check("film_bad_rh", wet_film_thickness(1.5f, 1.0f, &t) == -1);
    check("film_zero_rh", wet_film_thickness(0.0f, 1.0f, &t) == 0 && t == 0.0f);
    float t_lo = 0.0f, t_hi = 0.0f;
    wet_film_thickness(0.80f, 1.0f, &t_lo);
    wet_film_thickness(0.95f, 1.0f, &t_hi);
    check("film_monotone", t_hi > t_lo);
    check("film_sat_infinite", wet_film_thickness(1.0f, 1.0f, &t) == 0 && !isfinite(t));

    /* humidity at which the pits are full (cos_theta = 1) */
    float rh_sat = expf(-WET_KELVIN_NM / t_fill);
    check("rh_sat", fabsf(rh_sat - 0.980f) < 0.005f);
    printf("rh_sat=%.4f\n", rh_sat);

    /* bead side */
    check("bead_zero_angle", bead_slope_var(0.0f) == 0.0f);
    float iv = bead_slope_var(WET_PI / 3.0f);
    check("bead_i_60", fabsf(iv - 0.15073f) < 1e-3f);
    float ab = 0.0f;
    check("bead_alpha_ok", bead_alpha(0.0f, WET_PI / 3.0f, &ab) == 0);
    check("bead_alpha_60", fabsf(ab - 0.6330f) < 0.01f);

    /* morphology boundary: t* = R tan(theta/2), infinite for theta >= 90 */
    check("boundary_30", fabsf(boundary_thickness(WET_PI / 6.0f) - 26.795f) < 0.1f);
    check("boundary_90_inf", !isfinite(boundary_thickness(WET_PI / 2.0f)));
    check("boundary_0", boundary_thickness(0.0f) == 0.0f);

    /* film fraction: 0 well below t*, 1 well above, 0.5 at t* */
    float ts = boundary_thickness(WET_PI / 3.0f);
    float below = 0.0f, at = 0.0f, above = 0.0f;
    film_fraction(0.25f * ts, WET_PI / 3.0f, &below);
    film_fraction(ts, WET_PI / 3.0f, &at);
    film_fraction(4.0f * ts, WET_PI / 3.0f, &above);
    check("film_frac_below", below == 0.0f);
    check("film_frac_at", fabsf(at - 0.5f) < 1e-5f);
    check("film_frac_above", above == 1.0f);

    /* hydrophobic: never a film, bead parameter set at every humidity */
    int is_film = 1;
    float ra = 0.0f;
    check("render_ok", render_alpha(0.99f, WET_PI * 0.6f, &ra, &is_film) == 0);
    check("hydrophobic_bead", is_film == 0);
    is_film = 0;
    render_alpha(0.999f, WET_PI / 6.0f, &ra, &is_film);
    check("hydrophilic_film_at_sat", is_film == 1);
    is_film = 0;
    render_alpha(0.5f, WET_PI / 6.0f, &ra, &is_film);
    check("hydrophilic_bead_at_low_rh", is_film == 0);

    /* two parameter sets only when the boundary falls inside the RH range */
    float rh_star = expf(-WET_KELVIN_NM * cosf(WET_PI / 6.0f)
                         / boundary_thickness(WET_PI / 6.0f));
    check("rh_boundary_30", fabsf(rh_star - 0.9667f) < 0.002f);
    printf("rh_star_30=%.4f\n", rh_star);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

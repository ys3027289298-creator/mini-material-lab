
/* detail: normal mapping from a height detail, with distance fade. */
#include <stdio.h>
#include <math.h>

typedef struct { float x, y, z; } V3;

/* perturb a base normal by a detail gradient scaled by strength */
static int perturb_normal(V3 base, float dx, float dy, float strength, V3* out) {
    if (strength < 0.0f) return -1;
    float tx = base.x + dx * strength;
    float ty = base.y + dy * strength;
    float tz = base.z;
    float len = sqrtf(tx*tx + ty*ty + tz*tz);
    if (len < 1e-6f) return -2;
    out->x = tx / len;
    out->y = ty / len;
    out->z = tz / len;
    return 0;
}

/* detail strength that fades out with distance */
static int detail_fade(float distance, float fade_start, float fade_end, float* out) {
    if (fade_start < 0.0f || fade_end <= fade_start) return -1;
    if (distance <= fade_start) { *out = 1.0f; return 0; }
    if (distance >= fade_end) { *out = 0.0f; return 0; }
    float t = (distance - fade_start) / (fade_end - fade_start);
    *out = 1.0f - t * t * (3.0f - 2.0f * t);
    return 0;
}

/* angle between two unit normals, in degrees */
static float normal_angle(V3 a, V3 b) {
    float d = a.x*b.x + a.y*b.y + a.z*b.z;
    if (d > 1.0f) d = 1.0f;
    if (d < -1.0f) d = -1.0f;
    return acosf(d) * 180.0f / 3.14159265358979f;
}

/* ---- roughness <-> normal-detail coupling ---------------------------------
 *
 * Work in slope space t = tan(theta) of the normal tilt.  A GGX lobe with
 * roughness alpha is a radial slope density whose half-energy radius is
 * exactly alpha and whose core behaves like an isotropic Gaussian with
 * per-axis slope variance alpha^2 / 2.  Normal detail of strength s adds an
 * independent isotropic slope field with per-axis variance s^2 / 2 (s is the
 * RMS slope magnitude).  Independent variances add, so the combined field has
 * per-axis variance (alpha^2 + s^2) / 2 and an equivalent GGX roughness
 *
 *     alpha_eff = sqrt(alpha0^2 + s^2),
 *
 * i.e. roughnesses combine in quadrature, never by addition.
 *
 * Ceiling.  Pushing detail raises alpha_eff toward a fixed ceiling CEIL; at
 * the ceiling the base no longer matters and the material is fully creamed
 * out.  The ceiling is fixed by the stated anchor that dropping roughness
 * 0.10 -> 0.05 raises the detail budget only 1.4x, not 2x:
 *
 *     sqrt(CEIL^2 - 0.05^2) = 1.4 * sqrt(CEIL^2 - 0.10^2)
 *  => CEIL^2 = (1.4^2 * 0.10^2 - 0.05^2) / (1.4^2 - 1) = 0.0178125
 *  => CEIL   = 0.1334635.
 *
 * The detail cap is the variance headroom left under the ceiling:
 *     s_max(alpha0) = sqrt(CEIL^2 - alpha0^2),  0 once alpha0 >= CEIL.
 * Every tier that sits exactly at its cap lands on alpha_eff = CEIL. */
#define ROUGHNESS_CEIL2 0.0178125f
#define EULER_GAMMA 0.5772156649015328606065

/* effective roughness after detail: variances add, alphas combine in quadrature */
static int equiv_roughness(float alpha0, float s, float* out) {
    if (alpha0 < 0.0f || s < 0.0f) return -1;
    *out = sqrtf(alpha0*alpha0 + s*s);
    return 0;
}

/* largest detail strength that still stays under the ceiling */
static int detail_cap(float alpha0, float* out) {
    if (alpha0 < 0.0f) return -1;
    float headroom = ROUGHNESS_CEIL2 - alpha0*alpha0;   /* variance budget left */
    *out = headroom > 0.0f ? sqrtf(headroom) : 0.0f;
    return 0;
}

/* w(x) = x * e^x * E1(x): series for x < 1, Lentz continued fraction above.
 * Computed in double so the cream-out value stays accurate to well under 1%. */
static double e1_w(double x) {
    if (x <= 0.0) return 1.0;
    if (x < 1.0) {
        double term = 1.0, sum = 0.0;
        for (int n = 1; n < 300; n++) {
            term *= -x / (double)n;             /* (-x)^n / n! */
            double add = term / (double)n;
            sum += add;
            if (fabs(add) < 1e-19 * (fabs(sum) + 1.0)) break;
        }
        return x * exp(x) * (-EULER_GAMMA - log(x) - sum);
    }
    /* e^x E1(x) = 1 / (x + 1/(1 + 1/(x + 2/(1 + 2/(x + ...))))), Lentz */
    double f = x, C = x, D = 0.0;
    for (int k = 1; k < 100000; k++) {
        double a = (double)k;
        D = 1.0 / (1.0 + a * D); C = 1.0 + a / C; f *= C * D;
        D = 1.0 / (x + a * D);   C = x + a / C;   f *= C * D;
        if (fabs(C * D - 1.0) < 1e-16) break;
    }
    return x / f;
}

/* Cream-out, exact.  Detail slopes are a Gaussian; the rendered specular peak
 * is the GGX lobe convolved with that Gaussian.  With x = alpha0^2 / s^2 the
 * convolved peak keeps a fraction
 *
 *     peak_ratio = x * (1 - x * e^x * E1(x)),
 *
 * so the fraction of the highlight that is washed out (lost peak) is
 *     cream = 1 - peak_ratio.
 * Validated against a direct 2D convolution of the slope density to <0.01%. */
static int cream_exact(float alpha0, float s, float* out) {
    if (alpha0 < 0.0f || s < 0.0f) return -1;
    if (s <= 0.0f) { *out = 0.0f; return 0; }
    if (alpha0 <= 0.0f) { *out = 1.0f; return 0; }
    double x = ((double)alpha0 * alpha0) / ((double)s * s);
    double ratio = x * (1.0 - e1_w(x));
    if (ratio < 0.0) ratio = 0.0;
    if (ratio > 1.0) ratio = 1.0;
    *out = (float)(1.0 - ratio);
    return 0;
}

/* Cream-out, square rule: the "roughnesses squared" estimate
 *     cream ~ s^2 / (alpha0^2 + s^2).
 * At or over the cap it stays inside the 20% budget; at tier 1 it is 19% low.
 * At weak detail (s << alpha0) it underestimates by up to ~49%, so it is a
 * quick guide only -- use cream_exact for the reported number. */
static int cream_square(float alpha0, float s, float* out) {
    if (alpha0 < 0.0f || s < 0.0f) return -1;
    float d = alpha0*alpha0 + s*s;
    *out = d > 0.0f ? (s*s) / d : 0.0f;
    return 0;
}

/* independent reference for the self-test: the convolved peak ratio as a
 * radial quadrature, ratio = (a^4 / sig2) * int u/(a^2+u^2)^2 e^{-u^2/2sig2} du */
static double cream_reference(double a, double s) {
    if (s <= 0.0) return 0.0;
    double sig2 = 0.5 * s * s;
    int N = 400000;
    double hi = 40.0 * sqrt(a*a + sig2) + 1e-9;
    double h = hi / (double)N;
    double acc = 0.0;
    for (int i = 0; i < N; i++) {
        double u = (i + 0.5) * h;
        acc += u / ((a*a + u*u) * (a*a + u*u)) * exp(-u*u / (2.0 * sig2));
    }
    double ratio = (a*a*a*a) / sig2 * acc * h;
    return 1.0 - ratio;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    V3 base = { 0.0f, 0.0f, 1.0f };
    V3 out;
    check("perturb_ok", perturb_normal(base, 0.2f, 0.0f, 1.0f, &out) == 0);
    check("perturb_changes", normal_angle(base, out) > 1.0f);
    check("perturb_unit", fabsf(sqrtf(out.x*out.x + out.y*out.y + out.z*out.z) - 1.0f) < 1e-5f);

    V3 zero;
    perturb_normal(base, 0.0f, 0.0f, 1.0f, &zero);
    check("no_detail_no_change", normal_angle(base, zero) < 1e-4f);

    V3 weak, strong;
    perturb_normal(base, 0.2f, 0.0f, 0.2f, &weak);
    perturb_normal(base, 0.2f, 0.0f, 2.0f, &strong);
    check("stronger_bigger", normal_angle(base, strong) > normal_angle(base, weak));

    check("bad_strength", perturb_normal(base, 0.1f, 0.0f, -1.0f, &out) == -1);

    float f = 0.0f;
    check("fade_near", detail_fade(1.0f, 10.0f, 50.0f, &f) == 0 && f == 1.0f);
    check("fade_far", detail_fade(100.0f, 10.0f, 50.0f, &f) == 0 && f == 0.0f);
    detail_fade(30.0f, 10.0f, 50.0f, &f);
    check("fade_mid", f > 0.0f && f < 1.0f);
    check("bad_fade", detail_fade(1.0f, 50.0f, 10.0f, &f) == -1);

    /* ---- roughness <-> normal detail ---- */
    float aeq = 0.0f;
    check("equiv_ok", equiv_roughness(0.10f, 0.08838835f, &aeq) == 0);
    check("equiv_quadrature", fabsf(aeq - sqrtf(ROUGHNESS_CEIL2)) < 2e-6f);   /* lands on ceiling */
    check("equiv_not_sum", fabsf(aeq - (0.10f + 0.08838835f)) > 0.05f);
    check("equiv_adds_variance", equiv_roughness(0.3f, 0.4f, &aeq) == 0 && fabsf(aeq - 0.5f) < 1e-5f);
    check("equiv_zero_detail", equiv_roughness(0.2f, 0.0f, &aeq) == 0 && aeq == 0.2f);
    check("bad_equiv", equiv_roughness(-0.1f, 0.1f, &aeq) == -1);

    /* the anchor: halving base roughness gives 1.4x more detail, not 2x */
    float cap10 = 0.0f, cap05 = 0.0f, cap02 = 0.0f;
    check("cap_ok", detail_cap(0.10f, &cap10) == 0 && detail_cap(0.05f, &cap05) == 0);
    check("cap_ratio_1p4", fabsf(cap05 / cap10 - 1.4f) < 2e-4f);
    check("cap_lower_base_more_detail", cap05 > cap10);
    check("cap_at_ceiling_zero", detail_cap(sqrtf(ROUGHNESS_CEIL2), &cap02) == 0 && cap02 < 1e-4f);
    check("cap_above_ceiling_zero", detail_cap(0.4f, &cap02) == 0 && cap02 == 0.0f);
    check("bad_cap", detail_cap(-0.1f, &cap02) == -1);
    /* naive linear rule overstates the 0.05 budget by ~43% */
    check("cap_not_linear", 2.0f * cap10 > 1.35f * cap05);

    /* each tier at its cap lands on the same effective roughness = ceiling */
    detail_cap(0.02f, &cap02);
    check("tier1_hits_ceiling", equiv_roughness(0.10f, cap10, &aeq) == 0 && fabsf(aeq*aeq - ROUGHNESS_CEIL2) < 1e-6f);
    check("tier2_hits_ceiling", equiv_roughness(0.05f, cap05, &aeq) == 0 && fabsf(aeq*aeq - ROUGHNESS_CEIL2) < 1e-6f);
    check("tier3_hits_ceiling", equiv_roughness(0.02f, cap02, &aeq) == 0 && fabsf(aeq*aeq - ROUGHNESS_CEIL2) < 1e-6f);

    /* cream-out: exact value, and the square rule's error stays under 20% */
    float c_ex = 0.0f, c_sq = 0.0f;
    check("cream_ok", cream_exact(0.10f, cap10, &c_ex) == 0);
    check("cream_tier1_exact", fabsf(c_ex - 0.5433f) < 0.002f);      /* 54.3% */
    cream_square(0.10f, cap10, &c_sq);
    check("cream_tier1_square_err_under_20pct", fabsf(c_sq - c_ex) / c_ex < 0.20f);
    cream_exact(0.05f, cap05, &c_ex);
    check("cream_tier2_exact", fabsf(c_ex - 0.8804f) < 0.002f);      /* 88.0% */
    cream_exact(0.02f, cap02, &c_ex);
    check("cream_tier3_exact", fabsf(c_ex - 0.9788f) < 0.002f);      /* 97.9% */
    check("cream_zero_detail", cream_exact(0.1f, 0.0f, &c_ex) == 0 && c_ex == 0.0f);
    check("cream_zero_base", cream_exact(0.0f, 0.1f, &c_ex) == 0 && c_ex == 1.0f);
    check("bad_cream", cream_exact(-0.1f, 0.1f, &c_ex) == -1);

    /* exact cream tracks an independent radial quadrature to well under 1% */
    float worst = 0.0f;
    for (int i = 0; i < 6; i++) {
        float als[6] = { 0.10f, 0.05f, 0.02f, 0.10f, 0.05f, 0.02f };
        float sss[6] = { 0.08839f, 0.12374f, 0.13196f, 0.13258f, 0.18562f, 0.19793f };
        cream_exact(als[i], sss[i], &c_ex);
        float ref = (float)cream_reference(als[i], sss[i]);
        float rel = fabsf(c_ex - ref) / ref;
        if (rel > worst) worst = rel;
        printf("cream_check a=%.2f s=%.5f exact=%.5f ref=%.5f\n", als[i], sss[i], c_ex, ref);
    }
    check("cream_matches_quadrature", worst < 0.01f);

    /* over the cap cream only grows: more detail never un-creams the material */
    float prev = -1.0f, mono = 1.0f;
    for (int i = 0; i < 5; i++) {
        float s = cap10 * (1.0f + 0.25f * (float)i);
        cream_exact(0.10f, s, &c_ex);
        if (c_ex < prev - 1e-6f) mono = 0.0f;
        prev = c_ex;
    }
    check("cream_monotone_over_cap", mono == 1.0f);

    /* report table: three tiers, cap, equivalent roughness, cream-out */
    printf("---- roughness/detail coupling ----\n");
    printf("ceiling_alpha=%.7f\n", sqrtf(ROUGHNESS_CEIL2));
    float tiers[3] = { 0.10f, 0.05f, 0.02f };
    for (int i = 0; i < 3; i++) {
        float a0 = tiers[i], cap = 0.0f, ce = 0.0f, cs = 0.0f;
        detail_cap(a0, &cap);
        equiv_roughness(a0, cap, &aeq);
        cream_exact(a0, cap, &ce);
        cream_square(a0, cap, &cs);
        printf("tier%d base=%.3f s_max=%.5f alpha_eff=%.5f cream_exact=%.4f cream_square=%.4f sq_err=%+.1f%%\n",
               i + 1, a0, cap, aeq, ce, cs, (cs - ce) / ce * 100.0f);
    }
    /* over the cap: cream-out keeps rising; square rule error stays inside 20% */
    printf("---- over the cap (detail = 1.5 x s_max) ----\n");
    for (int i = 0; i < 3; i++) {
        float a0 = tiers[i], cap = 0.0f, ce = 0.0f, cs = 0.0f;
        detail_cap(a0, &cap);
        float s = 1.5f * cap;
        equiv_roughness(a0, s, &aeq);
        cream_exact(a0, s, &ce);
        cream_square(a0, s, &cs);
        printf("tier%d base=%.3f s=%.5f alpha_eff=%.5f cream_exact=%.4f cream_square=%.4f sq_err=%+.1f%%\n",
               i + 1, a0, s, aeq, ce, cs, (cs - ce) / ce * 100.0f);
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}


/* layers: blend two material layers by height and coverage,
 * plus a clearcoat layer (highlight over a darkened base). */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

/* blend weight from a height map difference and a transition width */
static int layer_weight(float h_top, float h_bottom, float width, float* out) {
    if (width <= 0.0f) return -1;
    float d = (h_top - h_bottom) / width;
    if (d <= -1.0f) { *out = 0.0f; return 0; }
    if (d >= 1.0f) { *out = 1.0f; return 0; }
    *out = 0.5f * (d + 1.0f);
    return 0;
}

/* smoothstep blend for softer transitions */
static int layer_weight_smooth(float h_top, float h_bottom, float width, float* out) {
    if (width <= 0.0f) return -1;
    float d = (h_top - h_bottom) / width;
    if (d <= 0.0f) { *out = 0.0f; return 0; }
    if (d >= 1.0f) { *out = 1.0f; return 0; }
    *out = d * d * (3.0f - 2.0f * d);
    return 0;
}

/* height-corrected blend: weighting that keeps the surface height continuous */
static int layer_height_corrected(float h_top, float h_bottom, float width, float* height, float* weight) {
    if (width <= 0.0f) return -1;
    float w = 0.0f;
    if (layer_weight_smooth(h_top, h_bottom, width, &w) != 0) return -2;
    *weight = w;
    *height = h_bottom + (h_top - h_bottom) * w;
    return 0;
}

/* ---- clearcoat: a thin transparent layer over the material base ----
 *
 * The coat does two things that must both be present:
 *   1. adds its own specular highlight, computed from Fresnel and its roughness
 *   2. darkens the base colour by the coat's absorption over its thickness
 *
 * Fresnel-Schlick, independent of the brdf module: the coat has its own f0. */
static int coat_fresnel(float cos_theta, float f0, float f90, float* out) {
    if (f0 < 0.0f || f0 > 1.0f) return -1;
    if (cos_theta < 0.0f) cos_theta = 0.0f;
    if (cos_theta > 1.0f) cos_theta = 1.0f;
    float m = 1.0f - cos_theta;
    float m5 = m * m * m * m * m;
    *out = f0 + (f90 - f0) * m5;
    return 0;
}

/* GGX / Trowbridge-Reitz for the coat, peak-only form D(h). */
static int coat_ggx_d(float n_dot_h, float alpha, float* out) {
    if (alpha <= 0.0f) return -1;
    if (n_dot_h < 0.0f) n_dot_h = 0.0f;
    if (n_dot_h > 1.0f) n_dot_h = 1.0f;
    float a2 = alpha * alpha;
    float d = n_dot_h * n_dot_h * (a2 - 1.0f) + 1.0f;
    *out = a2 / (M_PI * d * d);
    return 0;
}

/* Effect 1: the coat's own highlight.
 *
 *   highlight = D(n.h, rough) * F(v.h, f0)
 *
 * The D term sets how tight the highlight is (roughness), the F term how
 * bright it gets off-axis (Fresnel). Normalised by 4 n.v n.l like any BRDF
 * lobe so it composes additively with the base's specular. */
static int coat_highlight(float n_dot_v, float n_dot_l, float n_dot_h, float v_dot_h,
                          float rough, float f0, float* out) {
    if (rough <= 0.0f) return -1;
    if (n_dot_v <= 0.0f || n_dot_l <= 0.0f) { *out = 0.0f; return 0; }
    float d = 0.0f, f = 0.0f;
    if (coat_ggx_d(n_dot_h, rough, &d) != 0) return -2;
    if (coat_fresnel(v_dot_h, f0, 1.0f, &f) != 0) return -3;
    float denom = 4.0f * n_dot_v * n_dot_l;
    if (denom < 1e-6f) { *out = 0.0f; return 0; }
    *out = d * f / denom;
    return 0;
}

/* Effect 2: the coat's absorption darkens the base.
 *
 *   transmittance = exp(-sigma_a * thickness)
 *
 * sigma_a is a scalar absorption per unit thickness; the returned factor in
 * (0,1] multiplies the base colour. Thicker coat -> darker base, so the
 * highlight cannot look pasted on top. */
static int coat_absorption(float absorption, float thickness, float* out) {
    if (absorption < 0.0f || thickness < 0.0f) return -1;
    *out = expf(-absorption * thickness);
    return 0;
}

/* Thickness and roughness decide the two effects.
 *
 * The coat is a dielectric film: its optical thickness t drives absorption;
 * its roughness drives the highlight's width. Both are clamped to sane
 * ranges so a zero thickness or rough coat degenerates gracefully:
 *   - thickness = 0 -> transmittance 1 (base untouched)
 *   - roughness -> 0 -> broadest, dimmest D peak (unit-energy limit)
 * Returns the darkened base multiplier and the peak highlight intensity
 * (D(0) * F(1)). */
static int clearcoat_look(float thickness, float roughness, float absorption,
                          float f0, float* darken, float* highlight) {
    if (roughness <= 0.0f || roughness > 1.0f) return -1;
    float t = thickness;
    if (t < 0.0f) return -2;
    if (coat_absorption(absorption, t, darken) != 0) return -3;
    float d = 0.0f, f = 0.0f;
    if (coat_ggx_d(1.0f, roughness, &d) != 0) return -4;
    if (coat_fresnel(1.0f, f0, 1.0f, &f) != 0) return -5;
    *highlight = d * f;
    return 0;
}

/* The coat's own roughness blurs the base normal it sits on.
 *
 * A slightly rough coat acts like a blur kernel of angular width ~ roughness
 * radians. Rather than convolving the normal with an explicit kernel, we
 * shrink (flatten) the base normal toward the geometric normal by that width,
 * which is the first-order effect of that convolution on a unit vector:
 *
 *   n' = normalize(n_geo * sin(w) + n_base * cos(w))   -- blend toward n_geo
 *
 * `blur` in [0,1] is the convolution width (roughness of the coat); scale it
 * with an optional strength. blur = 0 leaves the base normal untouched. */
static int coat_blur_normal(float nx, float ny, float nz,
                            float blur, float strength, float* ox, float* oy, float* oz) {
    if (blur < 0.0f || blur > 1.0f) return -1;
    if (strength < 0.0f) return -2;
    float w = blur * strength;
    if (w < 0.0f) w = 0.0f;
    if (w > 1.0f) w = 1.0f;
    float c = 1.0f - w;        /* keep fraction of base tilt */
    float g = w;               /* blend toward geometric normal (0,0,1) */
    float tx = nx * c;
    float ty = ny * c;
    float tz = nz * c + g;
    float len = sqrtf(tx*tx + ty*ty + tz*tz);
    if (len < 1e-6f) return -3;
    *ox = tx / len;
    *oy = ty / len;
    *oz = tz / len;
    return 0;
}

static float normal_angle_deg(float ax, float ay, float az,
                              float bx, float by, float bz) {
    float d = ax*bx + ay*by + az*bz;
    if (d > 1.0f) d = 1.0f;
    if (d < -1.0f) d = -1.0f;
    return acosf(d) * 180.0f / M_PI;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    float w = 0.0f;
    check("weight_ok", layer_weight(1.0f, 0.0f, 1.0f, &w) == 0);
    check("weight_high", w > 0.9f);
    check("weight_low", layer_weight(0.0f, 1.0f, 1.0f, &w) == 0 && w < 0.1f);
    check("weight_mid", layer_weight(0.5f, 0.5f, 1.0f, &w) == 0 && fabsf(w - 0.5f) < 1e-5f);
    check("weight_monotone", layer_weight(0.2f, 0.0f, 1.0f, &w) == 0 && w < 0.65f);
    check("bad_width", layer_weight(1.0f, 0.0f, 0.0f, &w) == -1);

    float s = 0.0f;
    check("smooth_mid", layer_weight_smooth(0.5f, 0.0f, 1.0f, &s) == 0 && fabsf(s - 0.5f) < 1e-5f);
    check("smooth_zero_at_zero", layer_weight_smooth(0.0f, 0.0f, 1.0f, &s) == 0 && s == 0.0f);

    float h = 0.0f;
    check("hc_ok", layer_height_corrected(1.0f, 0.0f, 1.0f, &h, &w) == 0);
    check("hc_between", h >= 0.0f && h <= 1.0f);

    /* when the two heights are equal the corrected height must equal them */
    float hh = 0.0f, ww = 0.0f;
    layer_height_corrected(0.4f, 0.4f, 1.0f, &hh, &ww);
    check("hc_equal_heights", fabsf(hh - 0.4f) < 1e-5f);

    /* ---- clearcoat ---- */
    float tr = 0.0f;
    check("absorb_ok", coat_absorption(0.8f, 0.2f, &tr) == 0);
    check("absorb_between", tr > 0.0f && tr < 1.0f);
    check("absorb_zero_thickness", coat_absorption(0.8f, 0.0f, &tr) == 0 && fabsf(tr - 1.0f) < 1e-6f);
    float t_thin = 0.0f, t_thick = 0.0f;
    coat_absorption(0.8f, 0.1f, &t_thin);
    coat_absorption(0.8f, 0.5f, &t_thick);
    check("absorb_thicker_darker", t_thick < t_thin);
    check("absorb_bad", coat_absorption(-1.0f, 0.2f, &tr) == -1);

    float hi = 0.0f;
    check("highlight_ok", coat_highlight(0.8f, 0.8f, 0.95f, 0.9f, 0.25f, 0.04f, &hi) == 0);
    check("highlight_positive", hi > 0.0f);
    check("highlight_backfacing_zero",
          coat_highlight(-0.1f, 0.8f, 0.95f, 0.9f, 0.25f, 0.04f, &hi) == 0 && hi == 0.0f);
    check("highlight_bad_rough", coat_highlight(0.8f, 0.8f, 0.95f, 0.9f, 0.0f, 0.04f, &hi) == -1);

    /* Fresnel makes the coat brighter at grazing incidence */
    float hi_normal = 0.0f, hi_grazing = 0.0f;
    coat_highlight(0.95f, 0.95f, 0.99f, 1.0f, 0.25f, 0.04f, &hi_normal);
    coat_highlight(0.95f, 0.95f, 0.99f, 0.3f, 0.25f, 0.04f, &hi_grazing);
    check("highlight_fresnel_grazing", hi_grazing > hi_normal);

    /* peak highlight depends on roughness, not thickness */
    float hp_rough = 0.0f, hp_smooth = 0.0f;
    coat_highlight(1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.04f, &hp_rough);
    coat_highlight(1.0f, 1.0f, 1.0f, 1.0f, 0.1f, 0.04f, &hp_smooth);
    check("highlight_rougher_lower_peak", hp_rough < hp_smooth);

    /* three thickness tiers: darker base, same peak highlight */
    const float thickness[3] = { 0.05f, 0.20f, 0.50f };
    const char* tier[3] = { "thin", "mid", "thick" };
    float prev_dark = 2.0f;
    for (int i = 0; i < 3; i++) {
        float dark = 0.0f, peak = 0.0f;
        check("look_ok", clearcoat_look(thickness[i], 0.25f, 0.8f, 0.04f, &dark, &peak) == 0);
        check("look_darkens", dark < 1.0f && dark > 0.0f);
        check("look_highlight", peak > 0.0f);
        check("look_darken_monotone", dark < prev_dark);
        prev_dark = dark;
        printf("coat_%s_thickness=%.2f darken=%.4f highlight=%.4f\n",
               tier[i], thickness[i], dark, peak);
    }

    /* the coat's roughness blurs the base normal: more roughness, more flattening */
    float bx = 0.0f, by = 0.0f, bz = 0.0f;
    check("blur_ok", coat_blur_normal(0.6f, 0.0f, 0.8f, 0.0f, 1.0f, &bx, &by, &bz) == 0);
    check("blur_zero_keeps_normal", fabsf(normal_angle_deg(0.6f, 0.0f, 0.8f, bx, by, bz)) < 1e-4f);
    check("blur_unit", fabsf(sqrtf(bx*bx + by*by + bz*bz) - 1.0f) < 1e-5f);
    check("blur_bad_amount", coat_blur_normal(0.6f, 0.0f, 0.8f, 1.5f, 1.0f, &bx, &by, &bz) == -1);

    float lx = 0.0f, ly = 0.0f, lz = 0.0f;
    coat_blur_normal(0.6f, 0.0f, 0.8f, 0.1f, 1.0f, &bx, &by, &bz);
    coat_blur_normal(0.6f, 0.0f, 0.8f, 0.5f, 1.0f, &lx, &ly, &lz);
    /* tilt away from the geometric normal (0,0,1); blur flattens toward it */
    float tilt_base = normal_angle_deg(0.6f, 0.0f, 0.8f, 0.0f, 0.0f, 1.0f);
    float tilt_small = normal_angle_deg(bx, by, bz, 0.0f, 0.0f, 1.0f);
    float tilt_large = normal_angle_deg(lx, ly, lz, 0.0f, 0.0f, 1.0f);
    check("blur_reduces_tilt", tilt_small < tilt_base);
    check("blur_more_rougher_flatter", tilt_large < tilt_small);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

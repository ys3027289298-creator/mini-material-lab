
/* layers: blend two material layers by height and coverage. */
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

/* corrected surface height: the explicit weighted sum of the two layer
   heights. this continuous height is the real blended surface and is what
   downstream occlusion must consume -- never a raw per-layer height. */
static int blend_height_weighted(float h_top, float h_bottom, float w, float* out) {
    if (w < 0.0f || w > 1.0f) return -1;
    *out = (1.0f - w) * h_bottom + w * h_top;
    return 0;
}

/* height-corrected blend: weighting that keeps the surface height continuous */
static int layer_height_corrected(float h_top, float h_bottom, float width, float* height, float* weight) {
    if (width <= 0.0f) return -1;
    float w = 0.0f;
    if (layer_weight_smooth(h_top, h_bottom, width, &w) != 0) return -2;
    *weight = w;
    return blend_height_weighted(h_top, h_bottom, w, height);
}

/* abrupt normal angle (degrees) across a transition: a height step dh spread
   over horizontal width width is a ramp of slope dh/width, so the surface --
   and its normal -- tilt by arctan(dh/width). a zero-width transition is a
   vertical cliff: 90 degrees. */
static float ramp_angle_deg(float dh, float width) {
    if (width <= 0.0f) return 90.0f;
    return atanf(fabsf(dh) / width) * 180.0f / M_PI;
}

/* minimum transition width that keeps the abrupt angle at or below
   angle_max_deg: W_min = |dh| / tan(angle_max). */
static int min_transition_width(float dh, float angle_max_deg, float* out) {
    if (angle_max_deg <= 0.0f || angle_max_deg >= 90.0f) return -1;
    float t = tanf(angle_max_deg * M_PI / 180.0f);
    *out = fabsf(dh) / t;
    return 0;
}

/* relative error of the small-angle estimate theta ~= dh/W (radians) against
   the exact arctan: e = tan(theta)/theta - 1 */
static float linear_angle_error(float angle_deg) {
    float rad = angle_deg * M_PI / 180.0f;
    return tanf(rad) / rad - 1.0f;
}

/* horizon-style ambient occlusion on a 1D heightfield built from the corrected
   heights. the steepest upward neighbor slope defines a horizon angle alpha,
   and the open-to-sky factor is cos(alpha) = 1/sqrt(1+smax^2), in (0,1].
   horizontal distance is counted in texels, heights in the same units. */
static int heightfield_ao(const float* h, int n, int i, int radius, float* ao) {
    if (!h || n <= 0 || i < 0 || i >= n || radius <= 0) return -1;
    float smax = 0.0f;
    for (int j = i - radius; j <= i + radius; ++j) {
        if (j < 0 || j >= n || j == i) continue;
        float up = h[j] - h[i];
        if (up > 0.0f) {
            float s = up / (float)(j > i ? j - i : i - j);
            if (s > smax) smax = s;
        }
    }
    *ao = 1.0f / sqrtf(1.0f + smax * smax);
    return 0;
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

    /* weighted-sum corrected height: endpoints, midpoint, bad weight */
    float bh = 0.0f;
    check("blend_w_ok", blend_height_weighted(1.0f, 0.0f, 0.25f, &bh) == 0);
    check("blend_w_value", fabsf(bh - 0.25f) < 1e-6f);
    check("blend_w_bottom", blend_height_weighted(1.0f, 0.0f, 0.0f, &bh) == 0 && bh == 0.0f);
    check("blend_w_top", blend_height_weighted(1.0f, 0.0f, 1.0f, &bh) == 0 && bh == 1.0f);
    check("blend_w_bad", blend_height_weighted(1.0f, 0.0f, 1.5f, &bh) == -1);

    float h = 0.0f;
    check("hc_ok", layer_height_corrected(1.0f, 0.0f, 1.0f, &h, &w) == 0);
    check("hc_between", h >= 0.0f && h <= 1.0f);

    /* when the two heights are equal the corrected height must equal them */
    float hh = 0.0f, ww = 0.0f;
    layer_height_corrected(0.4f, 0.4f, 1.0f, &hh, &ww);
    check("hc_equal_heights", fabsf(hh - 0.4f) < 1e-5f);

    /* abrupt angle geometry: cliff at zero width, flat at zero step */
    check("ramp_cliff", ramp_angle_deg(1.0f, 0.0f) == 90.0f);
    check("ramp_flat", ramp_angle_deg(0.0f, 1.0f) == 0.0f);
    check("ramp_45deg", fabsf(ramp_angle_deg(1.0f, 1.0f) - 45.0f) < 1e-4f);
    check("min_width_bad_angle", min_transition_width(1.0f, 0.0f, &h) == -1);
    float w_half = 0.0f, w_full = 0.0f;
    min_transition_width(0.5f, 30.0f, &w_half);
    min_transition_width(1.0f, 30.0f, &w_full);
    check("min_width_monotone", w_full > w_half);

    /* find the angle where the small-angle estimate is exactly 20% high.
       e(theta) = tan(theta)/theta - 1 is monotone, so bisect it. */
    float lo = 5.0f, hi = 60.0f;
    for (int k = 0; k < 60; ++k) {
        float mid = 0.5f * (lo + hi);
        if (linear_angle_error(mid) < 0.20f) lo = mid; else hi = mid;
    }
    float boundary = 0.5f * (lo + hi);
    printf("linear_20pct_boundary_deg=%.3f\n", (double)boundary);
    check("boundary_near_40", boundary > 38.0f && boundary < 42.0f);
    /* the 30-degree engineering threshold stays comfortably inside 20% */
    printf("linear_error_at_30deg=%.4f\n", (double)linear_angle_error(30.0f));
    check("threshold_within_20pct", linear_angle_error(30.0f) <= 0.20f);

    /* three height-difference tiers: minimum width and the resulting abrupt
       angle. at W_min the exact angle equals the 30-degree threshold for every
       tier; only the width scales with the height difference. */
    const float angle_max = 30.0f;
    const float tiers[3] = { 0.1f, 0.5f, 1.0f };
    printf("dh      W_min     theta_exact  theta_linear  rel_error\n");
    for (int t = 0; t < 3; ++t) {
        float dh = tiers[t], wmin = 0.0f;
        min_transition_width(dh, angle_max, &wmin);
        float exact = ramp_angle_deg(dh, wmin);
        float est_rad = dh / wmin;                    /* small-angle estimate */
        float est_deg = est_rad * 180.0f / M_PI;
        float err = (est_deg - exact) / exact;
        printf("%.2f  %9.5f  %9.4f  %11.4f  %.4f\n",
               (double)dh, (double)wmin, (double)exact, (double)est_deg, (double)err);
        check("tier_angle_at_threshold", fabsf(exact - angle_max) < 1e-3f);
        check("tier_error_within_20pct", err <= 0.20f);
    }

    /* smoothstep peaks 1.5x steeper than a linear ramp (w'(d) max = 1.5),
       so its conservative width is 1.5 times the linear W_min. build a fine
       smoothstep ramp and verify the measured steepest angle holds. */
    {
        const int N = 20000;
        float dh = 1.0f, wmin = 0.0f;
        min_transition_width(dh, angle_max, &wmin);
        float wc = 1.5f * wmin;
        float prev = 0.0f, max_slope = 0.0f;
        for (int k = 0; k <= N; ++k) {
            float d = (float)k / (float)N;
            float sw = d * d * (3.0f - 2.0f * d);
            float cur = 0.0f;
            blend_height_weighted(dh, 0.0f, sw, &cur);
            if (k > 0) {
                float slope = (cur - prev) / (wc / (float)N);
                if (slope > max_slope) max_slope = slope;
            }
            prev = cur;
        }
        float peak_angle = atanf(max_slope) * 180.0f / M_PI;
        printf("smoothstep_peak_angle_deg=%.4f\n", (double)peak_angle);
        check("smoothstep_width_holds", peak_angle <= angle_max + 0.05f);
    }

    /* occlusion must consume the corrected height. an uncorrected zero-width
       step is a cliff: the sample below the seam sees a 100% upward slope and
       gets spurious heavy occlusion. the corrected ramp spreads the same step
       over several texels and stays open. */
    {
        const int n = 10, radius = 4, seam = 3;
        float cliff[10] = { 0, 0, 0, 0, 1, 1, 1, 1, 1, 1 };
        float ramped[10];
        for (int k = 0; k < n; ++k) {
            if (k <= seam) ramped[k] = 0.0f;
            else {
                float ww2 = (float)(k - seam) / 4.0f;
                if (ww2 > 1.0f) ww2 = 1.0f;
                blend_height_weighted(1.0f, 0.0f, ww2, &ramped[k]);
            }
        }
        float ao_cliff = 0.0f, ao_ramped = 0.0f;
        heightfield_ao(cliff, n, seam, radius, &ao_cliff);
        heightfield_ao(ramped, n, seam, radius, &ao_ramped);
        printf("ao_cliff=%.4f ao_corrected=%.4f\n",
               (double)ao_cliff, (double)ao_ramped);
        check("ao_cliff_heavy", fabsf(ao_cliff - 1.0f / sqrtf(2.0f)) < 1e-5f);
        check("ao_corrected_open", ao_ramped > ao_cliff);
        check("ao_bad_input", heightfield_ao(NULL, n, seam, radius, &h) == -1);
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

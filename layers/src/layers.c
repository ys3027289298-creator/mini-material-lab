
/* layers: blend two material layers by height and coverage. */
#include <stdio.h>
#include <math.h>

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

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

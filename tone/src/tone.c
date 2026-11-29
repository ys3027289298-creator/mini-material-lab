
/* tone: exposure-driven per-channel clamp, hue shift, saturation ceiling,
 * and the quantization-safe mid-band for material luminance.
 *
 * Model: linear channel x_c, exposure k (k = 2^EV), display range [0, L].
 * Hard-clamp tone map: y_c = min(L, k x_c).
 * Per-channel compression (absolute): D_c = max(0, k x_c - L).
 * Per-channel compression (relative):  d_c = max(0, 1 - L / (k x_c)).
 */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

static const float L_MAX = 1.0f;   /* normalized display range L */

/* hard-clamp tone map for one channel; returns absolute compression D_c */
static float tone_channel(float x, float k, float* out) {
    float lin = k * x;
    if (lin > L_MAX) {
        *out = L_MAX;
        return lin - L_MAX;
    }
    *out = lin;
    return 0.0f;
}

/* HSV-style hue angle in degrees for an rgb triple in [0, L] */
static float hue_deg(float r, float g, float b) {
    float mx = fmaxf(r, fmaxf(g, b));
    float mn = fminf(r, fminf(g, b));
    float d = mx - mn;
    if (d <= 1e-7f) return 0.0f;
    float h;
    if (mx == r)      h = fmodf((g - b) / d, 6.0f);
    else if (mx == g) h = (b - r) / d + 2.0f;
    else              h = (r - g) / d + 4.0f;
    h *= 60.0f;
    return h < 0.0f ? h + 360.0f : h;
}

/* HSV-style saturation (max-min)/max */
static float hsv_sat(float r, float g, float b) {
    float mx = fmaxf(r, fmaxf(g, b));
    float mn = fminf(r, fminf(g, b));
    return mx <= 1e-7f ? 0.0f : (mx - mn) / mx;
}

/*
 * Saturation ceiling for a material of mean luma Y.
 * Channel spread is symmetric: M = Y(1+s), m = Y(1-s).
 * Bright end (no channel clips at operating exposure k0): k0 M <= L.
 * Dark end (min channel keeps n code steps above black): m >= n * step.
 * step = L / (2^b - 1) for a b-bit display.
 */
static float sat_ceiling(float Y, float k0, int b, int n) {
    float step = L_MAX / ((float)((1 << b) - 1));
    float bright = L_MAX / (k0 * Y) - 1.0f;   /* s <= L/(k0 Y) - 1 */
    float dark   = 1.0f - n * step / Y;       /* s <= 1 - n step / Y */
    float s = 1.0f;
    if (bright < s) s = bright;
    if (dark < s) s = dark;
    return s < 0.0f ? 0.0f : s;
}

/*
 * Quantization-safe mid-band for material luma, given channel ratio
 * r = M/m = (1+s)/(1-s), exposure k0, bit depth b, n dark code steps.
 * Y_low  = n step (1+r)/2,  Y_high = (L/k0)(1+1/r)/2.
 */
static void luma_band(float s, float k0, int b, int n,
                      float* y_low, float* y_high) {
    float step = L_MAX / ((float)((1 << b) - 1));
    float r = (1.0f + s) / (1.0f - s);
    *y_low  = n * step * (1.0f + r) * 0.5f;
    *y_high = (L_MAX / k0) * (1.0f + 1.0f / r) * 0.5f;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    /* ---- basic clamp behavior ---- */
    float y = 0.0f, dc;
    dc = tone_channel(0.5f, 1.0f, &y);
    check("no_compression_below_clip", dc == 0.0f && fabsf(y - 0.5f) < 1e-6f);
    dc = tone_channel(0.6f, 2.0f, &y);   /* linear 1.2 -> 1.0 */
    check("compression_amount", fabsf(dc - 0.2f) < 1e-6f && y == L_MAX);
    check("compression_zero_at_black", tone_channel(0.0f, 4.0f, &y) == 0.0f);

    /* ---- hue is preserved by uniform scale, destroyed by asymmetric clamp ---- */
    float h0 = hue_deg(0.6f, 0.36f, 0.12f);
    float h_scaled = hue_deg(0.3f, 0.18f, 0.06f);
    check("hue_invariant_under_scale", fabsf(h0 - h_scaled) < 1e-4f && fabsf(h0 - 30.0f) < 1e-4f);

    /* ---- saturation ceiling falls as luma rises ---- */
    float c0 = sat_ceiling(0.3f, 1.0f, 8, 2);
    float c1 = sat_ceiling(0.6f, 1.0f, 8, 2);
    float c2 = sat_ceiling(0.9f, 1.0f, 8, 2);
    check("ceiling_monotone_with_luma", c0 > c1 && c1 > c2);
    check("ceiling_zero_past_display", sat_ceiling(1.2f, 1.0f, 8, 2) == 0.0f);

    /* ---- dark end of the mid-band lifts as bit depth drops ---- */
    float lo6, hi6, lo10, hi10;
    luma_band(0.8f, 1.0f, 6, 2, &lo6, &hi6);
    luma_band(0.8f, 1.0f, 10, 2, &lo10, &hi10);
    check("lowbit_lifts_dark_end", lo6 > lo10 && fabsf(hi6 - hi10) < 1e-5f);

    printf("\n== table 1: saturation ceiling vs luma (k0=1, L=1, 8-bit, n=2) ==\n");
    const float luma_levels[3] = {0.3f, 0.6f, 0.9f};
    for (int i = 0; i < 3; i++) {
        float Y = luma_levels[i];
        printf("Y=%.2f s_max=%.3f\n", Y, sat_ceiling(Y, 1.0f, 8, 2));
    }

    printf("\n== table 2: hue shift of orange (0.60,0.36,0.12), hue0=30 deg ==\n");
    const float expos[3] = {1.0f, 2.0f, 4.0f};
    for (int i = 0; i < 3; i++) {
        float k = expos[i];
        float rgb[3] = {0.6f, 0.36f, 0.12f};
        float out[3], delta[3];
        for (int c = 0; c < 3; c++) {
            delta[c] = tone_channel(rgb[c], k, &out[c]);
        }
        float h = hue_deg(out[0], out[1], out[2]);
        printf("k=%g EV=%+d: D=(%.2f,%.2f,%.2f) rgb=(%.2f,%.2f,%.2f) "
               "hue=%.1f shift=%+.1f deg sat=%.3f\n",
               k, (int)lroundf(log2f(k)),
               delta[0], delta[1], delta[2],
               out[0], out[1], out[2], h, h - h0,
               hsv_sat(out[0], out[1], out[2]));
    }

    printf("\n== table 3: quantization-safe luma band (k0=1, L=1, n=2 steps) ==\n");
    const int bits[3] = {6, 8, 10};
    for (int i = 0; i < 3; i++) {
        int b = bits[i];
        float step = L_MAX / (float)((1 << b) - 1);
        float lo_n, hi_n, lo_s, hi_s;
        luma_band(0.0f, 1.0f, b, 2, &lo_n, &hi_n);   /* neutral */
        luma_band(0.8f, 1.0f, b, 2, &lo_s, &hi_s);   /* saturated s=0.8 */
        printf("%2d-bit step=%.6f neutral:[%.4f,%.4f] W=%.4f "
               "s=0.8:[%.4f,%.4f] W=%.4f ratio=%.1f\n",
               b, step, lo_n, hi_n, hi_n - lo_n,
               lo_s, hi_s, hi_s - lo_s, hi_s / lo_s);
    }

    printf("\nall_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

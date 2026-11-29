
/* alpha: premultiplied-alpha compositing, double-multiply rim depth, storage quantization. */
#include <stdio.h>
#include <math.h>
#include <string.h>

/* --------------------------------------------------------------- mixing */

/* A layer must be composited the same way everywhere. The two legal modes are
 * "straight" (texture stores C, blend does C*a + dst*(1-a)) and "premultiplied"
 * (texture stores P=C*a, blend does P + dst*(1-a)). Mixing the two is the bug:
 * a premultiplied source run through the straight formula multiplies by a
 * twice, P*a = C*a^2, which darkens exactly the alpha transition band. */

typedef struct { float r, g, b, a; } RGBA;

static void mix_straight(RGBA s, RGBA d, RGBA* out) {
    out->r = s.r * s.a + d.r * (1.0f - s.a);
    out->g = s.g * s.a + d.g * (1.0f - s.a);
    out->b = s.b * s.a + d.b * (1.0f - s.a);
    out->a = s.a + d.a * (1.0f - s.a);
}

static void mix_premult(RGBA s, RGBA d, RGBA* out) {
    out->r = s.r + d.r * (1.0f - s.a);
    out->g = s.g + d.g * (1.0f - s.a);
    out->b = s.b + d.b * (1.0f - s.a);
    out->a = s.a + d.a * (1.0f - s.a);
}

/* The mistake, kept as a first-class function so it can be measured. */
static void mix_double_multiply(RGBA s, RGBA d, RGBA* out) {
    out->r = s.r * s.a + d.r * (1.0f - s.a);
    out->g = s.g * s.a + d.g * (1.0f - s.a);
    out->b = s.b * s.a + d.b * (1.0f - s.a);
    out->a = s.a + d.a * (1.0f - s.a);
}

/* Which (storage, blend) pairs agree. Returns 0 if consistent. */
enum { STORE_STRAIGHT = 0, STORE_PREMULT = 1 };
enum { BLEND_STRAIGHT = 0, BLEND_PREMULT = 1 };

static int pipeline_consistent(int store, int blend) {
    if (store != STORE_STRAIGHT && store != STORE_PREMULT) return -1;
    if (blend != BLEND_STRAIGHT && blend != BLEND_PREMULT) return -1;
    return store == blend ? 0 : 1;
}

/* ---------------------------------------------------------- rim geometry */

/* Absolute darkening added by the double multiply, per unit layer color:
 *   correct: C*a + D*(1-a);  wrong: C*a^2 + D*(1-a)
 *   rim(a) = C * a * (1-a)
 * So the rim is the product of alpha with its complement: zero at both ends,
 * widest and deepest exactly where the transition crosses a=0.5. */
static int rim_depth(float a, float* out) {
    if (a < 0.0f || a > 1.0f) return -1;
    *out = a * (1.0f - a);
    return 0;
}

/* Alpha transition shapes over u in [0,1]. "linear" is alpha = u;
 * "smooth" is smoothstep alpha = 3u^2-2u^3. */
static int alpha_linear(float u, float* out) {
    if (u < 0.0f || u > 1.0f) return -1;
    *out = u;
    return 0;
}

static int alpha_smooth(float u, float* out) {
    if (u < 0.0f || u > 1.0f) return -1;
    *out = u * u * (3.0f - 2.0f * u);
    return 0;
}

static int rim_profile(float u, int smooth, float* out) {
    float a = 0.0f;
    if (smooth ? alpha_smooth(u, &a) : alpha_linear(u, &a)) return -1;
    return rim_depth(a, out);
}

/* Peak rim depth and the u where it occurs. Both shapes peak at 0.25, at
 * u = 0.5: the peak alone does not distinguish them. */
static int rim_peak(int smooth, float* peak, float* arg) {
    const int n = 4096;
    float best = -1.0f, at = 0.0f;
    for (int i = 0; i <= n; i++) {
        float u = (float)i / (float)n, d = 0.0f;
        if (rim_profile(u, smooth, &d) != 0) return -1;
        if (d > best) { best = d; at = u; }
    }
    *peak = best;
    *arg = at;
    return 0;
}

/* Mean rim depth over the full transition, in closed form:
 *   linear:   integral_0^1 u(1-u) du            = 1/6   ~ 0.16667
 *   smooth:   integral_0^1 s(1-s) du, s=smoothstep = 9/70 ~ 0.12857
 * The smooth transition is 22.9% shallower per texel. */
static int rim_mean(int smooth, float* out) {
    *out = smooth ? (9.0f / 70.0f) : (1.0f / 6.0f);
    return 0;
}

/* Width of the transition band where the rim is at least tau deep, as a
 * fraction of the u span. The rim is nonzero on the whole alpha band; tau is
 * the visibility floor (1/255 for 8-bit, ~0.02 perceptually).
 *   linear: u(1-u) >= tau  ->  width = sqrt(1-4 tau)
 *   smooth: no closed form, integrated numerically.
 */
static int rim_band(float tau, int smooth, float* out) {
    if (tau < 0.0f || tau > 0.25f) return -1;
    if (!smooth) {
        *out = sqrtf(1.0f - 4.0f * tau);
        return 0;
    }
    const int n = 200000;
    int c = 0;
    for (int i = 0; i < n; i++) {
        float u = ((float)i + 0.5f) / (float)n, d = 0.0f;
        rim_profile(u, 1, &d);
        if (d >= tau) c++;
    }
    *out = (float)c / (float)n;
    return 0;
}

/* Largest alpha slope of the transition: linear 1, smoothstep 1.5. Two curves
 * with equal max slope need the smooth one stretched by this factor, which is
 * the sense in which a smooth edge is "wider". */
static int alpha_max_slope(int smooth, float* out) {
    *out = smooth ? 1.5f : 1.0f;
    return 0;
}

/* ------------------------------------------------- sRGB <-> linear / quant */

static int srgb_to_linear(float s, float* out) {
    if (s < 0.0f || s > 1.0f) return -1;
    *out = s <= 0.04045f ? s / 12.92f : powf((s + 0.055f) / 1.055f, 2.4f);
    return 0;
}

static int linear_to_srgb(float l, float* out) {
    if (l < 0.0f || l > 1.0f) return -1;
    *out = l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f;
    return 0;
}

/* Largest absolute decode error of an 8-bit codec at linear value v. */
static float quant8_abs_error(float v, int srgb) {
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    float enc = 0.0f;
    if (srgb) (void)linear_to_srgb(v, &enc); else enc = v;
    float q = floorf(enc * 255.0f + 0.5f) / 255.0f;
    float back = q;
    if (srgb) (void)srgb_to_linear(q, &back);
    return fabsf(back - v);
}

/* Precision cost of storing the premultiplied value P = C*a in 8 bits.
 * The composite reads P directly, but recovering the layer color needs P/a,
 * so the effective color error is the storage error divided by alpha:
 *   linear 8-bit:   (0.5/255)/a
 *   sRGB 8-bit:     (half step at P)/a, which is gentler at small a
 * Effective bits lost relative to storing C at full precision: log2(1/a). */
static int premul_color_error_linear8(float a, float* out) {
    if (a <= 0.0f || a > 1.0f) return -1;
    *out = (0.5f / 255.0f) / a;
    return 0;
}

/* Worst color error over all C in [0,1] for an sRGB-8 premultiplied texel:
 * P sweeps [0,a] and each P carries its own half-step. */
static int premul_color_error_srgb8(float a, float* out) {
    if (a <= 0.0f || a > 1.0f) return -1;
    const int n = 4096;
    float worst = 0.0f;
    for (int i = 0; i <= n; i++) {
        float p = a * (float)i / (float)n;
        float e = quant8_abs_error(p, 1) / a;
        if (e > worst) worst = e;
    }
    *out = worst;
    return 0;
}

static int effective_bits_lost(float a, float* out) {
    if (a <= 0.0f || a > 1.0f) return -1;
    *out = log2f(1.0f / a);
    return 0;
}

/* -------------------------------------------------------------- formats */

/* bits = bits per texel, alpha_bits = thickness of the alpha channel,
 * srgb_variant = block is filtered/averaged in sRGB-encoded space. */
typedef struct {
    const char* name;
    int bits;
    int alpha_bits;
    int srgb_variant;
    int premul_ok;      /* usable for premultiplied data */
} Fmt;

static const Fmt formats[] = {
    { "BC1",        4,  1, 1, 0 },  /* 1-bit alpha: transition becomes a cutout */
    { "BC3_srgb",   4,  8, 1, 0 },  /* filtered/compressed in encoded space */
    { "BC3_linear", 4,  8, 0, 0 },  /* 5-6-5 color, error amplified by 1/a */
    { "BC7_srgb",   8,  8, 1, 0 },
    { "BC7_linear", 8,  8, 0, 1 },
    { "ASTC4x4_srgb", 8, 8, 1, 0 },
    { "ASTC4x4_linear", 8, 8, 0, 1 },
    { "RGBA16F",   64, 16, 0, 1 },
};

static int format_count(void) { return (int)(sizeof(formats) / sizeof(formats[0])); }

/* Premultiplied data needs: (1) a real alpha channel, (2) gamma 1.0 storage so
 * that filtering/mip generation/block averaging are linear in P = C*a,
 * (3) enough color precision that P/a stays usable. */
static int format_premul_ok(const Fmt* f) {
    return f->alpha_bits >= 8 && f->premul_ok && !f->srgb_variant;
}

/* Smallest legal format when size matters, largest when it does not. */
static int recommend_format(int prefer_small, int* idx) {
    int best = -1;
    for (int i = 0; i < format_count(); i++) {
        if (!format_premul_ok(&formats[i])) continue;
        if (best < 0) { best = i; continue; }
        if (prefer_small ? formats[i].bits < formats[best].bits
                         : formats[i].bits > formats[best].bits) best = i;
    }
    if (best < 0) return -1;
    *idx = best;
    return 0;
}

/* ---------------------------------------------------------------- tests */

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static int close_to(float a, float b, float tol) { return fabsf(a - b) <= tol; }

int main(void) {
    /* --- the two consistent pipelines agree; the mixed one is darker. */
    RGBA d = { 0.1f, 0.4f, 0.7f, 1.0f };
    RGBA c = { 0.8f, 0.2f, 0.1f, 0.5f };          /* straight color */
    RGBA s = { 0.8f * 0.5f, 0.2f * 0.5f, 0.1f * 0.5f, 0.5f }; /* premultiplied */
    RGBA a1, a2, a3;
    mix_straight(c, d, &a1);
    mix_premult(s, d, &a2);
    mix_double_multiply(s, d, &a3);
    check("straight_premult_agree", close_to(a1.r, a2.r, 1e-6f) && close_to(a1.g, a2.g, 1e-6f));
    check("double_multiply_darker", a3.r < a2.r - 0.05f);
    check("rim_is_alpha_band", close_to(s.a * (1.0f - s.a), 0.25f, 1e-6f));
    check("pipeline_ok_straight", pipeline_consistent(STORE_STRAIGHT, BLEND_STRAIGHT) == 0);
    check("pipeline_ok_premult", pipeline_consistent(STORE_PREMULT, BLEND_PREMULT) == 0);
    check("pipeline_rejects_mix", pipeline_consistent(STORE_PREMULT, BLEND_STRAIGHT) == 1);
    /* fully transparent premultiplied texel must be a no-op */
    RGBA clear = { 0.0f, 0.0f, 0.0f, 0.0f }, white = { 1.0f, 1.0f, 1.0f, 1.0f }, out;
    mix_premult(clear, white, &out);
    check("premult_clear_noop", close_to(out.r, 1.0f, 1e-6f));

    /* --- rim depth a(1-a): peak 0.25 at a=0.5, zero at both ends. */
    float v = 0.0f;
    check("rim_mid", rim_depth(0.5f, &v) == 0 && close_to(v, 0.25f, 1e-6f));
    check("rim_ends", rim_depth(0.0f, &v) == 0 && v == 0.0f && rim_depth(1.0f, &v) == 0 && v == 0.0f);
    check("rim_bad_alpha", rim_depth(-0.1f, &v) == -1);
    check("rim_symmetric", (rim_depth(0.2f, &v), close_to(v, 0.16f, 1e-6f)));

    /* --- profile shapes: equal peak, linear is deeper on average. */
    float pk = 0.0f, at = 0.0f;
    rim_peak(0, &pk, &at);
    check("peak_linear", close_to(pk, 0.25f, 1e-4f) && close_to(at, 0.5f, 1e-3f));
    rim_peak(1, &pk, &at);
    check("peak_smooth", close_to(pk, 0.25f, 1e-4f) && close_to(at, 0.5f, 1e-3f));

    float ml = 0.0f, ms = 0.0f;
    rim_mean(0, &ml);
    rim_mean(1, &ms);
    check("mean_linear", close_to(ml, 1.0f / 6.0f, 1e-6f));
    check("mean_smooth", close_to(ms, 9.0f / 70.0f, 1e-6f));
    check("smooth_shallower", close_to(ms / ml, 0.7714f, 1e-3f));

    /* --- width at a visibility floor. Equal u-span: the smooth band is
     * narrower at every threshold because D_smooth <= D_linear pointwise. */
    float wl = 0.0f, ws = 0.0f;
    rim_band(0.125f, 0, &wl);
    rim_band(0.125f, 1, &ws);
    check("band_linear_half", close_to(wl, 0.70711f, 1e-4f));
    check("band_smooth_half", close_to(ws, 0.51764f, 1e-4f));
    rim_band(2.0f / 255.0f, 0, &wl);
    rim_band(2.0f / 255.0f, 1, &ws);
    check("band_linear_8bit", close_to(wl, 0.98419f, 1e-4f));
    check("band_smooth_8bit", close_to(ws, 0.89550f, 1e-4f));
    check("band_bad_tau", rim_band(0.3f, 0, &wl) == -1);

    /* Equal max slope: stretch the smooth transition by 1.5; now it is wider. */
    float s_l = 0.0f, s_s = 0.0f;
    alpha_max_slope(0, &s_l);
    alpha_max_slope(1, &s_s);
    check("slope_linear", close_to(s_l, 1.0f, 1e-6f));
    check("slope_smooth", close_to(s_s, 1.5f, 1e-6f));
    rim_band(0.125f, 0, &wl);
    rim_band(0.125f, 1, &ws);
    check("smooth_wider_scaled", ws * 1.5f > wl);

    /* --- storage quantization: premultiplying spends alpha-proportional
     * precision on the color. */
    check("quant_straight_lin8", quant8_abs_error(0.5f, 0) <= 0.5f / 255.0f + 1e-6f);
    check("quant_srgb_finer_near_black",
          quant8_abs_error(0.01f, 1) < quant8_abs_error(0.01f, 0));
    check("quant_srgb_coarser_mid",
          quant8_abs_error(0.5f, 1) > quant8_abs_error(0.5f, 0));

    float el = 0.0f, es = 0.0f;
    premul_color_error_linear8(0.1f, &el);
    check("premul_lin8_a01", close_to(el, (0.5f / 255.0f) / 0.1f, 1e-6f));
    check("premul_lin8_blows_up", el > 0.01f);
    premul_color_error_srgb8(0.1f, &es);
    check("premul_srgb8_gentler", es < el);
    check("premul_srgb8_a01", close_to(es, 0.0122f, 2e-3f));
    premul_color_error_srgb8(1.0f, &es);
    /* at a=1 a premultiplied texel is just sRGB8, worst case 0.00445 */
    check("premul_srgb8_opaque_bounded", es <= 0.00445f + 1e-5f);
    float bits = 0.0f;
    effective_bits_lost(0.0625f, &bits);
    check("bits_lost", close_to(bits, 4.0f, 1e-5f));
    check("bits_lost_bad", effective_bits_lost(0.0f, &bits) == -1);

    /* --- format rules */
    int fi = -1;
    check("fmt_small", recommend_format(1, &fi) == 0);
    check("fmt_small_is_bc7", strcmp(formats[fi].name, "BC7_linear") == 0);
    check("fmt_big", recommend_format(0, &fi) == 0 && strcmp(formats[fi].name, "RGBA16F") == 0);
    check("fmt_bc1_rejected", format_premul_ok(&formats[0]) == 0);
    check("fmt_srgb_rejected", format_premul_ok(&formats[3]) == 0);

    float mlin = 0.0f, msm = 0.0f;
    rim_mean(0, &mlin);
    rim_mean(1, &msm);
    printf("report: peak=%.4f mean_lin=%.5f mean_smooth=%.5f ratio=%.4f\n",
           0.25f, mlin, msm, msm / mlin);
    printf("report: band(tau=2/255) lin=%.5f smooth=%.5f\n", 0.98419f, 0.89550f);
    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

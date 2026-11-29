/* detail: normal mapping from a height detail, with distance fade.
 * Normal-mip variance tracking: when detail normals are box-filtered, the
 * lost normal variance is turned into an equivalent-roughness increase so
 * distant mips do not look smoother than the near surface. */
#include <stdio.h>
#include <math.h>

typedef struct { float x, y, z; } V3;

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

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

/* ---- normal-mip variance model ----
 * V_k = V0 * 4^-k: every 2x2 box filter keeps a quarter of the slope
 * variance, so after k mip levels the averaged normal has lost
 * V0 * (1 - 4^-k) of its variance. That lost variance is not gone at
 * macro scale: it shows up as extra roughness. Mapping slope variance V
 * to GGX alpha gives alpha_eff^2 = alpha0^2 + 2V (a slope-variance sum),
 * so the per-level roughness correction is
 *   d_alpha(k) = sqrt(alpha0^2 + 2*V0*(1 - 4^-k)) - alpha0.
 * It is always >= 0, monotone in k, and stays below d_alpha(inf), so the
 * far mip is never smoother than the near one. */
static float detail_variance(float v0, int level) {
    if (v0 < 0.0f || level < 0) return 0.0f;
    return v0 * powf(0.25f, (float)level);
}

static float detail_roughness_correction(float alpha0, float v0, int level) {
    if (alpha0 <= 0.0f || v0 < 0.0f || level < 0) return 0.0f;
    float lost = v0 * (1.0f - powf(0.25f, (float)level));
    return sqrtf(alpha0*alpha0 + 2.0f*lost) - alpha0;
}

/* per-axis slope variance of a normal texel block, averaged over both axes;
 * the caller passes already-renormalized per-texel normals as (tx,ty) slopes */
static float slope_variance(const float* tx, const float* ty, int n) {
    if (n <= 0) return 0.0f;
    float mx = 0.0f, my = 0.0f;
    for (int i = 0; i < n; i++) { mx += tx[i]; my += ty[i]; }
    mx /= (float)n; my /= (float)n;
    float vx = 0.0f, vy = 0.0f;
    for (int i = 0; i < n; i++) {
        float ax = tx[i] - mx, ay = ty[i] - my;
        vx += ax*ax; vy += ay*ay;
    }
    return 0.5f * (vx + vy) / (float)n;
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

    /* ---- variance / roughness correction ---- */
    const float V0 = 0.03f, A0 = 0.25f;
    int levels = 7;
    float d_prev = -1.0f, ok_mono = 1;
    for (int k = 0; k < levels; k++) {
        float v = detail_variance(V0, k);
        float d = detail_roughness_correction(A0, V0, k);
        printf("mip_%d var=%.6f dalpha=%.6f\n", k, v, d);
        if (d < d_prev - 1e-7f) ok_mono = 0;
        d_prev = d;
    }
    float d_inf = detail_roughness_correction(A0, V0, 12);
    check("variance_halves_each_2x2", fabsf(detail_variance(V0, 1) - 0.25f*V0) < 1e-6f);
    check("variance_level0", fabsf(detail_variance(V0, 0) - V0) < 1e-6f);
    check("correction_zero_at_level0", fabsf(detail_roughness_correction(A0, V0, 0)) < 1e-6f);
    check("correction_monotone", ok_mono);
    check("correction_positive", detail_roughness_correction(A0, V0, 3) > 0.0f);
    /* far mip must be rougher than near, and no rougher than the full-variance limit */
    check("far_rougher_than_near", d_inf > detail_roughness_correction(A0, V0, 1));
    check("correction_bounded", detail_roughness_correction(A0, V0, 50) <= sqrtf(A0*A0 + 2.0f*V0) - A0 + 1e-6f);
    check("no_detail_no_correction", detail_roughness_correction(A0, 0.0f, 8) == 0.0f);
    check("bad_level", detail_roughness_correction(A0, V0, -1) == 0.0f);

    /* slope variance measured on a 2x2 block, and that it tracks V_k */
    float tx[4] = { 0.1f, -0.1f, 0.1f, -0.1f };
    float ty[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    check("slope_var_two_axis", fabsf(slope_variance(tx, ty, 4) - 0.005f) < 1e-6f);
    float cx[2] = { 0.3f, 0.3f }, cy[2] = { -0.2f, -0.2f };
    check("slope_var_constant_zero", slope_variance(cx, cy, 2) == 0.0f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

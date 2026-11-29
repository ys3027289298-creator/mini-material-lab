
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

/* --- anisotropic texel coverage and the filter limit ---
 *
 * Per-axis texel coverage at uv scale s is  c = c0 * s,  where c0 is the
 * coverage at scale 1 (texels * pixel uv footprint). A box filter resolves
 * the detail only while each axis covers at most two texels, so the limit
 * is on the larger axis:
 *     max(cu, cv) <= C,  C = 2,
 * not on their average. With ratio r = s_large / s_small the smaller axis
 * covers c_small = 2*cbar/(1+r), so the ratio budget at a fixed average
 * coverage cbar is  r <= C / (2*cbar - C)  (unbounded for cbar <= C/2).
 */
#define DETAIL_TEXEL_CAP  2.0f

/* texel coverage of one axis: c0 is coverage at scale 1 */
static int texel_coverage(float c0, float scale, float* out) {
    if (c0 <= 0.0f || scale <= 0.0f) return -1;
    *out = c0 * scale;
    return 0;
}

/* largest large/small scale ratio with max(cu, cv) <= C at average cbar;
 * *cap = 0 when no ratio can alias (cbar <= C/2) */
static int aniso_ratio_cap(float cbar, float* cap) {
    if (cbar <= 0.0f) return -1;
    float room = 2.0f * cbar - DETAIL_TEXEL_CAP;
    *cap = room <= 0.0f ? 0.0f : DETAIL_TEXEL_CAP / room;
    return 0;
}

/* share of configurations the average test passes but the max test fails,
 * with cbar uniform on (0, C] and r uniform on [1, r_max]:
 *     p = 1/2 - ln(r_max) / (2 (r_max - 1)) */
static int avg_test_miss_rate(float r_max, float* out) {
    if (r_max < 1.0f) return -1;
    if (r_max == 1.0f) { *out = 0.5f; return 0; }
    *out = 0.5f - logf(r_max) / (2.0f * (r_max - 1.0f));
    return 0;
}

/* angle between two unit normals, in degrees */
static float normal_angle(V3 a, V3 b) {
    float d = a.x*b.x + a.y*b.y + a.z*b.z;
    if (d > 1.0f) d = 1.0f;
    if (d < -1.0f) d = -1.0f;
    return acosf(d) * 180.0f / 3.14159265358979f;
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

    /* 768 texel map over a 1024 px surface: c0 = 0.75, scales 2 and 3 */
    float cu = 0.0f, cv = 0.0f;
    check("cover_ok", texel_coverage(0.75f, 2.0f, &cu) == 0 &&
                      texel_coverage(0.75f, 3.0f, &cv) == 0);
    check("cover_aniso", fabsf(cu - 1.5f) < 1e-5f && fabsf(cv - 2.25f) < 1e-5f);
    check("cover_scales", texel_coverage(0.75f, 4.0f, &cu) == 0 && cu > 1.5f);
    check("bad_cover", texel_coverage(0.0f, 2.0f, &cu) == -1 ||
                       texel_coverage(0.75f, 0.0f, &cu) == -1);

    /* max of the two axes crosses first: 2.25 > 2 while the average 1.875 is not */
    float cbar = 0.5f * (1.5f + 2.25f);
    check("max_axis_aliases", 2.25f > DETAIL_TEXEL_CAP && cbar < DETAIL_TEXEL_CAP);

    /* ratio budget at that average coverage is 2 / (2*1.875 - 2) = 8/7 */
    float cap = 0.0f;
    check("ratio_cap_ok", aniso_ratio_cap(1.875f, &cap) == 0);
    check("ratio_cap_value", fabsf(cap - 8.0f / 7.0f) < 1e-5f);
    check("ratio_cap_loose_avg", aniso_ratio_cap(0.9f, &cap) == 0 && cap == 0.0f);
    check("ratio_cap_at_cap", aniso_ratio_cap(2.0f, &cap) == 0 && fabsf(cap - 1.0f) < 1e-6f);
    check("ratio_cap_monotone", aniso_ratio_cap(1.5f, &cap) == 0 && fabsf(cap - 2.0f) < 1e-5f);
    check("bad_ratio_cap", aniso_ratio_cap(0.0f, &cap) == -1);

    float p = 0.0f;
    check("miss_ok", avg_test_miss_rate(4.0f, &p) == 0);
    check("miss_r4", fabsf(p - 0.268951f) < 1e-4f);
    avg_test_miss_rate(8.0f, &p);
    check("miss_r8", fabsf(p - 0.351468f) < 1e-4f);
    check("miss_monotone", p > 0.268951f);
    avg_test_miss_rate(1.0f, &p);
    check("miss_isotropic", fabsf(p - 0.5f) < 1e-6f);
    check("bad_miss", avg_test_miss_rate(0.5f, &p) == -1);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

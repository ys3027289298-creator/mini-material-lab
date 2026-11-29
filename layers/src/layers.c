
/* layers: blend two material layers by height and coverage. */
#include <stdio.h>
#include <math.h>

/* ---- multi-layer normal blending ---------------------------------------- */
/* A unit normal's tangent-plane offset is o = (n.x, n.y), |o| = sin(tilt).
 * The unit disk |o| <= 1 is exactly the hemisphere, so |o| = 1 is the horizon.
 *
 * additive: o = o1 + o2, then n = (o, sqrt(1 - |o|^2)).  The offset leaves the
 *   unit disk when |o| > 1, where no z exists, so the result is clamped onto
 *   the horizon and the whole failing band shades as one flat ring.
 *   Co-azimuthal worst case: |o| = 2r, so it fails for r > 1/2.
 *
 * rotation: keep one normal, rotate it in the tangent plane by the other's
 *   tilt.  Rotations compose to tilt1 + tilt2, so it fails past 90 degrees.
 *   Symmetric worst case: 2*asin(r) > 90 deg, so it fails for r > sin(45).
 *
 * The additive limit is the earlier one (1/2 < sin 45), so an offset budget
 * that is safe for both methods is r <= 1/2.
 */
#define PI_F 3.14159265358979f

typedef struct { float x, y, z; } V3;

static float offset_len(V3 n) { return sqrtf(n.x * n.x + n.y * n.y); }

static int unit_ok(V3 n) {
    float l2 = n.x * n.x + n.y * n.y + n.z * n.z;
    return fabsf(l2 - 1.0f) < 1e-4f;
}

/* 0 = ok, 1 = offset left the hemisphere (out clamped to the horizon),
 * -1 = bad input */
static int blend_additive(V3 a, V3 b, V3* out) {
    if (!unit_ok(a) || !unit_ok(b)) return -1;
    float ox = a.x + b.x;
    float oy = a.y + b.y;
    float m = sqrtf(ox * ox + oy * oy);
    if (m > 1.0f) {
        out->x = ox / m;
        out->y = oy / m;
        out->z = 0.0f;
        return 1;
    }
    out->x = ox;
    out->y = oy;
    out->z = sqrtf(1.0f - m * m);
    return 0;
}

/* 0 = ok, 1 = total rotation passed 90 degrees (out is the over-rotated
 * normal, z < 0), -1 = bad input */
static int blend_rotate(V3 base, V3 other, V3* out) {
    if (!unit_ok(base) || !unit_ok(other)) return -1;
    float r = offset_len(other);
    if (r < 1e-6f) { *out = base; return 0; }          /* nothing to rotate by */
    float ang = asinf(r > 1.0f ? 1.0f : r);
    /* azimuth of the other layer's offset, projected into base's tangent plane */
    float dx = other.x / r, dy = other.y / r;
    float d_dot = base.x * dx + base.y * dy;
    float tx = dx - base.x * d_dot;
    float ty = dy - base.y * d_dot;
    float tz = -base.z * d_dot;
    float tl = sqrtf(tx * tx + ty * ty + tz * tz);
    if (tl < 1e-6f) { *out = base; return 0; }
    tx /= tl; ty /= tl; tz /= tl;
    float cs = cosf(ang), sn = sinf(ang);
    out->x = base.x * cs + tx * sn;
    out->y = base.y * cs + ty * sn;
    out->z = base.z * cs + tz * sn;
    return out->z < 0.0f ? 1 : 0;
}

/* per-layer offset at which each method first fails, worst case */
static float additive_fail_radius(void) { return 0.5f; }
static float rotate_fail_radius(void) { return sinf(PI_F / 4.0f); }

/* tightest offset both methods can share: the additive criterion, it fails first */
static float offset_budget(void) {
    float a = additive_fail_radius();
    float b = rotate_fail_radius();
    return a < b ? a : b;
}

/* angular width, over relative azimuth, of the band the additive method clamps
 * onto the horizon when both layers carry offset r:
 *   |o1 + o2| = 2r cos(phi/2) > 1  <=>  |phi| < 2 acos(1/(2r)).
 * zero for r <= 1/2. */
static float additive_flat_width_deg(float r) {
    if (r <= 0.5f) return 0.0f;
    if (r > 1.0f) r = 1.0f;
    return 4.0f * acosf(1.0f / (2.0f * r)) * (180.0f / PI_F);
}

static V3 tilted(float r) {
    V3 v = { r, 0.0f, sqrtf(1.0f - r * r) };
    return v;
}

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

    /* ---- multi-layer normal blending ---- */
    float ra = additive_fail_radius();
    float rr = rotate_fail_radius();
    float rb = offset_budget();

    /* additive survives one hair below its limit, fails one hair above */
    V3 a1 = tilted(ra - 0.001f), a2 = tilted(ra - 0.001f), ao;
    check("additive_ok_below_limit", blend_additive(a1, a2, &ao) == 0 && unit_ok(ao));
    V3 a3 = tilted(0.5f), a4 = tilted(0.501f), ao2;
    check("additive_fails_above_limit", blend_additive(a3, a4, &ao2) == 1);
    check("additive_flat_horizon", fabsf(ao2.z) < 1e-5f);      /* clamped, z = 0 */

    /* rotation survives just below its limit, over-rotates just above */
    V3 b1 = tilted(rr - 0.001f), bo;
    check("rotate_ok_below_limit", blend_rotate(b1, b1, &bo) == 0 && bo.z > 0.0f && unit_ok(bo));
    V3 b2 = tilted(rr + 0.001f), bo2;
    check("rotate_fails_above_limit", blend_rotate(b2, b2, &bo2) == 1 && bo2.z < 0.0f);

    /* the earlier failure is the additive one, so it sets the budget */
    check("additive_fails_first", ra < rr);
    check("budget_is_additive", fabsf(rb - ra) < 1e-6f);

    /* at the budget the additive method is only borderline: no flat band */
    check("additive_no_flat_at_budget", additive_flat_width_deg(rb) == 0.0f);
    /* tuned at the rotation limit instead, additive leaves a flat band */
    check("additive_flat_past_budget", additive_flat_width_deg(rr) > 30.0f);
    /* aligned offsets are the additive worst case: |o| = 2r > 1 clamps to z = 0 */
    V3 c1 = tilted(0.6f), co;
    check("aligned_flat", blend_additive(c1, c1, &co) == 1 && fabsf(co.z) < 1e-5f);
    /* exactly opposed offsets cancel, so the additive method handles them */
    V3 c2 = tilted(-0.6f), co2;
    check("opposed_cancel", blend_additive(c1, c2, &co2) == 0 &&
          fabsf(co2.z - 1.0f) < 1e-5f);

    /* common case well inside the budget: methods nearly agree */
    V3 s1 = tilted(0.1f), o1, o2;
    blend_additive(s1, s1, &o1);
    blend_rotate(s1, s1, &o2);
    check("small_offsets_agree", fabsf(o1.x - o2.x) < 5e-3f && fabsf(o1.z - o2.z) < 5e-3f);

    printf("additive_fail=%.6f rotate_fail=%.6f budget=%.6f\n", ra, rr, rb);
    printf("flat_width_at_rotate_limit_deg=%.2f\n", additive_flat_width_deg(rr));

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

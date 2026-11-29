
/* tspace: tangent-space handedness and anisotropic stretch direction checks.
 *
 * A tangent frame (T, B, N) is right-handed when cross(T, B) points along N.
 * Building B = cross(T, N) instead of cross(N, T) yields a left-handed frame.
 * Mixing a normal map authored for one convention with a shader that assumes
 * the other reverses the sign of every tangent-space +Y gradient: the whole
 * bump direction flips, not just one channel (a green-channel flip only
 * mirrors Y). The same flip also mirrors the anisotropic stretch axis across
 * T, so the highlight stretches the wrong way; bump inversion and stretch
 * inversion then stack into a mirrored-looking material.
 *
 * Criterion: h = dot(cross(T, B), N).
 *   h > 0 -> right-handed, h < 0 -> left-handed, h == 0 -> degenerate.
 * |h| = sin(angle(T, B)); a value well below 1 means the frame is skewed,
 * which is reported separately so a small |h| is not confused with a
 * "half flipped" frame.
 *
 * Stretch: the anisotropy axis is projected onto T and B as
 *   a = dot(S, T), b = dot(S, B), theta = atan2(b, a).
 * A handedness mismatch replaces B by -B, i.e. mirrors the axis across T.
 * The reversal angle is then
 *   delta = 2 * |theta|            (0 at T, 180 deg at B),
 * because dot(S, S') = cos(2*theta).
 *
 * Combined visibility: the bump inversion (fraction b_inv) and the stretch
 * inversion (fraction s_inv = delta/pi weighted by anisotropy strength) are
 * two independent perceptual cues, so their union is
 *   visible = 1 - (1 - b_inv) * (1 - s_inv), clamped to [0, 1].
 * Both are zero on a right-handed frame.
 */
#include <stdio.h>
#include <math.h>

#define TSPACE_PI 3.14159265358979f

typedef struct { float x, y, z; } V3;

static V3 v3(float x, float y, float z) { V3 r = { x, y, z }; return r; }
static V3 vadd(V3 a, V3 b) { return v3(a.x+b.x, a.y+b.y, a.z+b.z); }
static V3 vsub(V3 a, V3 b) { return v3(a.x-b.x, a.y-b.y, a.z-b.z); }
static V3 vscale(V3 a, float s) { return v3(a.x*s, a.y*s, a.z*s); }
static float vdot(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static V3 vcross(V3 a, V3 b) {
    return v3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
static float vlen(V3 a) { return sqrtf(vdot(a, a)); }
static int vnorm(V3 a, V3* out) {
    float l = vlen(a);
    if (l < 1e-6f) return -1;
    *out = vscale(a, 1.0f / l);
    return 0;
}
static float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

typedef struct {
    float det;            /* h = dot(cross(T, B), N) */
    int handed;           /* +1 right, -1 left, 0 degenerate */
    float skew_deg;       /* angle(T, B) - 90, degrees */
    float stretch_proj;   /* a = dot(normalize(S), T): projection on the tangent axis */
    float stretch_angle;  /* theta = atan2(b, a), degrees, signed */
    float reversal_deg;   /* delta = 2|theta|, degrees: stretch flip caused by a handedness mismatch */
    float bump_visible;   /* fraction of bump inversion contributed by handedness */
    float visible;        /* combined bump + stretch inversion visibility, [0, 1] */
} frame_report;

/* Report a tangent frame and the anisotropy stretch direction.
 * t, b, n:    frame axes, need not be unit, t must not be parallel to n.
 * stretch:    world-space anisotropy axis, can be any nonzero vector not
 *             perpendicular to the tangent plane.
 * bump:       bump strength in [0, 1] (0 disables the bump cue).
 * fix_handed: if nonzero, rebuild B = cross(N, T) first, as a caller would
 *             when standardizing on the right-handed convention.
 * Returns 0 on success, negative on invalid input.
 */
static int frame_check(V3 t, V3 b, V3 n, V3 stretch, float bump, int fix_handed,
                       frame_report* out) {
    V3 T, N, B;
    if (vnorm(t, &T) != 0) return -1;
    if (vnorm(n, &N) != 0) return -1;
    if (fabsf(vdot(T, N)) > 0.999f) return -2;   /* tangent parallel to normal */
    if (fix_handed) {
        B = vcross(N, T);
    } else if (vnorm(b, &B) != 0) {
        return -1;
    }

    out->det = vdot(vcross(T, B), N);
    out->handed = out->det > 1e-6f ? 1 : (out->det < -1e-6f ? -1 : 0);

    {
        float c = clampf(vdot(T, B), -1.0f, 1.0f);
        out->skew_deg = acosf(c) * 180.0f / TSPACE_PI - 90.0f;
    }

    /* stretch axis projected into the tangent plane, expressed in (T, B) */
    V3 s = vsub(stretch, vscale(N, vdot(stretch, N)));
    V3 S;
    if (vnorm(s, &S) != 0) return -3;            /* stretch perpendicular to the plane */
    float a = vdot(S, T);
    float bb = vdot(S, B);
    out->stretch_proj = a;
    out->stretch_angle = atan2f(bb, a) * 180.0f / TSPACE_PI;

    /* A handedness mismatch mirrors the axis across T: theta -> -theta. */
    float mismatch = out->handed < 0 ? 1.0f : 0.0f;
    out->reversal_deg = mismatch * 2.0f * fabsf(out->stretch_angle);

    float b_inv = mismatch * clampf(bump, 0.0f, 1.0f);
    float s_inv = mismatch * clampf(fabsf(out->stretch_angle) / 90.0f, 0.0f, 1.0f)
                           * clampf(vlen(stretch), 0.0f, 1.0f);
    out->bump_visible = b_inv;
    out->visible = clampf(1.0f - (1.0f - b_inv) * (1.0f - s_inv), 0.0f, 1.0f);
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    V3 T = v3(1, 0, 0), N = v3(0, 0, 1), zero = v3(0, 0, 0);
    V3 B_rh = vcross(N, T);   /* (0, 1, 0) */
    V3 B_lh = vcross(T, N);   /* (0,-1,0) */
    frame_report r;

    /* right-handed frame: det = +1, no errors reported */
    check("rh_ok", frame_check(T, B_rh, N, T, 1.0f, 0, &r) == 0);
    check("rh_det_positive", r.det > 0.999f);
    check("rh_handed", r.handed == 1);
    check("rh_no_reversal", r.reversal_deg == 0.0f);
    check("rh_invisible", r.visible == 0.0f);

    /* left-handed frame: det = -1 */
    check("lh_ok", frame_check(T, B_lh, N, T, 1.0f, 0, &r) == 0);
    check("lh_det_negative", r.det < -0.999f);
    check("lh_handed", r.handed == -1);

    /* stretch along T: handedness flip does not reverse it (delta = 0),
     * but the bump inversion is still visible. */
    check("lh_T_proj", fabsf(r.stretch_proj - 1.0f) < 1e-5f);
    check("lh_T_reversal_zero", r.reversal_deg == 0.0f);
    check("lh_T_bump_visible", fabsf(r.bump_visible - 1.0f) < 1e-5f);
    check("lh_T_visible", fabsf(r.visible - 1.0f) < 1e-5f);

    /* stretch at 45 degrees: reversal angle = 90, projections = 1/sqrt(2) */
    V3 s45 = v3(1, 1, 0);
    frame_check(T, B_rh, N, s45, 1.0f, 0, &r);
    check("rh45_proj", fabsf(r.stretch_proj - 0.70710678f) < 1e-4f);
    check("rh45_angle", fabsf(r.stretch_angle - 45.0f) < 1e-3f);

    frame_report lh45;
    frame_check(T, B_lh, N, s45, 1.0f, 0, &lh45);
    check("lh45_angle_negative", fabsf(lh45.stretch_angle + 45.0f) < 1e-3f);
    check("lh45_reversal_90", fabsf(lh45.reversal_deg - 90.0f) < 1e-3f);
    /* bump and half-strength stretch cue stack: 1 - 0 = 1 -> clamp */
    check("lh45_visible", lh45.visible > 0.99f);

    /* stretch along B: full 180 degree reversal */
    frame_report lhB;
    frame_check(T, B_lh, N, v3(0, 1, 0), 0.0f, 0, &lhB);
    check("lhB_reversal_180", fabsf(lhB.reversal_deg - 180.0f) < 1e-3f);
    /* bump disabled, so visibility is pure stretch inversion */
    check("lhB_bump_off", lhB.bump_visible == 0.0f);
    check("lhB_visible_stretch", lhB.visible > 0.99f);

    /* fixing handedness rebuilds a right-handed B and clears both errors */
    frame_report fixed;
    check("fix_ok", frame_check(T, B_lh, N, s45, 1.0f, 1, &fixed) == 0);
    check("fix_det_positive", fixed.det > 0.999f);
    check("fix_visible", fixed.visible == 0.0f);
    check("fix_reversal_zero", fixed.reversal_deg == 0.0f);

    /* skewed frame: B rotated 30 deg away from orthogonal (angle(T, B) = 120).
     * det = sin(120) = 0.866; still right-handed, skew reported as +30. */
    V3 B_tilt;
    vnorm(vadd(vcross(N, T), vscale(T, -0.57735027f)), &B_tilt);
    frame_check(T, B_tilt, N, T, 1.0f, 0, &r);
    check("skew_det_sin", fabsf(r.det - 0.86602540f) < 1e-4f);
    check("skew_deg_30", fabsf(r.skew_deg - 30.0f) < 1e-3f);
    check("skew_right", r.handed == 1);

    /* dot product accuracy: compare against an independently rotated frame.
     * Rotating T, B, N about Z keeps handedness; det must stay +1 within 20%. */
    {
        float ang = 37.0f * TSPACE_PI / 180.0f;
        V3 R = v3(cosf(ang), sinf(ang), 0);
        V3 Tr = v3(R.x, R.y, 0);
        V3 Br = vcross(N, Tr);
        frame_report rr;
        frame_check(Tr, Br, N, Tr, 1.0f, 0, &rr);
        check("rot_det_accuracy", fabsf(rr.det - 1.0f) <= 0.2f);
        check("rot_right", rr.handed == 1);
    }

    /* degenerate inputs */
    check("parallel_bad", frame_check(T, B_rh, T, T, 1.0f, 0, &r) == -2);
    check("zero_tangent_bad", frame_check(zero, B_rh, N, T, 1.0f, 0, &r) == -1);
    check("zero_normal_bad", frame_check(T, B_rh, zero, T, 1.0f, 0, &r) == -1);
    check("stretch_perp_bad", frame_check(T, B_rh, N, N, 1.0f, 0, &r) == -3);
    check("stretch_zero_bad", frame_check(T, B_rh, N, zero, 1.0f, 0, &r) == -3);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

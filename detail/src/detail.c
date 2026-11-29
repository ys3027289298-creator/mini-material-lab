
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

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

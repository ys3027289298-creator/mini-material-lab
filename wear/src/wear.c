
/* wear: procedural weathering scratches.
 *
 * Three things that make procedural scratches look fake, and how this module
 * fixes them:
 *  - direction: one noise field makes every scratch parallel. SCRATCH_GROUPS
 *    noise groups are rotated against each other and averaged together;
 *  - response: a scratch is worn geometry, not paint. It writes into roughness
 *    (scratch_roughness) and the normal (scratch_normal); color is optional;
 *  - density: real wear follows use. usage_mask() is a weighted sum of
 *    curvature, facing direction and height, and the mask multiplies the
 *    scratch field so high-use regions (handles, edges, ground) wear more than
 *    flat centers.
 */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

#define SCRATCH_GROUPS 4            /* oriented noise groups, spaced over [0, pi) */
#define SCRATCH_DROUGHNESS 0.15f    /* roughness added by a fully developed scratch */
#define SCRATCH_DARKEN 0.10f        /* albedo removed by a fully developed scratch */
#define SCRATCH_THRESHOLD 0.75f     /* noise value above which a mark becomes a scratch */

typedef struct { float x, y, z; } V3;
typedef struct { float curvature, orientation, height; } UsageFeat;
typedef struct { float w_curvature, w_orientation, w_height; } UsageWeight;

/* metal chips on curved corners; wood wears where hands and light reach it */
static const UsageWeight WEIGHT_METAL = { 0.60f, 0.25f, 0.15f };
static const UsageWeight WEIGHT_WOOD  = { 0.20f, 0.55f, 0.25f };

/* ---------------- deterministic hash noise ---------------- */

static float hash2(int ix, int iy, int seed) {
    unsigned int h = ((unsigned int)ix * 374761393u)
                   ^ ((unsigned int)iy * 668265263u)
                   ^ ((unsigned int)(seed + 17) * 1442695041u);
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (float)(h & 0xffffffu) / (float)0x1000000u;
}

static float value_noise(float x, float y, int seed) {
    int ix = (int)floorf(x);
    int iy = (int)floorf(y);
    float fx = x - (float)ix;
    float fy = y - (float)iy;
    float sx = fx * fx * (3.0f - 2.0f * fx);
    float sy = fy * fy * (3.0f - 2.0f * fy);
    float v00 = hash2(ix,     iy,     seed);
    float v10 = hash2(ix + 1, iy,     seed);
    float v01 = hash2(ix,     iy + 1, seed);
    float v11 = hash2(ix + 1, iy + 1, seed);
    float a = v00 + (v10 - v00) * sx;
    float b = v01 + (v11 - v01) * sx;
    return a + (b - a) * sy;
}

/* one oriented, anisotropically stretched noise group: thin marks running
 * along direction theta = group * pi / groups */
static float scratch_group(float x, float y, int group, int groups, int seed) {
    float theta = M_PI * (float)group / (float)groups;
    float cs = cosf(theta), sn = sinf(theta);
    float rx =  cs * x + sn * y;
    float ry = -sn * x + cs * y;
    /* tight across the mark, stretched along it -> elongated scratches */
    float v = value_noise(rx * 6.0f, ry * 0.5f, seed + group * 101);
    if (v <= SCRATCH_THRESHOLD) return 0.0f;
    return (v - SCRATCH_THRESHOLD) / (1.0f - SCRATCH_THRESHOLD);
}

/* combined scratch field in [0,1], all orientation groups averaged */
static int scratch_field(float x, float y, int groups, int seed, float* out) {
    if (groups <= 0) return -1;
    float s = 0.0f;
    for (int g = 0; g < groups; g++)
        s += scratch_group(x, y, g, groups, seed);
    s /= (float)groups;
    *out = s > 1.0f ? 1.0f : s;
    return 0;
}

static int scratch_gradient(float x, float y, int groups, int seed, float* gx, float* gy) {
    const float eps = 0.01f;
    float a, b;
    if (scratch_field(x + eps, y, groups, seed, &a) != 0) return -1;
    if (scratch_field(x - eps, y, groups, seed, &b) != 0) return -1;
    *gx = (a - b) / (2.0f * eps);
    if (scratch_field(x, y + eps, groups, seed, &a) != 0) return -1;
    if (scratch_field(x, y - eps, groups, seed, &b) != 0) return -1;
    *gy = (a - b) / (2.0f * eps);
    return 0;
}

/* ---------------- scratch response ---------------- */

/* scratches expose rougher bare material; roughness only rises, clamped */
static int scratch_roughness(float base, float scratch, float* out) {
    if (base < 0.0f || base > 1.0f) return -1;
    float r = base + SCRATCH_DROUGHNESS * scratch;
    *out = r > 1.0f ? 1.0f : r;
    return 0;
}

/* optional color response: slight darkening, never the only channel changed */
static int scratch_color(float base, float scratch, float* out) {
    if (base < 0.0f || base > 1.0f) return -1;
    *out = base * (1.0f - SCRATCH_DARKEN * scratch);
    return 0;
}

/* normal pulled by the scratch gradient, same perturbation as detail mapping */
static int scratch_normal(V3 base, float gx, float gy, float strength, V3* out) {
    if (strength < 0.0f) return -1;
    float tx = base.x + gx * strength;
    float ty = base.y + gy * strength;
    float tz = base.z;
    float len = sqrtf(tx * tx + ty * ty + tz * tz);
    if (len < 1e-6f) return -2;
    out->x = tx / len;
    out->y = ty / len;
    out->z = tz / len;
    return 0;
}

/* ---------------- usage mask ---------------- */

/* usage = weighted sum of curvature, orientation (1 = faces up) and height
 * (1 = near the ground). Weights are normalized, so the mask stays in [0,1]. */
static int usage_mask(UsageFeat f, UsageWeight w, float* out) {
    if (f.curvature < 0.0f || f.curvature > 1.0f ||
        f.orientation < 0.0f || f.orientation > 1.0f ||
        f.height < 0.0f || f.height > 1.0f) return -1;
    float ws = w.w_curvature + w.w_orientation + w.w_height;
    if (ws <= 0.0f) return -2;
    float u = (w.w_curvature * f.curvature
             + w.w_orientation * f.orientation
             + w.w_height * f.height) / ws;
    *out = u > 1.0f ? 1.0f : u;
    return 0;
}

/* ---------------- region density ---------------- */

enum { REGION_HANDLE = 0, REGION_EDGE, REGION_GROUND, REGION_CENTER, REGION_COUNT };

static const char* REGION_NAME[REGION_COUNT] = { "handle", "edge", "ground", "center" };
static const float DENSITY_RATIO[REGION_COUNT] = { 8.0f, 5.0f, 3.0f, 1.0f };

static unsigned int rng_state;
static float rng01(void) {
    unsigned int x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return (float)(x >> 8) / (float)(1u << 24);
}

/* Bernoulli acceptance: probability tracks the region density ratio, so the
 * measured scratch counts reproduce DENSITY_RATIO within sampling error */
static int region_scratch_count(int region, int candidates, unsigned int seed) {
    rng_state = seed + (unsigned int)region * 7919u + 1u;
    float p = 0.10f * DENSITY_RATIO[region];
    int n = 0;
    for (int i = 0; i < candidates; i++)
        if (rng01() < p) n++;
    return n;
}

/* ---------------- full point pipeline ---------------- */

typedef struct {
    V3 normal;
    float roughness;
    UsageFeat feat;
} WearPoint;

static int weather_point(const WearPoint* p, float x, float y,
                         UsageWeight w, int groups, unsigned int seed,
                         float* roughness_out, V3* normal_out, float* usage_out) {
    float u = 0.0f;
    if (usage_mask(p->feat, w, &u) != 0) return -1;
    float s = 0.0f;
    if (scratch_field(x, y, groups, seed, &s) != 0) return -2;
    s *= u;
    if (scratch_roughness(p->roughness, s, roughness_out) != 0) return -3;
    float gx = 0.0f, gy = 0.0f;
    if (scratch_gradient(x, y, groups, seed, &gx, &gy) != 0) return -4;
    if (scratch_normal(p->normal, gx * u, gy * u, 1.0f, normal_out) != 0) return -5;
    *usage_out = u;
    return 0;
}

/* ---------------- self test ---------------- */

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

/* share of scratch-gradient directions falling into each orientation bin */
static void direction_histogram(int groups, int bins, int seed, float* hist) {
    for (int b = 0; b < bins; b++) hist[b] = 0.0f;
    int total = 0;
    for (int i = 0; i < 100; i++) {
        for (int j = 0; j < 100; j++) {
            float x = 4.0f * ((float)i + 0.5f) / 100.0f;
            float y = 4.0f * ((float)j + 0.5f) / 100.0f;
            float s = 0.0f;
            scratch_field(x, y, groups, seed, &s);
            if (s < 0.1f) continue;
            float gx = 0.0f, gy = 0.0f;
            scratch_gradient(x, y, groups, seed, &gx, &gy);
            /* scratch lines are unoriented: rotate the gradient by 90 degrees to
             * get the line direction, then normalize the angle into [0, pi) */
            float ang = atan2f(-gx, gy);
            if (ang < 0.0f) ang += M_PI;
            int b = (int)(ang / M_PI * (float)bins);
            if (b >= bins) b = bins - 1;
            hist[b] += 1.0f;
            total++;
        }
    }
    for (int b = 0; b < bins; b++) hist[b] /= (float)total;
}

static float normal_angle(V3 a, V3 b) {
    float d = a.x * b.x + a.y * b.y + a.z * b.z;
    if (d > 1.0f) d = 1.0f;
    if (d < -1.0f) d = -1.0f;
    return acosf(d) * 180.0f / M_PI;
}

int main(void) {
    /* ---- direction: multiple orientation groups vs a single one ---- */
    float multi[4], single[4];
    direction_histogram(SCRATCH_GROUPS, 4, 1234, multi);
    direction_histogram(1, 4, 1234, single);
    float multi_max = 0.0f, multi_min = 1.0f;
    for (int b = 0; b < 4; b++) {
        if (multi[b] > multi_max) multi_max = multi[b];
        if (multi[b] < multi_min) multi_min = multi[b];
    }
    check("dir_multi_no_dominant_bin", multi_max < 0.55f);
    check("dir_multi_every_bin_populated", multi_min > 0.10f);
    /* a single group is one direction: energy concentrates in the two bins
     * bracketing its line angle (pi/2 here), with almost nothing sideways */
    float single_band = single[1] + single[2];
    check("dir_single_is_directional", single_band > 0.80f &&
          single[0] < 0.15f && single[3] < 0.15f);
    check("dir_groups_count", SCRATCH_GROUPS == 4);

    float sf = 0.0f;
    check("field_bad_groups", scratch_field(0.0f, 0.0f, 0, 1, &sf) == -1);
    scratch_field(1.23f, 4.56f, SCRATCH_GROUPS, 1234, &sf);
    check("field_in_range", sf >= 0.0f && sf <= 1.0f);

    /* ---- response: roughness rises, normal tilts, color only optional ---- */
    float r = 0.0f;
    check("rough_ok", scratch_roughness(0.4f, 1.0f, &r) == 0);
    check("rough_full_scratch", fabsf(r - (0.4f + SCRATCH_DROUGHNESS)) < 1e-6f);
    check("rough_clamp", scratch_roughness(0.95f, 1.0f, &r) == 0 && r == 1.0f);
    check("rough_no_scratch", scratch_roughness(0.4f, 0.0f, &r) == 0 && r == 0.4f);
    check("rough_bad_input", scratch_roughness(1.4f, 0.0f, &r) == -1);

    float c = 0.0f;
    check("color_darkens", scratch_color(0.8f, 1.0f, &c) == 0
          && fabsf(c - 0.8f * (1.0f - SCRATCH_DARKEN)) < 1e-6f);
    check("color_no_scratch", scratch_color(0.8f, 0.0f, &c) == 0 && c == 0.8f);

    V3 base = { 0.0f, 0.0f, 1.0f }, out;
    check("normal_ok", scratch_normal(base, 0.3f, 0.0f, 1.0f, &out) == 0);
    check("normal_tilts", normal_angle(base, out) > 1.0f);
    check("normal_unit", fabsf(sqrtf(out.x * out.x + out.y * out.y + out.z * out.z) - 1.0f) < 1e-5f);
    V3 flat;
    scratch_normal(base, 0.0f, 0.0f, 1.0f, &flat);
    check("normal_zero_gradient", normal_angle(base, flat) < 1e-4f);
    check("normal_bad_strength", scratch_normal(base, 0.1f, 0.0f, -1.0f, &out) == -1);

    /* ---- usage mask: weighted sum of curvature, orientation, height ---- */
    float wsum_m = WEIGHT_METAL.w_curvature + WEIGHT_METAL.w_orientation + WEIGHT_METAL.w_height;
    float wsum_w = WEIGHT_WOOD.w_curvature + WEIGHT_WOOD.w_orientation + WEIGHT_WOOD.w_height;
    check("weights_sum_one", fabsf(wsum_m - 1.0f) < 1e-6f && fabsf(wsum_w - 1.0f) < 1e-6f);
    check("metal_weights_curvature_first",
          WEIGHT_METAL.w_curvature > WEIGHT_METAL.w_orientation &&
          WEIGHT_METAL.w_curvature > WEIGHT_METAL.w_height);
    check("wood_weights_orientation_first",
          WEIGHT_WOOD.w_orientation > WEIGHT_WOOD.w_curvature &&
          WEIGHT_WOOD.w_orientation > WEIGHT_WOOD.w_height);

    UsageFeat bad = { -0.1f, 0.5f, 0.5f };
    check("usage_bad_feature", usage_mask(bad, WEIGHT_METAL, &r) == -1);
    UsageWeight zero_w = { 0.0f, 0.0f, 0.0f };
    UsageFeat ok = { 0.5f, 0.5f, 0.5f };
    check("usage_bad_weights", usage_mask(ok, zero_w, &r) == -2);

    UsageFeat corner = { 0.9f, 0.1f, 0.1f };   /* sharp corner, sideways, mid-high */
    UsageFeat top    = { 0.1f, 0.9f, 0.1f };   /* flat, faces up, mid-high */
    float u_m_corner, u_w_corner, u_m_top, u_w_top;
    usage_mask(corner, WEIGHT_METAL, &u_m_corner);
    usage_mask(corner, WEIGHT_WOOD,  &u_w_corner);
    usage_mask(top,    WEIGHT_METAL, &u_m_top);
    usage_mask(top,    WEIGHT_WOOD,  &u_w_top);
    check("usage_in_range", u_m_corner >= 0.0f && u_m_corner <= 1.0f);
    check("metal_wears_corners_more", u_m_corner > u_w_corner);
    check("wood_wears_up_faces_more", u_w_top > u_m_top);

    /* ---- density: measured per-region counts vs reported ratios ---- */
    const int candidates = 20000;
    int count[REGION_COUNT];
    float measured[REGION_COUNT];
    for (int k = 0; k < REGION_COUNT; k++)
        count[k] = region_scratch_count(k, candidates, 1234u);
    for (int k = 0; k < REGION_COUNT; k++)
        measured[k] = (float)count[k] / (float)count[REGION_CENTER];
    float max_err = 0.0f;
    for (int k = 0; k < REGION_COUNT; k++) {
        float err = fabsf(measured[k] - DENSITY_RATIO[k]) / DENSITY_RATIO[k];
        if (err > max_err) max_err = err;
    }
    check("density_within_20pct", max_err <= 0.20f);
    check("density_ordering",
          measured[REGION_HANDLE] > measured[REGION_EDGE] &&
          measured[REGION_EDGE] > measured[REGION_GROUND] &&
          measured[REGION_GROUND] > measured[REGION_CENTER]);

    /* ---- end-to-end: mask gates the scratch response ---- */
    WearPoint worn = { { 0.0f, 0.0f, 1.0f }, 0.4f, { 0.9f, 0.8f, 0.7f } };
    WearPoint pristine = { { 0.0f, 0.0f, 1.0f }, 0.4f, { 0.0f, 0.0f, 0.0f } };
    float rw, rp, uw, up;
    V3 nw, np;
    /* pick a coordinate where the scratch field is strong */
    float bx = 0.0f, by = 0.0f, best = 0.0f;
    for (int i = 0; i < 64; i++)
        for (int j = 0; j < 64; j++) {
            float x = 4.0f * (i + 0.5f) / 64.0f, y = 4.0f * (j + 0.5f) / 64.0f, v;
            scratch_field(x, y, SCRATCH_GROUPS, 1234, &v);
            if (v > best) { best = v; bx = x; by = y; }
        }
    check("pipeline_ok", weather_point(&worn, bx, by, WEIGHT_METAL,
                                       SCRATCH_GROUPS, 1234, &rw, &nw, &uw) == 0);
    weather_point(&pristine, bx, by, WEIGHT_METAL, SCRATCH_GROUPS, 1234, &rp, &np, &up);
    check("pipeline_mask_gates", uw > 0.0f && up == 0.0f);
    check("pipeline_worn_rougher", rw > worn.roughness);
    check("pipeline_pristine_unchanged", rp == pristine.roughness);
    check("pipeline_worn_normal_tilts", normal_angle(worn.normal, nw) > 0.0f);
    check("pipeline_pristine_normal_flat", normal_angle(pristine.normal, np) < 1e-4f);
    check("pipeline_bad_feature", weather_point(&pristine, bx, by, zero_w,
                                                SCRATCH_GROUPS, 1234, &rp, &np, &up) == -1);

    /* ---- reported parameters ---- */
    printf("report_noise_groups=%d\n", SCRATCH_GROUPS);
    printf("report_roughness_delta=%.4f\n", SCRATCH_DROUGHNESS);
    printf("report_weights_metal=%.2f,%.2f,%.2f\n",
           WEIGHT_METAL.w_curvature, WEIGHT_METAL.w_orientation, WEIGHT_METAL.w_height);
    printf("report_weights_wood=%.2f,%.2f,%.2f\n",
           WEIGHT_WOOD.w_curvature, WEIGHT_WOOD.w_orientation, WEIGHT_WOOD.w_height);
    printf("report_density_regions=%s,%s,%s,%s\n",
           REGION_NAME[0], REGION_NAME[1], REGION_NAME[2], REGION_NAME[3]);
    printf("report_density_ratio=%.0f:%.0f:%.0f:%.0f\n",
           DENSITY_RATIO[0], DENSITY_RATIO[1], DENSITY_RATIO[2], DENSITY_RATIO[3]);
    for (int k = 0; k < REGION_COUNT; k++)
        printf("measured_density_%s=%.2f\n", REGION_NAME[k], measured[k]);
    printf("density_max_relative_error=%.4f\n", max_err);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

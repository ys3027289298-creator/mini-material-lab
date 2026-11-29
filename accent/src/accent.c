/* accent: hand-painted accent ratio over a procedural base, with distance culling. */
#include <stdio.h>
#include <math.h>

/* deterministic LCG (Numerical Recipes constants), keeps the self-test portable */
static float rng_next(unsigned* seed) {
    *seed = *seed * 1664525u + 1013904223u;
    return (float)(*seed) / 4294967296.0f;
}

/* one authored accent feature.
   size: smallest visible dimension in metres (crack width, chip diameter).
   area: footprint area in square metres, measured at reference/texel resolution. */
typedef struct { float size; float area; } Accent;

/* reference-distance summed footprint ratio:
   x0 = sum(area_i) / A = (N / A) * mean(area_i) */
static int accent_ratio_summed(const Accent* f, int n, float region_area, float* out) {
    if (f == NULL || n <= 0 || region_area <= 0.0f || out == NULL) return -1;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        if (f[i].size <= 0.0f || f[i].area <= 0.0f) return -2;
        sum += f[i].area;
    }
    *out = sum / region_area;
    return 0;
}

/* union coverage from a summed ratio, Poisson-center (raindrop) approximation */
static float accent_union(float summed_ratio) {
    return 1.0f - expf(-summed_ratio);
}

/* angular size of one screen pixel (radians): vertical fov (radians) / screen height (px) */
static int pixel_angle(float fov_y, float screen_height_px, float* out) {
    if (fov_y <= 0.0f || screen_height_px <= 0.0f || out == NULL) return -1;
    *out = fov_y / screen_height_px;
    return 0;
}

/* distance at which a feature's smallest dimension projects to alpha_c radians.
   grazing_deg is the view angle away from the surface normal; cos(phi) foreshortens it. */
static int accent_cull_distance(float size, float grazing_deg, float alpha_c, float* out) {
    if (size <= 0.0f || alpha_c <= 0.0f || out == NULL) return -1;
    if (grazing_deg < 0.0f || grazing_deg >= 90.0f) return -2;
    float cos_phi = cosf(grazing_deg * 3.14159265358979f / 180.0f);
    *out = size * cos_phi / alpha_c;
    return 0;
}

/* visibility weight in [0,1]: 1 at/inside the cull distance, smoothstep fade to 0
   at fade_q * d_c. fade_q <= 1 selects a hard cutoff.
   Same smoothstep convention as detail/detail_fade. */
static int accent_visibility(float distance, float size, float grazing_deg,
                             float alpha_c, float fade_q, float* out) {
    if (distance < 0.0f || fade_q <= 0.0f || out == NULL) return -3;
    float dc = 0.0f;
    int rc = accent_cull_distance(size, grazing_deg, alpha_c, &dc);
    if (rc != 0) return rc;
    if (distance <= dc) { *out = 1.0f; return 0; }
    if (fade_q <= 1.0f) { *out = 0.0f; return 0; }
    float end = fade_q * dc;
    if (distance >= end) { *out = 0.0f; return 0; }
    float t = (distance - dc) / (end - dc);
    *out = 1.0f - t * t * (3.0f - 2.0f * t);
    return 0;
}

/* distance-dependent accent area ratio (union-corrected):
   rho(d) = 1 - exp[ -(1/A) * sum_i area_i * w_i(d) ] */
static int accent_ratio_at(const Accent* f, int n, float region_area, float distance,
                           float grazing_deg, float alpha_c, float fade_q, float* out) {
    if (f == NULL || n <= 0 || region_area <= 0.0f || alpha_c <= 0.0f || out == NULL) return -1;
    if (distance < 0.0f) return -2;
    float x = 0.0f;
    for (int i = 0; i < n; i++) {
        float w = 0.0f;
        int rc = accent_visibility(distance, f[i].size, grazing_deg, alpha_c, fade_q, &w);
        if (rc != 0) return rc;
        x += f[i].area * w;
    }
    *out = accent_union(x / region_area);
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

/* Monte Carlo ground truth: disks with uniform-random centers on a toroidal square,
   hard distance cutoff. Returns the fraction of sample points inside a visible disk. */
static float mc_disk_coverage(const float* cx, const float* cy, const float* radius, int n,
                              float side, float distance, float alpha_c, float cos_phi,
                              int samples, unsigned* seed) {
    int inside = 0;
    for (int k = 0; k < samples; k++) {
        float px = rng_next(seed) * side;
        float py = rng_next(seed) * side;
        for (int i = 0; i < n; i++) {
            float dc = 2.0f * radius[i] * cos_phi / alpha_c; /* size = diameter */
            if (distance > dc) continue;
            float dx = fabsf(px - cx[i]);
            float dy = fabsf(py - cy[i]);
            if (dx > 0.5f * side) dx = side - dx;
            if (dy > 0.5f * side) dy = side - dy;
            if (dx * dx + dy * dy <= radius[i] * radius[i]) { inside++; break; }
        }
    }
    return (float)inside / (float)samples;
}

int main(void) {
    /* worked example from README: 2m x 2m wall panel, 5 cracks + 3 impact chips */
    Accent wall[8];
    for (int i = 0; i < 5; i++) wall[i] = (Accent){ 0.005f, 0.0015f };      /* crack width 5mm */
    for (int i = 5; i < 8; i++) wall[i] = (Accent){ 0.05f, 0.0019635f };   /* chip diameter 5cm */
    const float A = 4.0f;

    float x0 = 0.0f;
    check("base_summed", accent_ratio_summed(wall, 8, A, &x0) == 0
          && fabsf(x0 - 0.0033476f) < 1e-5f);
    check("base_union", fabsf(accent_union(x0) - 0.0033420f) < 1e-5f);

    /* 1080p, vertical fov 60 degrees, identifiable threshold = 2 pixels */
    float px = 0.0f;
    check("pixel_angle", pixel_angle(3.14159265f / 3.0f, 1080.0f, &px) == 0
          && fabsf(px - 0.0009696f) < 1e-6f);
    float alpha_c = 2.0f * px;

    float dc_crack = 0.0f, dc_chip = 0.0f;
    check("cull_crack", accent_cull_distance(0.005f, 0.0f, alpha_c, &dc_crack) == 0
          && fabsf(dc_crack - 2.578f) < 0.01f);
    check("cull_chip", accent_cull_distance(0.05f, 0.0f, alpha_c, &dc_chip) == 0
          && fabsf(dc_chip - 25.78f) < 0.1f);

    /* at 10m the cracks are sub-pixel: only the chips remain */
    float rho10 = 1.0f;
    check("ratio_at_10m", accent_ratio_at(wall, 8, A, 10.0f, 0.0f, alpha_c, 1.0f, &rho10) == 0
          && fabsf(rho10 - accent_union(3.0f * 0.0019635f / A)) < 1e-6f
          && rho10 < x0);

    /* limits: near shows everything, far shows nothing */
    float rho_near = 1.0f, rho_far = 1.0f;
    accent_ratio_at(wall, 8, A, 0.0f, 0.0f, alpha_c, 1.0f, &rho_near);
    accent_ratio_at(wall, 8, A, 1.0e9f, 0.0f, alpha_c, 1.0f, &rho_far);
    check("near_limit", fabsf(rho_near - accent_union(x0)) < 1e-7f);
    check("far_limit", rho_far == 0.0f);

    /* smooth fade is monotonic non-increasing in distance */
    float prev = 1.0f, mono = 1;
    for (int d = 0; d <= 300; d++) {
        float r = 1.0f;
        accent_ratio_at(wall, 8, A, (float)d * 0.1f, 0.0f, alpha_c, 2.0f, &r);
        if (r > prev + 1e-7f) mono = 0;
        prev = r;
    }
    check("fade_monotonic", mono);

    /* grazing angle shortens the cull distance */
    float dc_graze = 0.0f;
    accent_cull_distance(0.05f, 60.0f, alpha_c, &dc_graze);
    check("grazing_shorten", fabsf(dc_graze - 0.5f * dc_chip) < 0.05f);

    check("bad_inputs", accent_ratio_at(NULL, 8, A, 1.0f, 0.0f, alpha_c, 1.0f, &rho_far) == -1
          && accent_ratio_at(wall, 8, A, -1.0f, 0.0f, alpha_c, 1.0f, &rho_far) == -2
          && accent_cull_distance(0.05f, 90.0f, alpha_c, &dc_graze) == -2);

    /* Monte Carlo: 40 disks, mixed diameters, formula vs geometric ground truth.
       Sampling noise at rho ~ 2% with 300k samples is ~0.25% absolute; require < 10% relative. */
    const int ND = 40, SAMPLES = 300000;
    const float SIDE = 2.0f;
    float cx[ND], cy[ND], rad[ND];
    unsigned seed = 12345u;
    Accent disks[ND];
    for (int i = 0; i < ND; i++) {
        cx[i] = rng_next(&seed) * SIDE;
        cy[i] = rng_next(&seed) * SIDE;
        rad[i] = (i < 20) ? 0.025f : 0.005f;                 /* 5cm and 1cm diameters */
        disks[i] = (Accent){ 2.0f * rad[i], 3.14159265f * rad[i] * rad[i] };
    }
    struct { float dist; int expect_mixed; } cases[3] = {
        { 1.0f, 0 }, { 10.0f, 1 }, { 30.0f, 0 }
    };
    int mc_ok = 1;
    for (int c = 0; c < 3; c++) {
        float pred = 0.0f;
        accent_ratio_at(disks, ND, SIDE * SIDE, cases[c].dist, 0.0f, alpha_c, 1.0f, &pred);
        float truth = mc_disk_coverage(cx, cy, rad, ND, SIDE, cases[c].dist,
                                       alpha_c, 1.0f, SAMPLES, &seed);
        float rel = pred > 1e-4f ? fabsf(pred - truth) / pred : fabsf(pred - truth);
        if (rel > 0.10f) mc_ok = 0;
        printf("mc_case%d: pred=%.5f truth=%.5f rel_err=%.4f\n", c, pred, truth, rel);
    }
    check("mc_within_10pct", mc_ok);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

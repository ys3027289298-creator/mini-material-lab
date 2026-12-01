
/* brdf: GGX microfacet distribution, Smith visibility, Fresnel. */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

/* GGX / Trowbridge-Reitz normal distribution */
static int ggx_d(float n_dot_h, float alpha, float* out) {
    if (alpha <= 0.0f) return -1;
    if (n_dot_h < 0.0f) n_dot_h = 0.0f;
    if (n_dot_h > 1.0f) n_dot_h = 1.0f;
    float a2 = alpha * alpha;
    float d = n_dot_h * n_dot_h * (a2 - 1.0f) + 1.0f;
    *out = a2 / (M_PI * d * d);
    return 0;
}

/* Smith schlick-ggx geometry term, one direction */
static float smith_g1(float n_dot_v, float alpha) {
    if (n_dot_v <= 0.0f) return 0.0f;
    float a2 = alpha * alpha;
    /* Smith-Schlick-GGX: denominator uses sqrt(a2 + (1-a2) * n.v^2) */
    float c = a2 + (1.0f - a2) * n_dot_v * n_dot_v;
    return 2.0f * n_dot_v / (n_dot_v + sqrtf(c));
}

/* Fresnel-Schlick */
static int fresnel(float cos_theta, float f0, float f90, float* out) {
    if (f0 < 0.0f || f0 > 1.0f) return -1;
    if (cos_theta < 0.0f) cos_theta = 0.0f;
    if (cos_theta > 1.0f) cos_theta = 1.0f;
    float m = 1.0f - cos_theta;
    float m5 = m * m * m * m * m;
    *out = f0 + (f90 - f0) * m5;
    return 0;
}

/* specular BRDF value: D * G * F / (4 n.v n.l) */
static int specular(float n_dot_v, float n_dot_l, float n_dot_h, float v_dot_h,
                    float alpha, float f0, float* out) {
    if (n_dot_v <= 0.0f || n_dot_l <= 0.0f) { *out = 0.0f; return 0; }
    float d = 0.0f, f = 0.0f;
    if (ggx_d(n_dot_h, alpha, &d) != 0) return -1;
    if (fresnel(v_dot_h, f0, 1.0f, &f) != 0) return -2;
    float g = smith_g1(n_dot_v, alpha) * smith_g1(n_dot_l, alpha);
    float denom = 4.0f * n_dot_v * n_dot_l;
    if (denom < 1e-6f) { *out = 0.0f; return 0; }
    *out = d * g * f / denom;
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    float d = 0.0f;
    check("ggx_ok", ggx_d(1.0f, 0.5f, &d) == 0);
    check("ggx_peak_positive", d > 0.0f);
    check("ggx_bad_alpha", ggx_d(1.0f, 0.0f, &d) == -1);

    /* rougher surfaces have lower peaks */
    float d_smooth = 0.0f, d_rough = 0.0f;
    ggx_d(1.0f, 0.1f, &d_smooth);
    ggx_d(1.0f, 0.9f, &d_rough);
    check("rougher_lower_peak", d_rough < d_smooth);

    /* distribution integrates to roughly one; sample over hemisphere */
    float sum = 0.0f;
    int n = 2000;
    for (int i = 0; i < n; i++) {
        float theta = ((float)i + 0.5f) / n * (M_PI * 0.5f);
        float h = cosf(theta);
        float dd = 0.0f;
        ggx_d(h, 0.4f, &dd);
        sum += dd * cosf(theta) * sinf(theta) * (M_PI * 0.5f / n) * 2.0f * M_PI;
    }
    check("ggx_normalized", fabsf(sum - 1.0f) < 0.05f);

    check("g1_grazing_zero", smith_g1(0.0f, 0.5f) == 0.0f);
    check("g1_normal_one", fabsf(smith_g1(1.0f, 0.5f) - 1.0f) < 0.05f);

    float f = 0.0f;
    check("fresnel_ok", fresnel(1.0f, 0.04f, 1.0f, &f) == 0);
    check("fresnel_at_normal", fabsf(f - 0.04f) < 1e-5f);
    fresnel(0.0f, 0.04f, 1.0f, &f);
    check("fresnel_at_grazing", fabsf(f - 1.0f) < 1e-5f);
    check("fresnel_bad_f0", fresnel(0.5f, 1.5f, 1.0f, &f) == -1);

    float s = 0.0f;
    check("spec_ok", specular(0.8f, 0.8f, 0.9f, 0.7f, 0.3f, 0.04f, &s) == 0);
    check("spec_positive", s > 0.0f);
    check("spec_zero_when_backfacing", specular(-0.1f, 0.8f, 0.9f, 0.7f, 0.3f, 0.04f, &s) == 0 && s == 0.0f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

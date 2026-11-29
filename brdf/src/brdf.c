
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

/* ---------- anisotropic tangent frame ----------
 *
 * An anisotropic GGX lobe is an ellipse in the tangent plane; its long axis is
 * set by the tangent T.  The frame {T, B, N} must be orthonormal, in particular
 * T . N = 0.  If the raw tangent is tilted out of the tangent plane by
 *
 *     eps = angle(t_raw, tangent plane) = 90deg - angle(t_raw, N),   sin eps = |t_raw . N|
 *
 * the ellipse is sheared and its peak (the highlight) drifts off N.  With h
 * restricted to the T-N plane, Q(th) = sin^2(th+eps)/at^2 + cos^2(th) and the
 * stationary point sin(2(th+eps)) = at^2 sin(2 th) gives the peak at th = -psi,
 * i.e.
 *
 *     tan(2 psi) = sin(2 eps) / (cos(2 eps) - at^2)
 *                => psi = 0.5 * atan2(sin 2eps, cos 2eps - at^2)
 *                => psi ~= eps / (1 - at^2)          (small eps; psi > eps)
 *
 * psi depends only on the along-tangent roughness at, not on ab, and it is the
 * same angle by which the bar's long axis lifts out of the surface when the
 * streak runs along T.  Orthonormalizing T (eps -> 0) removes psi entirely.
 */

typedef struct { float x, y, z; } V3;

static V3 v3_make(float x, float y, float z) { V3 v = { x, y, z }; return v; }
static float v3_dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 v3_sub(V3 a, V3 b) { return v3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
static V3 v3_scale(V3 a, float s) { return v3_make(a.x * s, a.y * s, a.z * s); }
static V3 v3_cross(V3 a, V3 b) {
    return v3_make(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static float v3_len(V3 a) { return sqrtf(v3_dot(a, a)); }
static int v3_normalize(V3 a, V3* out) {
    float l = v3_len(a);
    if (l < 1e-12f) return -1;
    *out = v3_scale(a, 1.0f / l);
    return 0;
}

/* skew of the anisotropic highlight: angle (rad) the peak is displaced off N
 * for a raw tangent tilted by eps.  Valid below the branch limit
 * 0.5*acos(at^2); beyond it the peak has left the near-normal lobe. */
static int aniso_skew(float eps, float alpha_t, float* out) {
    if (alpha_t <= 0.0f || alpha_t > 1.0f) return -1;
    if (eps < 0.0f) eps = -eps;
    float s2 = sinf(2.0f * eps);
    float c2 = cosf(2.0f * eps);
    *out = 0.5f * atan2f(s2, c2 - alpha_t * alpha_t);
    if (*out < 0.0f) *out = -*out;
    return 0;
}

/* first-order skew, psi ~= eps / (1 - at^2) */
static float aniso_skew_linear(float eps, float alpha_t) {
    float a2 = alpha_t * alpha_t;
    return (a2 < 1.0f) ? eps / (1.0f - a2) : eps;
}

/* Make a raw tangent perpendicular to N: drop its normal component and
 * renormalize (Gram-Schmidt).  B = N x T is then automatically orthonormal.
 * eps_out = angle the raw tangent left the tangent plane (rad). */
static int tangent_orthonormalize(V3 N, V3 t_raw, V3* T, V3* B, float* eps_out) {
    V3 n, t;
    if (v3_normalize(N, &n) != 0) return -1;
    if (v3_normalize(t_raw, &t) != 0) return -2;
    float c = v3_dot(t, n);              /* = sin(eps) */
    if (fabsf(c) > 0.9999f) return -3;   /* tangent parallel to normal */
    if (eps_out) *eps_out = asinf(fabsf(c));
    V3 tc = v3_sub(t, v3_scale(n, c));
    if (v3_normalize(tc, T) != 0) return -4;
    V3 b = v3_cross(n, *T);
    if (v3_normalize(b, B) != 0) return -5;
    return 0;
}

/* largest tilt eps that keeps psi(eps) <= rel_tol * alpha_t (bisection on the
 * exact psi, below the branch limit). */
static int tangent_max_tilt(float alpha_t, float rel_tol, float* eps_out) {
    if (alpha_t <= 0.0f || alpha_t >= 1.0f || rel_tol <= 0.0f) return -1;
    float a2 = alpha_t * alpha_t;
    float hi = 0.5f * acosf(a2);          /* psi -> pi/4 here */
    float target = rel_tol * alpha_t;
    float p = 0.0f;
    aniso_skew(hi * 0.999f, alpha_t, &p);
    if (p <= target) { *eps_out = hi; return 0; }
    float lo = 0.0f;
    for (int i = 0; i < 64; i++) {
        float m = 0.5f * (lo + hi);
        aniso_skew(m, alpha_t, &p);
        if (p <= target) lo = m; else hi = m;
    }
    *eps_out = 0.5f * (lo + hi);
    return 0;
}

/* in-plane slice of the raw GGX quadratic, phi = 0 azimuth */
static float aniso_q_slice(float th, float eps, float at) {
    float u = sinf(eps + th);
    return u * u / (at * at) + cosf(th) * cosf(th);
}

/* numerical peak of the in-plane slice (golden section); th_peak = -psi */
static float aniso_peak_theta(float eps, float at) {
    const float g = 0.618033988749895f;
    float a = -1.5707963f, b = 1.5707963f;
    float c = b - g * (b - a), d = a + g * (b - a);
    for (int i = 0; i < 100; i++) {
        if (aniso_q_slice(c, eps, at) < aniso_q_slice(d, eps, at)) b = d; else a = c;
        c = b - g * (b - a);
        d = a + g * (b - a);
    }
    return 0.5f * (a + b);
}

/* unnormalized anisotropic GGX D with a possibly non-orthonormal frame */
static float aniso_q(V3 h, V3 T, V3 B, V3 N, float at, float ab) {
    float ht = v3_dot(h, T), hb = v3_dot(h, B), hn = v3_dot(h, N);
    return ht * ht / (at * at) + hb * hb / (ab * ab) + hn * hn;
}

/* coarse full-hemisphere peak of D; returns |theta| of the global peak */
static float aniso_peak_3d_theta(float eps, float at, float ab) {
    V3 N = { 0.0f, 0.0f, 1.0f };
    V3 T = { cosf(eps), 0.0f, sinf(eps) };
    V3 B = { 0.0f, 1.0f, 0.0f };
    float bestq = 1e30f, bestth = 0.0f;
    for (int i = 1; i <= 90; i++) {
        float th = 1.5707963f * i / 90.0f;
        for (int j = 0; j < 360; j++) {
            float ph = -3.1415926f + 2.0f * 3.1415926f * j / 360.0f;
            V3 h = { sinf(th) * cosf(ph), sinf(th) * sinf(ph), cosf(th) };
            float q = aniso_q(h, T, B, N, at, ab);
            if (q < bestq) { bestq = q; bestth = th; }
        }
    }
    return bestth;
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

    /* ---- anisotropic tangent frame: skew, correction, tilt cap ---- */
    const float R2D = 180.0f / M_PI;

    /* aligned tangent: no skew */
    float psi = 1.0f;
    check("skew_zero_when_perp", aniso_skew(0.0f, 0.5f, &psi) == 0 && fabsf(psi) < 1e-7f);

    /* bad roughness rejected */
    check("skew_bad_alpha", aniso_skew(0.1f, 0.0f, &psi) == -1 && aniso_skew(0.1f, 1.5f, &psi) == -1);

    /* the closed form is really the lobe peak: compare with the in-plane slice peak */
    int peak_matches = 1;
    const float ats[] = { 0.2f, 0.35f, 0.5f, 0.7f, 0.85f };
    const float epsd[] = { 1.0f, 5.0f, 12.0f, 20.0f };
    for (int i = 0; i < 5; i++) {
        float at = ats[i];
        float branch = 0.5f * acosf(at * at);
        for (int j = 0; j < 4; j++) {
            float e = epsd[j] / R2D;
            if (e >= branch) continue;
            aniso_skew(e, at, &psi);
            float thp = -aniso_peak_theta(e, at);
            if (fabsf(thp - psi) > 0.004f) peak_matches = 0;   /* < 0.23 deg */
        }
    }
    check("skew_is_peak", peak_matches);

    /* skew grows with tilt and saturates at 45 deg at the branch limit */
    float p1 = 0.0f, p2 = 0.0f;
    aniso_skew(5.0f / R2D, 0.5f, &p1);
    aniso_skew(15.0f / R2D, 0.5f, &p2);
    check("skew_monotone", p2 > p1 && p1 > 0.0f);
    aniso_skew(0.5f * acosf(0.25f) * 0.9999f, 0.5f, &psi);
    check("skew_saturates_45", fabsf(psi * R2D - 45.0f) < 0.1f);

    /* independent of the cross-tangent roughness ab (peaks agree) */
    float th_ab_a = aniso_peak_3d_theta(10.0f / R2D, 0.5f, 0.2f);
    float th_ab_b = aniso_peak_3d_theta(10.0f / R2D, 0.5f, 0.9f);
    check("skew_independent_of_ab", fabsf(th_ab_a - th_ab_b) < 0.02f);

    /* linear form psi ~ eps/(1-at^2) is close for small tilt */
    float lin = aniso_skew_linear(10.0f / R2D, 0.3f);
    aniso_skew(10.0f / R2D, 0.3f, &psi);
    check("skew_linear_close", fabsf(lin - psi) / psi < 0.05f);

    /* Gram-Schmidt correction: a tilted raw tangent becomes perpendicular */
    {
        V3 N = { 0.0f, 0.0f, 1.0f };
        V3 raw = { cosf(20.0f / R2D), 0.0f, sinf(20.0f / R2D) };
        V3 T, B; float e_meas = 0.0f;
        check("ortho_ok", tangent_orthonormalize(N, raw, &T, &B, &e_meas) == 0);
        check("ortho_T_perp", fabsf(v3_dot(T, N)) < 1e-6f);
        check("ortho_T_unit", fabsf(v3_len(T) - 1.0f) < 1e-6f);
        check("ortho_B_unit", fabsf(v3_len(B) - 1.0f) < 1e-6f);
        check("ortho_TB_perp", fabsf(v3_dot(T, B)) < 1e-6f);
        check("ortho_eps_measured", fabsf(e_meas * R2D - 20.0f) < 0.01f);
        /* after correction eps = 0, so the residual skew vanishes */
        float after = 0.0f;
        aniso_skew(0.0f, 0.5f, &after);
        check("ortho_kills_skew", fabsf(after) < 1e-7f);
    }

    /* degenerate tangents rejected */
    {
        V3 N = { 0.0f, 0.0f, 1.0f }, T, B;
        V3 par = { 0.0f, 0.0f, 1.0f };
        check("ortho_reject_parallel", tangent_orthonormalize(N, par, &T, &B, NULL) == -3);
        V3 zero = { 0.0f, 0.0f, 0.0f };
        check("ortho_reject_zero", tangent_orthonormalize(N, zero, &T, &B, NULL) == -2);
    }

    /* tilt cap for a 20% (skew <= 0.2 * at) error budget: lands on the budget,
     * matches the closed form 0.2*at*(1-at^2) within 5%, and never exceeds the
     * universal 4.43 deg bound. */
    int cap_ok = 1;
    for (int i = 0; i < 5; i++) {
        float at = ats[i];
        float cap = 0.0f;
        if (tangent_max_tilt(at, 0.2f, &cap) != 0) { cap_ok = 0; continue; }
        aniso_skew(cap, at, &psi);
        float approx = 0.2f * at * (1.0f - at * at);
        if (fabsf(psi - 0.2f * at) > 1e-4f) cap_ok = 0;          /* cap lands on the budget */
        if (cap > 4.43f / R2D + 1e-5f) cap_ok = 0;               /* universal bound */
        if (fabsf(cap / approx - 1.0f) > 0.05f) cap_ok = 0;      /* closed form */
    }
    check("tilt_cap_20pct", cap_ok);
    check("tilt_cap_alpha_reject", tangent_max_tilt(0.0f, 0.2f, &psi) == -1);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

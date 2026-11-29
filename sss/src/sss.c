/* sss: subsurface diffusion length, scatter colour, anisotropic diffusion kernel. */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

/* Materials are described per RGB channel:
   sigma_s  scattering coefficient (1/mm)
   sigma_a  absorption coefficient (1/mm)
   g        mean cosine of the phase function, in [0,1)
   ior      refractive index, boundary matched to air */
typedef struct {
    float sigma_s[3];
    float sigma_a[3];
    float g;
    float ior;
} Material;

typedef struct {
    float d[3];      /* diffusion length per channel, mm */
    float albedo[3]; /* sigma_s' / (sigma_s' + sigma_a) */
} Diffusion;

typedef struct {
    float kappa;     /* d_normal / d_tangent, material constant in (0,1) */
    float d_t[3];    /* tangential diffusion length, mm */
    float d_n[3];    /* normal diffusion length, mm */
} Anisotropy;

/* reduced (transport) scattering coefficient: sigma_s' = sigma_s * (1 - g) */
static int reduced_scatter(const Material* m, float out[3]) {
    if (!(m->g >= 0.0f && m->g < 1.0f)) return -1;
    for (int c = 0; c < 3; c++) {
        if (m->sigma_s[c] < 0.0f || m->sigma_a[c] < 0.0f) return -2;
        if (m->sigma_s[c] + m->sigma_a[c] <= 0.0f) return -3;
        out[c] = m->sigma_s[c] * (1.0f - m->g);
    }
    return 0;
}

/* diffusion equation: d = 1 / sqrt(3 * sigma_s' * sigma_a), per channel.
   Red absorbs least and therefore has the longest length. */
static int diffusion_lengths(const Material* m, Diffusion* out) {
    float ss[3];
    if (reduced_scatter(m, ss) != 0) return -1;
    for (int c = 0; c < 3; c++) {
        float sa = m->sigma_a[c] > 0.0f ? m->sigma_a[c] : 1e-6f;
        out->d[c] = 1.0f / sqrtf(3.0f * ss[c] * sa);
        out->albedo[c] = ss[c] / (ss[c] + m->sigma_a[c]);
    }
    return 0;
}

/* Scattering is not isotropic: the boundary folds grazing paths back into the
   surface, so the normal diffusion length is shorter than the tangential one.
   kappa = d_n / d_t = cos(theta_c) * albedo, theta_c = acos(1/n), is fixed by
   the material's ior, scattering and absorption alone.  Splitting the measured
   length, d^2 = d_t^2 + d_n^2, gives both axes. */
static int anisotropy(const Material* m, const Diffusion* diff, Anisotropy* out) {
    if (m->ior < 1.0f) return -1;
    float cos_c = sqrtf(1.0f - 1.0f / (m->ior * m->ior));
    float albedo = (diff->albedo[0] + diff->albedo[1] + diff->albedo[2]) / 3.0f;
    out->kappa = cos_c * albedo;
    if (!(out->kappa > 0.0f && out->kappa < 1.0f)) return -2;
    for (int c = 0; c < 3; c++) {
        out->d_t[c] = diff->d[c] / sqrtf(1.0f + out->kappa * out->kappa);
        out->d_n[c] = out->kappa * out->d_t[c];
    }
    return 0;
}

/* diffusion kernel over the tangent plane: t along the tangent, n along the
   surface normal, both in mm.  A circle has d_t == d_n; the anisotropic
   correction makes it an ellipse with the long axis tangential (d_t > d_n),
   so the kernel keeps one expression and only its axes change. */
static float diffusion_kernel(float t, float n, float d_t, float d_n) {
    return expf(-sqrtf((t / d_t) * (t / d_t) + (n / d_n) * (n / d_n)));
}

/* 1/e spot radius along an axis, by bisection on the kernel */
static int spot_radius(float d_t, float d_n, int along_normal, float* out) {
    if (!(d_t > 0.0f && d_n > 0.0f)) return -1;
    float scale = along_normal ? d_n : d_t;
    float lo = 0.0f, hi = 8.0f * scale, target = expf(-1.0f);
    for (int i = 0; i < 80; i++) {
        float mid = 0.5f * (lo + hi);
        float v = along_normal ? diffusion_kernel(0.0f, mid, d_t, d_n)
                               : diffusion_kernel(mid, 0.0f, d_t, d_n);
        if (v > target) lo = mid; else hi = mid;
    }
    *out = 0.5f * (lo + hi);
    return 0;
}

/* sharpness of the blurred step edge, in 1/mm: the peak slope of a step
   convolved with the kernel, at the centre of the edge,
       S = [ integral over n of K(0,n) dn ] / [ integral over the plane of K ].
   Both integrals are evaluated numerically in tangent-plane coordinates, so
   the sharpness is measured from the kernel rather than read off a formula. */
static int edge_sharpness(float d_t, float d_n, float* out) {
    if (!(d_t > 0.0f && d_n > 0.0f)) return -1;
    const int n = 6000;
    const float top = 40.0f * (d_t > d_n ? d_t : d_n);
    const float h = top / n;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        float u = (i + 0.5f) * h;
        num += diffusion_kernel(0.0f, u, d_t, d_n) * h; /* cut through the edge, half */
    }
    num *= 2.0;
    /* plane integral in polar coordinates, quarter turn x4 */
    const int nt = 400, nr = 2000;
    const float dt = (float)(0.5 * M_PI) / nt;
    for (int i = 0; i < nt; i++) {
        float a = (i + 0.5f) * dt;
        float ca = cosf(a), sa = sinf(a);
        float acc = 0.0;
        for (int j = 0; j < nr; j++) {
            float r = (j + 0.5f) * (top / nr);
            acc += diffusion_kernel(r * ca, r * sa, d_t, d_n) * r;
        }
        den += acc * (top / nr) * dt;
    }
    den *= 4.0;
    *out = (float)(num / den);
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static int relerr_under(float have, float ref, float limit) {
    if (!(ref != 0.0f)) return 0;
    return fabsf(have - ref) / fabsf(ref) < limit;
}

int main(void) {
    /* skin-like wax: strong forward scatter; red absorbs least, blue most */
    Material skin = {
        .sigma_s = { 2.0f, 2.6f, 3.0f },
        .sigma_a = { 0.05f, 0.20f, 0.45f },
        .g = 0.85f,
        .ior = 1.4f,
    };

    float ss[3];
    check("reduced_ok", reduced_scatter(&skin, ss) == 0);
    check("reduced_less_than_s", ss[0] < skin.sigma_s[0]);

    Material bad = skin;
    bad.g = 1.0f;
    check("bad_g", reduced_scatter(&bad, ss) == -1);

    Diffusion diff;
    check("diffusion_ok", diffusion_lengths(&skin, &diff) == 0);
    check("diffusion_positive", diff.d[0] > 0.0f && diff.d[1] > 0.0f && diff.d[2] > 0.0f);
    check("red_diffuses_furthest", diff.d[0] > diff.d[1] && diff.d[1] > diff.d[2]);
    check("albedo_ordered", diff.albedo[0] > diff.albedo[1] && diff.albedo[1] > diff.albedo[2]);

    Anisotropy an;
    check("aniso_ok", anisotropy(&skin, &diff, &an) == 0);
    check("normal_shorter_than_tangent", an.d_n[0] < an.d_t[0]);
    check("kappa_in_range", an.kappa > 0.0f && an.kappa < 1.0f);
    check("kappa_channel_ratio_constant",
          fabsf((an.d_n[0] / an.d_t[0]) - (an.d_n[2] / an.d_t[2])) < 1e-5f);

    /* kappa is fixed by the material: scaling scattering and absorption
       together leaves both the albedo and the ior term unchanged */
    float kappa_ref = an.kappa;
    for (int i = 0; i < 3; i++) {
        Material m = skin;
        float scale = 0.25f + 1.0f * (float)i; /* 0.25, 1.25, 2.25 */
        for (int c = 0; c < 3; c++) { m.sigma_s[c] *= scale; m.sigma_a[c] *= scale; }
        Diffusion dd;
        Anisotropy aa;
        diffusion_lengths(&m, &dd);
        anisotropy(&m, &dd, &aa);
        check("kappa_material_constant", fabsf(aa.kappa - kappa_ref) < 1e-5f);
    }

    /* three diffusion distances for the red channel.  Scaling sigma_s' and
       sigma_a together by s scales d by 1/s, so every target keeps the same
       material and the same kappa. */
    float base_d = diff.d[0];
    float want[3] = { 0.5f, 1.5f, 4.0f };
    for (int i = 0; i < 3; i++) {
        float s = base_d / want[i];
        Material m = skin;
        for (int c = 0; c < 3; c++) { m.sigma_s[c] *= s; m.sigma_a[c] *= s; }

        Diffusion dd;
        Anisotropy aa;
        diffusion_lengths(&m, &dd);
        anisotropy(&m, &dd, &aa);
        check("kappa_same_all_distances", fabsf(aa.kappa - kappa_ref) < 1e-5f);

        float shift[3];
        for (int c = 0; c < 3; c++) shift[c] = dd.d[c] - dd.d[0];

        /* before: circular kernel with both axes equal to d.
           after:  ellipse with the long axis tangential, d_t, short axis normal. */
        float r_before = 0.0f, r_after_t = 0.0f, r_after_n = 0.0f;
        spot_radius(dd.d[0], dd.d[0], 0, &r_before);
        spot_radius(aa.d_t[0], aa.d_n[0], 0, &r_after_t);
        spot_radius(aa.d_t[0], aa.d_n[0], 1, &r_after_n);

        float s_before = 0.0f, s_after = 0.0f;
        edge_sharpness(dd.d[0], dd.d[0], &s_before);
        edge_sharpness(aa.d_t[0], aa.d_n[0], &s_after);

        /* independent references from the kernel geometry: the spot radius is
           a kernel axis.  For the edge, the ellipse's exponential factors by
           axis, and integrating the short (normal) axis out leaves an in-plane
           kernel exp(-r/d_t); a step blurred by exp(-r/L) has peak slope
           1/(pi L).  Hence S_ellipse / S_iso = d / d_t, i.e. the sharpening is
           set by how far the tangential axis contracted.  Deriving it from the
           measured circular value keeps the reference independent. */
        float ref_radius = dd.d[0] - aa.d_t[0];
        float ref_sharp = s_before * (dd.d[0] / aa.d_t[0] - 1.0f);

        float dr = r_before - r_after_t;
        float ds = s_after - s_before;
        float err_dr = fabsf(dr - ref_radius) / ref_radius;
        float err_ds = fabsf(ds - ref_sharp) / fabsf(ref_sharp);

        printf("diffusion=%.2fmm spot_before=%.3f spot_after=%.3f"
               " (tangent %.3f, normal %.3f) dr=%.3fmm\n",
               want[i], r_before, r_after_t, r_after_t, r_after_n, dr);
        printf("  colour_shift_rgb=%+.3f,%+.3f,%+.3fmm kappa=%.3f d_t=%.3f d_n=%.3f\n",
               shift[0], shift[1], shift[2], aa.kappa, aa.d_t[0], aa.d_n[0]);
        printf("  sharp_before=%.4f sharp_after=%.4f ds=%.4f/mm\n",
               s_before, s_after, ds);
        printf("  err_dr=%.1f%% err_ds=%.1f%% (limit 20%%)\n",
               100.0f * err_dr, 100.0f * err_ds);

        check("spot_shrinks", dr > 0.0f);
        check("edge_sharpens", ds > 0.0f);
        check("radius_diff_error_under_20pct", err_dr < 0.20f);
        check("sharpness_diff_error_under_20pct", err_ds < 0.20f);
        check("radius_diff_matches_kernel", relerr_under(dr, ref_radius, 1e-3f));
        check("sharpness_diff_matches_kernel", relerr_under(ds, ref_sharp, 1e-3f));
        check("long_axis_tangential", r_after_t > r_after_n);
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

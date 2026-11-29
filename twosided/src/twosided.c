/* twosided: the brightness seam at the rim of a double-sided thin sheet.

   Story. A flake is shaded double-sided: the normal is flipped to face the
   viewer, N' = (N.V < 0) ? -N : N, so the back is lit like a front instead
   of going black. At the rim the two sides meet: the front shades with N,
   the back with -N, and the two normals differ by theta (pi for a sheet with
   parallel faces). The normal therefore has to turn by theta somewhere, and
   it does so over the rim's projected width w = d |sin beta|. Spread over w,
   the jump per pixel is

       J = A * sin(atan(theta * p / (w * A))),

   where A is the pointwise jump: sin theta while the two normals are less
   than a right angle apart, 1 beyond that. J saturates at A when the rim is
   narrower than a pixel (a line) and falls off as theta p / w when it is
   much wider (a bevel). Fixing a jump budget Jstar fixes a rim width

       Wstar = theta * p * sqrt(1 - (Jstar/A)^2) / Jstar   (0 when A <= Jstar)

   which depends on the pixel footprint, not on the thickness; the thickness
   only decides how much of that width the geometry already provides. The
   treatment is one uniform turn of the normal over the rim (equal angular
   steps), shaded with the interpolated normal and never flipped again.

   The self-test checks the pointwise identity against a brute-force light
   sweep, the per-pixel model against an independent cross-section image of
   the turn (box pixels, dense quadrature), and the three thickness tiers. */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct { double x, y, z; } Vec3;

static Vec3 v3(double x, double y, double z) { Vec3 r = { x, y, z }; return r; }
static double vdot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static Vec3 vneg(Vec3 a) { return v3(-a.x, -a.y, -a.z); }

/* ---- part 1: the pointwise jump ---------------------------------------- */

/* Double-sided shading flips the normal to the viewer's side. */
static Vec3 facing_normal(Vec3 n, Vec3 v) {
    return vdot(n, v) < 0.0 ? vneg(n) : n;
}

/* Two-sided Lambert: brightness of a patch with normal n seen from v under
   light l.  The flip is what makes the back of a sheet visible at all. */
static double shade_two_sided(Vec3 n, Vec3 l, Vec3 v) {
    double c = vdot(facing_normal(n, v), l);
    return c > 0.0 ? c : 0.0;
}

/* Largest brightness difference the two sides can show over all light
   directions.  The per-direction difference is |N.L|; its maximum is
   sin(theta) while the two normals are less than a right angle apart, and 1
   beyond that (a light along N lights one side and leaves the other at
   zero).  For the pi flip of a straight two-sided sheet this is 1: the seam
   is a full-range on/off in the worst light no matter how it is treated. */
static double point_jump(double theta) {
    if (theta <= 0.0) return 0.0;
    if (theta >= M_PI * 0.5) return 1.0;
    return sin(theta);
}

/* ---- part 2: how wide the seam is on screen ---------------------------- */

/* Projected width of the rim: a side face of height d seen beta away from
   the sheet normal.  Head-on (beta = 0) the rim is edge-on and invisible;
   at beta = 90 deg it shows its full thickness. */
static double rim_width(double d, double beta) {
    if (d <= 0.0) return 0.0;
    return d * fabs(sin(beta));
}

/* Per-pixel jump.  The normal turns by theta over the rim; one pixel covers
   a fraction p/w of it, i.e. an angle theta*p/w.  A pixel's brightness is a
   box average of the clamped cosine, and the largest step between adjacent
   pixel averages is A*sin(atan(x)), x = theta*p/(w*A): the `sin(atan())`
   is the saturation to the pointwise jump A for a rim narrower than a
   pixel (a line), and the 1/w falloff once the rim spans many pixels. */
static double pixel_jump(double theta, double d, double beta, double p) {
    double a = point_jump(theta);
    if (a <= 0.0) return 0.0;
    double w = rim_width(d, beta);
    if (w <= 0.0) return a;
    return a * sin(atan(theta * p / (w * a)));
}

/* ---- part 3: the edge treatment ---------------------------------------- */

/* Rim width needed to bring the per-pixel jump down to J.  Inverting
   J = A sin(atan(x)) gives x = (J/A)/sqrt(1-(J/A)^2) and hence
       W* = theta p sqrt(1 - (J/A)^2) / J.
   A <= J means even a zero-width seam stays inside the budget: no widening.
   Returns -1 for impossible inputs. */
static double rim_width_for(double theta, double p, double J) {
    if (!(theta > 0.0) || !(p > 0.0) || !(J > 0.0) || J > 1.0) return -1.0;
    double a = point_jump(theta);
    if (a <= J) return 0.0;
    double r = J / a;
    return theta * p * sqrt(1.0 - r*r) / J;
}

/* Sheet thickness whose own rim is already wide enough at angle beta:
   d sin(beta) = W*.  Thicker than this needs no added width. */
static double thickness_for(double theta, double beta, double p, double J) {
    double w = rim_width_for(theta, p, J);
    double s = fabs(sin(beta));
    if (w < 0.0 || s <= 0.0) return -1.0;
    return w / s;
}

/* Uniform turn: the normal at fraction t across the rim, rotating n by
   theta*t about a unit axis perpendicular to n (the rim's tangent).  At
   t = 0 this is the front normal, at t = 1 the back normal; equal steps in
   t are equal steps in angle, which is what minimises the largest change
   per pixel for a given rim width.  Concentrating the turn on a sharp lip
   (a flat side face with two hard edges) puts the whole theta back into one
   line and the jump returns to A. */
static Vec3 rim_normal(Vec3 n, Vec3 axis, double theta, double t) {
    double c = cos(theta * t), s = sin(theta * t);
    Vec3 kxv = v3(axis.y*n.z - axis.z*n.y,
                  axis.z*n.x - axis.x*n.z,
                  axis.x*n.y - axis.y*n.x);
    double kdv = vdot(axis, n);
    return v3(n.x*c + kxv.x*s + axis.x*kdv*(1.0 - c),
              n.y*c + kxv.y*s + axis.y*kdv*(1.0 - c),
              n.z*c + kxv.z*s + axis.z*kdv*(1.0 - c));
}

/* ---- independent reference --------------------------------------------- */

/* Cross-section image of the turn: the normal runs uniformly by theta over
   a rim of width w; a light whose in-plane component makes angle psi with
   the front normal gives brightness max(0, cos(phi - psi)) (two-sided
   Lambert: the far end of the turn has the back normal).  Pixels are boxes
   of width p, sampled with nq points.  Returns the largest adjacent-pixel
   step over light directions and pixel phases.  This shares no algebra with
   pixel_jump: only the picture of the rim does. */
static double measure_jump(double theta, double w, double p,
                           int npsi, int nph, int nq) {
    if (w <= 0.0) return point_jump(theta);
    double best = 0.0;
    int kmin = -3;
    int kmax = (int)(w / p) + 4;
    for (int i = 0; i < npsi; i++) {
        double psi = 2.0 * M_PI * ((double)i + 0.5) / (double)npsi;
        for (int j = 0; j < nph; j++) {
            double off = p * (double)j / (double)nph;
            double prev = 0.0;
            for (int k = kmin; k <= kmax; k++) {
                double x0 = (double)k * p + off;
                double sum = 0.0;
                for (int q = 0; q < nq; q++) {
                    double s = x0 + ((double)q + 0.5) * p / (double)nq;
                    double phi = s <= 0.0 ? 0.0 : (s >= w ? theta : theta * s / w);
                    double c = cos(phi - psi);
                    if (c > 0.0) sum += c;
                }
                double a = sum / (double)nq;
                if (k > kmin) {
                    double d = fabs(a - prev);
                    if (d > best) best = d;
                }
                prev = a;
            }
        }
    }
    return best;
}

/* ---- self test ---------------------------------------------------------- */

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}
static int close_to(double a, double b, double rel) {
    return fabs(a - b) <= rel * fabs(b);
}

/* the lab scene: a flake seen at 0.30 m through a 30 deg vertical lens on a
   1080-line image, tilted 60 deg away from the sheet normal */
#define DIST 0.30
#define FOV_DEG 30.0
#define IMG_H 1080.0
#define BETA_DEG 60.0
#define BUDGET 0.20
/* two decades of thickness: mica / plastic shard / glass plate */
static const double TIERS[3] = { 0.05e-3, 0.5e-3, 5.0e-3 };

int main(int argc, char** argv) {
    double p = 2.0 * DIST * tan(FOV_DEG * M_PI / 360.0) / IMG_H;
    double beta = BETA_DEG * M_PI / 180.0;
    double sb = fabs(sin(beta));
    double theta = M_PI;

    /* --- pointwise jump: identity vs a brute-force light sweep ---------- */
    {
        int ok = 1;
        const double degs[] = { 10.0, 45.0, 90.0, 120.0, 180.0 };
        for (unsigned t = 0; t < sizeof(degs)/sizeof(degs[0]); t++) {
            double th = degs[t] * M_PI / 180.0;
            double best = 0.0;
            int n = 20000;
            for (int i = 0; i < n; i++) {
                double psi = 2.0 * M_PI * ((double)i + 0.5) / (double)n;
                double d = fabs(fmax(0.0, cos(psi)) - fmax(0.0, cos(psi - th)));
                if (d > best) best = d;
            }
            if (!close_to(best, point_jump(th), 0.02)) ok = 0;
        }
        check("point_jump_matches_bruteforce", ok);
    }
    check("point_jump_pi_is_full", close_to(point_jump(M_PI), 1.0, 1e-12));
    check("point_jump_saturates_past_90", close_to(point_jump(120.0*M_PI/180.0), 1.0, 1e-12));
    check("point_jump_small_angle", close_to(point_jump(0.1), sin(0.1), 1e-9));
    check("point_jump_zero", point_jump(0.0) == 0.0);

    /* --- shading contract ---------------------------------------------- */
    {
        Vec3 n = v3(0.0, 0.0, 1.0);
        Vec3 front = v3(0.0, 0.0, 1.0), back = v3(0.0, 0.0, -1.0);
        Vec3 nf = facing_normal(n, front), nb = facing_normal(n, back);
        check("facing_front_keeps_n", vdot(nf, n) > 0.999);
        check("facing_back_flips_n", vdot(nb, n) < -0.999);
        check("shade_front_lit", close_to(shade_two_sided(n, front, front), 1.0, 1e-12));
        check("shade_back_dark_for_front_light",
              close_to(shade_two_sided(n, front, back), 0.0, 1e-12));
        check("shade_back_lit_for_back_light",
              close_to(shade_two_sided(n, back, back), 1.0, 1e-12));
    }

    /* --- rim geometry --------------------------------------------------- */
    check("rim_width_60deg", close_to(rim_width(2.0, beta), 2.0*sb, 1e-12));
    check("rim_width_zero_head_on", rim_width(2.0, 0.0) == 0.0);
    check("rim_width_zero_thickness", rim_width(0.0, beta) == 0.0);

    /* --- model limits ---------------------------------------------------- */
    check("pixel_jump_thin_is_a_line", close_to(pixel_jump(theta, 1e-9, beta, p), 1.0, 1e-3));
    {
        double d = 10.0;                       /* rim dozens of pixels wide */
        double w = rim_width(d, beta);
        check("pixel_jump_thick_falls_as_1_over_d",
              close_to(pixel_jump(theta, d, beta, p) / (theta*p/w), 1.0, 0.01));
    }
    {
        int ok = 1;
        double prev = 2.0;
        for (int i = 0; i < 40; i++) {
            double d = 1e-5 * pow(10.0, i * 0.25);
            double j = pixel_jump(theta, d, beta, p);
            if (!(j < prev)) ok = 0;
            prev = j;
        }
        check("pixel_jump_decreases_with_thickness", ok);
    }
    check("pixel_jump_grows_with_pixel", pixel_jump(theta, 0.5e-3, beta, 2*p) >
                                         pixel_jump(theta, 0.5e-3, beta, p));

    /* --- required width and thickness threshold -------------------------- */
    {
        double w = rim_width_for(theta, p, BUDGET);
        check("width_for_20pct", close_to(w, M_PI*p*sqrt(1.0 - BUDGET*BUDGET)/BUDGET, 1e-12));
        check("width_for_roundtrip",
              close_to(pixel_jump(theta, w/sb, beta, p), BUDGET, 1e-9));
        double dstar = thickness_for(theta, beta, p, BUDGET);
        check("thickness_for_roundtrip",
              close_to(rim_width(dstar, beta), w, 1e-12));
        check("thickness_threshold_2p6mm", close_to(dstar*1e3, 2.646, 0.02));
        check("width_zero_when_budget_above_point_jump",
              rim_width_for(M_PI/3.0, p, 0.9) == 0.0);
        check("width_rejects_bad_budget", rim_width_for(theta, p, 0.0) < 0.0);
    }

    /* --- model vs independent reference over the whole parameter plane --- */
    {
        const double degs[] = { 10.0, 45.0, 90.0, 135.0, 180.0 };
        const double wps[] = { 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0 };
        double worst = 0.0;
        for (unsigned t = 0; t < sizeof(degs)/sizeof(degs[0]); t++) {
            double th = degs[t] * M_PI / 180.0;
            for (unsigned r = 0; r < sizeof(wps)/sizeof(wps[0]); r++) {
                double w = wps[r] * p;
                double jm = pixel_jump(th, w / sb, beta, p);
                double jr = measure_jump(th, w, p, 60, 8, 8);
                double e = jr > 0.0 ? fabs(jm - jr) / jr : 0.0;
                if (e > worst) worst = e;
            }
        }
        printf("model_worst_error=%.4f\n", worst);
        check("model_within_20pct", worst <= 0.20);
    }

    /* --- the treatment: uniform turn, endpoints and step size ------------ */
    {
        Vec3 n = v3(0.0, 0.0, 1.0), axis = v3(1.0, 0.0, 0.0);
        int m = 16;
        Vec3 prev = rim_normal(n, axis, theta, 0.0);
        check("rim_normal_starts_front", vdot(prev, n) > 0.999999);
        double max_step = 0.0, len_err = 0.0;
        for (int i = 1; i <= m; i++) {
            Vec3 cur = rim_normal(n, axis, theta, (double)i / (double)m);
            double len = sqrt(vdot(cur, cur));
            if (fabs(len - 1.0) > len_err) len_err = fabs(len - 1.0);
            double c = vdot(prev, cur) / (sqrt(vdot(prev,prev))*sqrt(vdot(cur,cur)));
            if (c > 1.0) c = 1.0;
            if (c < -1.0) c = -1.0;
            double step = acos(c);
            if (step > max_step) max_step = step;
            prev = cur;
        }
        check("rim_normal_unit", len_err < 1e-9);
        check("rim_normal_ends_back", vdot(prev, n) < -0.999999);
        check("rim_normal_uniform_steps", close_to(max_step, theta / m, 1e-6));
    }

    /* --- three tiers ------------------------------------------------------ */
    double W = rim_width_for(theta, p, BUDGET);
    double dstar = thickness_for(theta, beta, p, BUDGET);
    printf("\ntier  d(mm)   w(mm)   w/p     J       Jref    err     W*(mm)  add(mm)  x      verdict\n");
    for (int i = 0; i < 3; i++) {
        double d = TIERS[i];
        double w = rim_width(d, beta);
        double jm = pixel_jump(theta, d, beta, p);
        double jr = measure_jump(theta, w, p, 120, 12, 16);
        double add = W - w > 0.0 ? W - w : 0.0;
        const char* verdict = w >= W ? "free" : "widen";
        printf("%d     %6.3f  %7.4f  %6.3f  %.4f  %.4f  %+5.1f%%  %6.4f  %6.4f  %5.1f  %s\n",
               i + 1, d*1e3, w*1e3, w/p, jm, jr,
               jr > 0.0 ? (jm - jr)/jr*100.0 : 0.0,
               W*1e3, add*1e3, W/w, verdict);

        char name[64];
        snprintf(name, sizeof(name), "tier%d_jump_within_20pct", i + 1);
        check(name, jr > 0.0 && fabs(jm - jr)/jr <= 0.20);
        snprintf(name, sizeof(name), "tier%d_above_threshold", i + 1);
        check(name, (d >= dstar) == (i == 2));
    }
    check("tier1_is_a_line", pixel_jump(theta, TIERS[0], beta, p) > 0.95);
    check("tier2_is_a_band",
          pixel_jump(theta, TIERS[1], beta, p) > BUDGET &&
          pixel_jump(theta, TIERS[1], beta, p) < 0.8);
    check("tier3_already_spread", pixel_jump(theta, TIERS[2], beta, p) < BUDGET);

    /* widening tier 1 to W* must actually hit the budget on the reference */
    {
        double before = measure_jump(theta, rim_width(TIERS[0], beta), p, 120, 12, 16);
        double after = measure_jump(theta, W, p, 120, 12, 16);
        printf("tier1_before=%.4f tier1_at_Wstar=%.4f\n", before, after);
        check("treatment_cuts_tier1", after <= BUDGET*1.2);
        check("treatment_is_a_real_reduction", after < 0.5 * before);
    }

    printf("all_ok=%d\n", failures == 0);
    (void)argc; (void)argv;
    return failures == 0 ? 0 : 1;
}

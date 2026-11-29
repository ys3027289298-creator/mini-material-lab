/* toon: cel lighting quantization with a parameterized transition band.

   The quantizer is a single expression with softness lambda in [0, 1]:

     q(s) = 1/(N-1) * sum_{j=0}^{N-2} smoothstep((s - b_j + h) / (2h))
     b_j  = (j + 0.5) / (N-1),   h = lambda / (2 * (N-1))

   lambda = 0 -> hard staircase with N bands (transition width 0)
   lambda = 1 -> fully smooth C1 ramp (transitions tile the whole band)
   in between -> sharp edges of finite width W = lambda / (N-1)

   s is a lighting scalar in [0, 1] (e.g. N.L).  Near the terminator
   d(cos theta) = -sin theta d(theta) ~= -d(theta), so a width in s is
   approximately the width in radians of lighting angle.
*/
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

static float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

/* smoothstep on [0,1], flat outside */
static float smoothstep01(float t) {
    if (t <= 0.0f) return 0.0f;
    if (t >= 1.0f) return 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

/* quantize a lighting scalar into N bands with transition softness lambda */
static int toon_quantize(float s, int bands, float lambda, float* out) {
    if (!out) return -1;
    if (bands < 2) return -1;
    if (lambda < 0.0f || lambda > 1.0f) return -1;
    s = clampf(s, 0.0f, 1.0f);
    float spacing = 1.0f / (float)(bands - 1);
    if (lambda == 0.0f) {
        int k = (int)floorf(s * (float)(bands - 1) + 0.5f);
        if (k > bands - 1) k = bands - 1;
        *out = (float)k * spacing;
        return 0;
    }
    float h = 0.5f * lambda * spacing;
    float acc = 0.0f;
    for (int j = 0; j < bands - 1; j++) {
        float b = ((float)j + 0.5f) * spacing;
        acc += smoothstep01((s - (b - h)) / (2.0f * h));
    }
    *out = acc * spacing;
    return 0;
}

/* width of one transition band, in units of the lighting scalar s */
static int toon_transition_width(int bands, float lambda, float* out) {
    if (!out) return -1;
    if (bands < 2) return -1;
    if (lambda < 0.0f || lambda > 1.0f) return -1;
    *out = lambda / (float)(bands - 1);
    return 0;
}

/* screen-space speed at which an iso-s value (a band edge) slides, px/s.
   light_rate is d(s)/dt at the point, screen_grad is |grad_screen s|. */
static int toon_slide_speed(float light_rate, float screen_grad, float* out) {
    if (!out) return -1;
    if (light_rate < 0.0f) return -1;
    if (screen_grad <= 0.0f) return -1;
    *out = light_rate / screen_grad;
    return 0;
}

typedef struct {
    int bands;
    float lambda_percept;   /* floor set by the perceptibility/AA pixel width */
    float lambda_slide;     /* floor set by the per-frame edge displacement */
    float lambda_chosen;    /* max of the two floors, capped by max_soft */
    float width_s;          /* transition width in lighting-scalar units */
    float width_deg;        /* same width as angle near the terminator */
    float width_px;         /* transition width in screen pixels */
    float slide_px_s;       /* edge sliding speed, pixels/second */
    float slide_px_frame;   /* edge displacement per rendered frame */
    float soft_fraction;    /* fraction of a band spent in transition (lambda) */
    float flat_fraction;    /* fraction of a band that stays flat (1 - lambda) */
    float toon_loss;        /* soft-fraction increase caused by slide widening */
    int feasible;           /* both floors fit under max_soft */
} ToonReport;

/* Pick the transition width from the two lower bounds, cap it at the
   toon-feel ceiling, and report the resulting geometry. */
static int toon_plan(int bands, float screen_grad, float light_rate,
                     float frame_time, float min_pixels, float max_soft,
                     ToonReport* out) {
    if (!out) return -1;
    if (bands < 2) return -1;
    if (screen_grad <= 0.0f || light_rate < 0.0f) return -1;
    if (frame_time <= 0.0f || min_pixels <= 0.0f) return -1;
    if (max_soft <= 0.0f || max_soft > 1.0f) return -1;

    float spacing = 1.0f / (float)(bands - 1);
    /* a transition narrower than min_pixels aliases into visible banding */
    float lp = min_pixels * screen_grad / spacing;
    /* the edge must not move farther than its own width in one frame,
       otherwise the band is seen to jump: light_rate * dt <= W */
    float ls = light_rate * frame_time / spacing;
    float req = lp > ls ? lp : ls;
    int feasible = req <= max_soft;
    float chosen = req < max_soft ? req : max_soft;
    chosen = clampf(chosen, 0.0f, 1.0f);

    out->bands = bands;
    out->lambda_percept = lp;
    out->lambda_slide = ls;
    out->lambda_chosen = chosen;
    out->width_s = chosen * spacing;
    out->width_deg = out->width_s * 180.0f / M_PI;
    out->width_px = out->width_s / screen_grad;
    out->slide_px_s = light_rate / screen_grad;
    out->slide_px_frame = out->slide_px_s * frame_time;
    out->soft_fraction = chosen;
    out->flat_fraction = 1.0f - chosen;
    out->toon_loss = chosen > lp ? chosen - lp : 0.0f;
    out->feasible = feasible;
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static void report(float rate) {
    ToonReport r;
    if (toon_plan(4, 0.02f, rate, 1.0f / 60.0f, 1.0f, 0.3f, &r) != 0) return;
    printf("rate=%.1f bands=%d lambda=%.3f width_s=%.4f width_deg=%.2f "
           "width_px=%.2f slide_px_s=%.1f slide_px_frame=%.2f "
           "soft=%.0f%% flat=%.0f%% loss=+%.0f%% feasible=%d\n",
           rate, r.bands, r.lambda_chosen, r.width_s, r.width_deg,
           r.width_px, r.slide_px_s, r.slide_px_frame,
           r.soft_fraction * 100.0f, r.flat_fraction * 100.0f,
           r.toon_loss * 100.0f, r.feasible);
}

int main(void) {
    float q = 0.0f;

    /* hard staircase has exactly N levels */
    check("hard_ok", toon_quantize(0.9f, 4, 0.0f, &q) == 0 && fabsf(q - 1.0f) < 1e-5f);
    toon_quantize(0.0f, 4, 0.0f, &q);
    check("hard_bottom", q == 0.0f);
    toon_quantize(0.5f, 4, 0.0f, &q);
    check("hard_mid", fabsf(q - 2.0f / 3.0f) < 1e-5f);

    int distinct = 0;
    float last = -1.0f;
    for (int i = 0; i <= 400; i++) {
        toon_quantize((float)i / 400.0f, 5, 0.0f, &q);
        if (fabsf(q - last) > 1e-5f) { distinct++; last = q; }
    }
    check("band_count", distinct == 5);

    /* lambda = 0 reproduces the staircase away from boundaries */
    int match = 1;
    for (int i = 0; i <= 997; i++) {
        float s = ((float)i + 0.37f) / 997.0f;
        float expect = floorf(s * 3.0f + 0.5f) / 3.0f;
        toon_quantize(s, 4, 0.0f, &q);
        if (fabsf(q - expect) > 1e-5f) match = 0;
    }
    check("lambda0_is_staircase", match);

    /* nonzero lambda is continuous: adjacent fine samples never jump */
    float prev = 0.0f, maxjump = 0.0f;
    for (int i = 0; i <= 2000; i++) {
        toon_quantize((float)i / 2000.0f, 4, 0.2f, &q);
        if (i > 0 && fabsf(q - prev) > maxjump) maxjump = fabsf(q - prev);
        prev = q;
    }
    check("soft_continuous", maxjump < 0.01f);

    /* endpoints stay pinned for every lambda */
    int pinned = 1;
    for (int i = 0; i <= 10; i++) {
        float l = (float)i / 10.0f;
        toon_quantize(0.0f, 4, l, &q);
        if (fabsf(q) > 1e-5f) pinned = 0;
        toon_quantize(1.0f, 4, l, &q);
        if (fabsf(q - 1.0f) > 1e-5f) pinned = 0;
    }
    check("endpoints_pinned", pinned);

    /* lambda = 1: still monotone, but the flat plateau is gone */
    int monotone = 1;
    prev = -1.0f;
    for (int i = 0; i <= 1000; i++) {
        toon_quantize((float)i / 1000.0f, 4, 1.0f, &q);
        if (q < prev - 1e-6f) monotone = 0;
        prev = q;
    }
    check("lambda1_monotone", monotone);
    float lo = 0.0f, hi = 0.0f;
    toon_quantize(0.49f, 4, 1.0f, &lo);
    toon_quantize(0.51f, 4, 1.0f, &hi);
    check("lambda1_no_flat", hi - lo > 0.01f);
    /* .40/.44 sit inside one band; .49/.51 straddle the boundary at .5 */
    toon_quantize(0.40f, 4, 0.0f, &lo);
    toon_quantize(0.44f, 4, 0.0f, &hi);
    check("lambda0_flat", fabsf(hi - lo) < 1e-6f);

    /* transition width is lambda / (N-1) */
    float w = 0.0f;
    check("width_ok", toon_transition_width(4, 0.3f, &w) == 0 && fabsf(w - 0.1f) < 1e-5f);
    check("width_zero", toon_transition_width(4, 0.0f, &w) == 0 && w == 0.0f);
    check("width_scales", toon_transition_width(5, 0.2f, &w) == 0 && fabsf(w - 0.05f) < 1e-5f);
    check("width_bad_bands", toon_transition_width(1, 0.3f, &w) == -1);
    check("width_bad_lambda", toon_transition_width(4, 1.2f, &w) == -1);

    check("quant_bad_bands", toon_quantize(0.5f, 1, 0.2f, &q) == -1);
    check("quant_bad_lambda", toon_quantize(0.5f, 4, -0.1f, &q) == -1);

    /* sliding speed = light rate / screen gradient */
    float v = 0.0f;
    check("slide_ok", toon_slide_speed(4.0f, 0.02f, &v) == 0 && fabsf(v - 200.0f) < 1e-3f);
    toon_slide_speed(2.0f, 0.02f, &v);
    check("slide_proportional", fabsf(v - 100.0f) < 1e-3f);
    check("slide_bad_grad", toon_slide_speed(4.0f, 0.0f, &v) == -1);

    /* plan: 4 bands, 0.02 s/px, 60 fps, 1 px floor, 0.3 toon ceiling */
    ToonReport r;
    check("plan_ok", toon_plan(4, 0.02f, 4.0f, 1.0f / 60.0f, 1.0f, 0.3f, &r) == 0);
    check("plan_percept", fabsf(r.lambda_percept - 0.06f) < 1e-4f);
    check("plan_slide", fabsf(r.lambda_slide - 0.2f) < 1e-4f);
    check("plan_widened", fabsf(r.lambda_chosen - 0.2f) < 1e-4f);
    check("plan_feasible", r.feasible == 1);
    check("plan_width_px", fabsf(r.width_px - 3.3333f) < 1e-3f);
    check("plan_slide_frame", fabsf(r.slide_px_frame - 3.3333f) < 1e-3f);
    check("plan_loss", fabsf(r.toon_loss - 0.14f) < 1e-4f);
    check("plan_flat", fabsf(r.flat_fraction - 0.8f) < 1e-4f);

    /* slow lighting: perceptibility floor wins, no widening, no loss */
    toon_plan(4, 0.02f, 0.2f, 1.0f / 60.0f, 1.0f, 0.3f, &r);
    check("slow_not_widened", fabsf(r.lambda_chosen - 0.06f) < 1e-4f && r.toon_loss < 1e-6f);

    /* fast lighting: slide floor exceeds the toon ceiling -> capped, infeasible */
    toon_plan(4, 0.02f, 12.0f, 1.0f / 60.0f, 1.0f, 0.3f, &r);
    check("fast_capped", fabsf(r.lambda_chosen - 0.3f) < 1e-4f && r.feasible == 0);
    check("fast_jump_remains", r.slide_px_frame > r.width_px);

    /* chosen width is monotone in the light rate and stays above the pixel floor */
    float prev_lambda = -1.0f;
    int monotone_plan = 1, pixel_floor = 1;
    for (int i = 0; i <= 12; i++) {
        float rate = (float)i;
        if (toon_plan(4, 0.02f, rate, 1.0f / 60.0f, 1.0f, 0.3f, &r) != 0) { monotone_plan = 0; break; }
        if (r.lambda_chosen < prev_lambda - 1e-6f) monotone_plan = 0;
        prev_lambda = r.lambda_chosen;
        if (r.width_px < 1.0f - 1e-4f) pixel_floor = 0;
    }
    check("plan_monotone", monotone_plan);
    check("plan_pixel_floor", pixel_floor);

    check("plan_bad_bands", toon_plan(1, 0.02f, 4.0f, 1.0f / 60.0f, 1.0f, 0.3f, &r) == -1);
    check("plan_bad_grad", toon_plan(4, 0.0f, 4.0f, 1.0f / 60.0f, 1.0f, 0.3f, &r) == -1);
    check("plan_bad_ceiling", toon_plan(4, 0.02f, 4.0f, 1.0f / 60.0f, 1.0f, 1.5f, &r) == -1);

    printf("--- width plan (N=4, grad=0.02 s/px, 60 fps, 1 px floor, 0.30 ceiling) ---\n");
    report(0.2f);
    report(1.0f);
    report(4.0f);
    report(12.0f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

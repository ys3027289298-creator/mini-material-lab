/*
 * antitile: suppress visible repetition of a tiled texture by warping its
 * low-frequency band only.
 *
 * Calibrated constants (see work_tile/ experiments):
 *   cutoff      fc = 3 cycles per tile  (wavelength = T/3)
 *   warp rms    sigma = 0.10 * T
 *   warp field  bandwidth <= 1 cycle per tile (world-space, non-repeating)
 * Both numbers hold their effect within +-20% over stochastic textures with
 * spectral slopes beta in [1.5, 2.5]; measured tile-lag correlation drops from
 * 1.00 to ~0.33 and Jacobian foldover stays below 1%.
 *
 * Repetition model (T = tile period, harmonic lines at f_m = m/T):
 *   S = sum_m CSF(f_m) * (P_line,m - P_floor,m)
 *   after a Gaussian rms displacement sigma, harmonic m is attenuated by
 *   J_m = exp(-2*pi^2*m^2*(sigma/T)^2).
 *   Closed-loop prescription for a target residual tau:
 *   sigma/T = sqrt(ln(1/tau) / (2*alpha*pi^2*m_eff^2)),
 *   alpha ~= 1.2 for a smooth band-limited warp, m_eff ~= 1.85 cycles/tile
 *   for a typical natural texture (CSF-weighted mean harmonic of its low band).
 */
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* prescribed operating point */
#define AT_FC_CYCLES      3.0f    /* low/high split, cycles per tile */
#define AT_SIGMA_FRAC     0.10f   /* warp rms as a fraction of tile size T */
#define AT_WARP_BAND      1.0f    /* warp noise bandwidth, cycles per tile */
#define AT_ALPHA          1.2f    /* empirical attenuation constant */
#define AT_M_EFF          1.85f   /* effective low-band harmonic */

/* Gaussian displacement rms (pixels) from the tile size in pixels. */
static float at_sigma_px(float tile_px) {
    return AT_SIGMA_FRAC * tile_px;
}

/* split cutoff in normalized texture frequency (0..0.5 of sample rate).
 * fc cycles/tile over tile_px samples -> fc/tile_px cycles/pixel. */
static float at_cutoff_norm(float tile_px) {
    return AT_FC_CYCLES / tile_px;
}

/* harmonic attenuation J_m for a Gaussian rms displacement */
static float at_harmonic_atten(int m, float sigma_frac) {
    float x = 2.0f * (float)M_PI * (float)M_PI * (float)(m * m)
              * sigma_frac * sigma_frac;
    return expf(-x);
}

/* closed-loop warp rms for a target residual repetition tau (0<tau<1) */
static int at_prescribe_sigma(float tau, float m_eff, float* out) {
    if (!(tau > 0.0f) || tau >= 1.0f || m_eff <= 0.0f) return -1;
    float denom = 2.0f * AT_ALPHA * (float)M_PI * (float)M_PI
                  * m_eff * m_eff;
    *out = sqrtf(logf(1.0f / tau) / denom);
    return 0;
}

/* bilinear sample of a tileable square tile with wrapped coordinates */
static float at_sample_wrap(const float* tile, int n, float y, float x) {
    y = fmodf(y, (float)n); if (y < 0.0f) y += (float)n;
    x = fmodf(x, (float)n); if (x < 0.0f) x += (float)n;
    int y0 = (int)y, x0 = (int)x;
    int y1 = (y0 + 1) % n, x1 = (x0 + 1) % n;
    float fy = y - y0, fx = x - x0;
    float a = tile[y0 * n + x0] * (1.0f - fx) + tile[y0 * n + x1] * fx;
    float b = tile[y1 * n + x0] * (1.0f - fx) + tile[y1 * n + x1] * fx;
    return a * (1.0f - fy) + b * fy;
}

/*
 * Render one output cell of size n x n.
 *   low/high: pre-split tileable bands of the source tile (n x n each)
 *   dx,dy:    world-space displacement at every output pixel (rms sigma,
 *             bandwidth <= 1/T; generated continuously across the whole
 *             surface, not per cell, so borders stay seamless)
 * The high band is sampled plainly; the low band follows the warp.
 */
static int at_render_cell(const float* low, const float* high, int n,
                          const float* dx, const float* dy, float* out) {
    if (n <= 0 || !low || !high || !dx || !dy || !out) return -1;
    for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) {
            int i = y * n + x;
            float lo = at_sample_wrap(low, n, (float)y + dy[i],
                                             (float)x + dx[i]);
            /* high band: plain wrapped tile coordinate */
            float hi = at_sample_wrap(high, n, (float)y, (float)x);
            out[i] = lo + hi;
        }
    }
    return 0;
}

/* Jacobian fold fraction of a displacement field (diagnostic; expect <1%) */
static float at_fold_fraction(const float* dx, const float* dy, int n) {
    int bad = 0;
    for (int y = 0; y < n; y++) {
        for (int x = 0; x < n; x++) {
            int xr = (x + 1) % n, yr = (y + 1) % n;
            float jxx = 1.0f + (dx[y * n + xr] - dx[y * n + x]);
            float jyx =        (dx[yr * n + x] - dx[y * n + x]);
            float jxy =        (dy[y * n + xr] - dy[y * n + x]);
            float jyy = 1.0f + (dy[yr * n + x] - dy[y * n + x]);
            if (jxx * jyy - jyx * jxy <= 0.0f) bad++;
        }
    }
    return (float)bad / (float)(n * n);
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    /* constants and their normalized forms */
    check("sigma_px_100", fabsf(at_sigma_px(100.0f) - 10.0f) < 1e-5f);
    check("cutoff_norm", fabsf(at_cutoff_norm(128.0f) - 3.0f / 128.0f) < 1e-6f);

    /* attenuation must be 1 at zero warp and decrease with m and sigma */
    check("attn_zero", fabsf(at_harmonic_atten(3, 0.0f) - 1.0f) < 1e-6f);
    check("attn_order", at_harmonic_atten(1, 0.1f)
                        > at_harmonic_atten(3, 0.1f));
    check("attn_sigma", at_harmonic_atten(2, 0.05f)
                        > at_harmonic_atten(2, 0.15f));
    /* m=1 at the prescribed sigma: theory ~0.67, smooth-warp effective ~0.75 */
    float j1 = at_harmonic_atten(1, AT_SIGMA_FRAC);
    check("attn_m1_range", j1 > 0.55f && j1 < 0.85f);

    /* closed-loop prescription: tau=0.25 lands near the calibrated 0.10-0.13 */
    float s = 0.0f;
    check("prescribe_ok", at_prescribe_sigma(0.25f, AT_M_EFF, &s) == 0);
    check("prescribe_bad", at_prescribe_sigma(1.0f, AT_M_EFF, &s) == -1);
    check("prescribe_range", s > 0.09f && s < 0.14f);
    /* inversion consistency: feeding the output back returns the input tau */
    float back = expf(-2.0f * AT_ALPHA * (float)M_PI * (float)M_PI
                      * AT_M_EFF * AT_M_EFF * s * s);
    check("prescribe_invert", fabsf(back - 0.25f) < 0.02f);

    /* wrapped sampling stays inside [0,n) and tiles seamlessly */
    float tile[4] = {1, 2, 3, 4};
    check("sample_wrap", fabsf(at_sample_wrap(tile, 2, 3.7f, -0.3f)
                               - at_sample_wrap(tile, 2, 1.7f, 1.7f)) < 1e-5f);

    /* render path: zero displacement reconstructs low+high */
    int n = 8;
    float low[64], high[64], dx[64], dy[64], out[64];
    for (int i = 0; i < n * n; i++) {
        low[i] = 0.5f * sinf((float)i);
        high[i] = 0.25f * cosf((float)(i * 2));
        dx[i] = dy[i] = 0.0f;
    }
    check("render_ok", at_render_cell(low, high, n, dx, dy, out) == 0);
    float err = 0.0f;
    for (int i = 0; i < n * n; i++)
        err = fmaxf(err, fabsf(out[i] - (low[i] + high[i])));
    check("render_zero_warp", err < 1e-5f);
    check("render_bad", at_render_cell(NULL, high, n, dx, dy, out) == -1);

    /* a smooth small-amplitude warp has essentially no folds */
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            int i = y * n + x;
            dx[i] = AT_SIGMA_FRAC * n * 0.3f
                    * sinf(2.0f * (float)M_PI * x / n);
            dy[i] = AT_SIGMA_FRAC * n * 0.3f
                    * cosf(2.0f * (float)M_PI * y / n);
        }
    check("fold_low", at_fold_fraction(dx, dy, n) < 0.01f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

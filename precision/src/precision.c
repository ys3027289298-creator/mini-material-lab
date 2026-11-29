
/* precision: split shader parameters by storage precision across platforms.
 *
 * Mobile stores material parameters as 10-bit UNORM, desktop as 16-bit UNORM.
 * A parameter bands on a platform when its quantisation step (range width /
 * levels) exceeds the banding threshold TAU. Grouping is therefore a function
 * of platform bit depth b and parameter range width W:
 *
 *     group(W, b) = shared   if  W / 2^b <= TAU      (fits mobile 10-bit)
 *                 = desktop  otherwise               (10-bit bands, needs 16-bit)
 *
 * TAU is the 10-bit LSB (1/1024): the onset of banding. The boundary width
 * that just fits 10 bits is
 *
 *     W* = TAU * 2^10 = 1.0
 *
 * and it inverts back to the mobile bit depth:
 *
 *     b* = log2(W* / TAU) = 10.
 *
 * Desktop 16-bit then covers widths up to TAU * 2^16 = 64.0, i.e. 64x the
 * mobile range at the same banding floor; the widest catalogued parameter
 * (uv_scale, width 63) fits exactly there.
 */
#include <stdio.h>
#include <math.h>

#define TAU          (1.0 / 1024.0)   /* banding floor: one 10-bit LSB */
#define MOBILE_BITS  10
#define DESKTOP_BITS 16

typedef struct {
    const char* name;
    double lo, hi;
} Param;

/* Stored ranges. Width = hi - lo; the rule only looks at the width. */
static const Param params[] = {
    /* [0,1] controls: width 1.0, fit 10-bit, shared */
    { "base_color_r",      0.0,  1.0 },
    { "base_color_g",      0.0,  1.0 },
    { "base_color_b",      0.0,  1.0 },
    { "metallic",          0.0,  1.0 },
    { "roughness",         0.0,  1.0 },
    { "ao",                0.0,  1.0 },
    { "f0",                0.0,  1.0 },
    { "clearcoat",         0.0,  1.0 },
    { "transmission",      0.0,  1.0 },
    { "sheen",             0.0,  1.0 },
    { "emissive_ldr",      0.0,  1.0 },
    { "opacity",           0.0,  1.0 },
    { "specular_level",    0.0,  1.0 },
    { "layer_height",      0.0,  1.0 },
    { "layer_width",       0.0,  1.0 },
    { "fade_start",        0.0,  1.0 },
    { "fade_end",          0.0,  1.0 },
    { "detail_strength",   0.0,  1.0 },
    { "normal_strength",   0.0,  1.0 },
    /* signed / wide ranges: width > 1.0, band on 10-bit, desktop only */
    { "normal_x",         -1.0,  1.0 },
    { "normal_y",         -1.0,  1.0 },
    { "tangent_x",        -1.0,  1.0 },
    { "tangent_y",        -1.0,  1.0 },
    { "anisotropy",       -1.0,  1.0 },
    { "parallax_height",  -1.0,  1.0 },
    { "detail_gradient_x",-1.0,  1.0 },
    { "detail_gradient_y",-1.0,  1.0 },
    { "clearcoat_normal_x",-1.0, 1.0 },
    { "clearcoat_normal_y",-1.0, 1.0 },
    { "displacement",     -1.0,  1.0 },
    { "height_blend",     -1.0,  1.0 },
    { "ior",               1.0,  3.0 },
    { "bump_scale",        0.0,  4.0 },
    { "f0_scale",          1.0,  8.0 },
    { "power",             1.0, 16.0 },
    { "emissive_hdr",      0.0, 16.0 },
    { "uv_scale",          1.0, 64.0 },
};

#define N_PARAMS ((int)(sizeof(params) / sizeof(params[0])))

static double range_width(const Param* p) { return p->hi - p->lo; }

/* smallest bit depth whose step is within the banding floor */
static int min_bits(double width) {
    for (int b = 8; b <= 24; b++) {
        if (width / (double)(1u << b) <= TAU) return b;
    }
    return 0;
}

/* does a width fit at a given platform depth? */
static int fits(double width, int bits) {
    return width / (double)(1u << bits) <= TAU;
}

/* boundary width that just fits `bits`; inverts back to the depth */
static double boundary_width(int bits) { return TAU * (double)(1u << bits); }

/* inverse of boundary_width: recover the bit depth from a boundary width */
static double boundary_bits(double width) { return log2(width / TAU); }

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    /* boundary = range where 10-bit banding starts, back-solved from TAU */
    check("boundary_10_width", fabs(boundary_width(MOBILE_BITS) - 1.0) < 1e-12);
    check("boundary_10_bits",  fabs(boundary_bits(1.0) - 10.0) < 1e-9);
    check("boundary_16_width", fabs(boundary_width(DESKTOP_BITS) - 64.0) < 1e-9);
    check("boundary_16_bits",  fabs(boundary_bits(64.0) - 16.0) < 1e-9);

    /* inversion round-trips for each platform depth */
    check("invert_roundtrip_10", min_bits(boundary_width(10)) == 10);
    check("invert_roundtrip_16", min_bits(boundary_width(16)) == 16);

    /* step sizes at the boundary are exactly TAU */
    check("step_at_boundary_10", fabs(1.0 / (double)(1u << 10) - TAU) < 1e-15);
    check("step_at_boundary_16", fabs(64.0 / (double)(1u << 16) - TAU) < 1e-15);

    /* per-parameter examples */
    check("width1_fits_10",  fits(1.0, 10) == 1);
    check("width2_not_10",   fits(2.0, 10) == 0);
    check("width2_fits_16",  fits(2.0, 16) == 1);
    check("width63_fits_16", fits(63.0, 16) == 1);
    check("width65_not_16",  fits(65.0, 16) == 0);
    check("minbits_width1",  min_bits(1.0) == 10);
    check("minbits_width2",  min_bits(2.0) == 11);
    check("minbits_width16", min_bits(16.0) == 14);
    check("minbits_width63", min_bits(63.0) == 16);

    /* count the two groups two independent ways */
    int shared_a = 0, desktop_a = 0;
    int shared_b = 0, desktop_b = 0;
    for (int i = 0; i < N_PARAMS; i++) {
        double w = range_width(&params[i]);
        if (fits(w, MOBILE_BITS)) shared_a++; else desktop_a++;
        if (w <= boundary_width(MOBILE_BITS)) shared_b++; else desktop_b++;
    }
    check("methods_agree", shared_a == shared_b && desktop_a == desktop_b);
    check("counts_sum", shared_a + desktop_a == N_PARAMS);

    /* every desktop param is out of 10-bit reach but inside 16-bit reach */
    int desktop_ok = 1;
    for (int i = 0; i < N_PARAMS; i++) {
        double w = range_width(&params[i]);
        if (!fits(w, MOBILE_BITS) && !fits(w, DESKTOP_BITS)) desktop_ok = 0;
    }
    check("desktop_all_fit_16", desktop_ok);

    /* the two group counts agree within 20% */
    int lo = shared_a, hi = desktop_a;
    int mx = lo > hi ? lo : hi;
    double rel = mx ? (double)(hi > lo ? hi - lo : lo - hi) / (double)mx : 0.0;
    check("counts_within_20pct", rel <= 0.20);
    check("counts_low", lo == 19);
    check("counts_high", hi == 18);

    /* the 10-bit group is exactly the set whose min depth is <= 10 */
    int partition_ok = 1;
    for (int i = 0; i < N_PARAMS; i++) {
        double w = range_width(&params[i]);
        int low = fits(w, MOBILE_BITS);
        int shallow = min_bits(w) <= MOBILE_BITS;
        if (low != shallow) partition_ok = 0;
    }
    check("partition_minbits", partition_ok);

    /* report */
    printf("split_width=%.6f split_bits=%.6f desktop_width=%.6f tau=%.9f\n",
           boundary_width(MOBILE_BITS), boundary_bits(1.0),
           boundary_width(DESKTOP_BITS), TAU);
    printf("group_shared=%d group_desktop=%d rel_diff=%.4f\n", lo, hi, rel);
    for (int i = 0; i < N_PARAMS; i++) {
        double w = range_width(&params[i]);
        printf("param=%-18s width=%5.1f bits=%2d group=%s\n",
               params[i].name, w, min_bits(w),
               fits(w, MOBILE_BITS) ? "shared" : "desktop16");
    }

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

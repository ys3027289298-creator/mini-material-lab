/* vertexfmt: vertex stream bandwidth and vertex-colour quantisation banding. */
#include <stdio.h>
#include <math.h>

/* bytes one vertex costs for its colour + lightmap state, given float components */
static int vertex_bytes(int comps, int comp_bytes, int* out) {
    if (comps <= 0 || comp_bytes <= 0) return -1;
    *out = comps * comp_bytes;
    return 0;
}

/* levels of one unsigned normalised channel: b bits give 2^b steps */
static int quant_levels(int bits, float* out) {
    if (bits < 1 || bits > 24) return -1;
    *out = (float)(1u << bits);
    return 0;
}

/* colour band width in the same unit as span: one quantisation step across the span.
   Worst case is the full value range changing over the span; short gradients are wider. */
static int band_width(float span, int bits, float* out) {
    if (span <= 0.0f) return -1;
    float levels = 0.0f;
    if (quant_levels(bits, &levels) != 0) return -2;
    *out = span / levels;
    return 0;
}

/* Bits needed so one band never exceeds max_band across span.
   Need 2^b >= span / max_band, so b = ceil(log2(span / max_band)). */
static int required_bits(float span, float max_band, int* out) {
    if (span <= 0.0f || max_band <= 0.0f) return -1;
    double ratio = (double)span / (double)max_band;
    /* epsilon keeps exact powers of two from rounding up after float round-off */
    int b = (int)ceil(log2(ratio) - 1e-9);
    if (b < 1) b = 1;
    if (b > 24) return -2;
    *out = b;
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

/* ---- report: a concrete scene ---- */
/* 1 m quad, 1024-texel lightmap, so one texel is 0.977 mm.
   Vertex density across the mesh (vertices per metre) drives the triangle edge.
   Take a grid density rho; the edge is 1/rho and the span in texels is edge / texel_m. */
#define TEXELS 1024
#define QUAD_M 1.0f
#define TARGET_BAND_TEXELS 1.0f

#define N_DENSITY 7
static const float density[N_DENSITY] = { 64.0f, 32.0f, 16.0f, 8.0f, 4.0f, 2.0f, 1.0f };

static int report(void) {
    float texel_m = QUAD_M / (float)TEXELS;
    float texel_mm = texel_m * 1000.0f;
    float tgt_mm = texel_mm * TARGET_BAND_TEXELS;

    int b_free = 0, b_old = 0;
    vertex_bytes(4, 4, &b_free);   /* RG colour + lightmap UV */
    vertex_bytes(6, 4, &b_old);    /* RGBA colour + lightmap UV */

    printf("--- vertex formats (4 bytes per component) ---\n");
    printf("format A  RGBA colour + UV : %d comps = %d B/vertex\n", 6, b_old);
    printf("format B  RG colour   + UV : %d comps = %d B/vertex  (%d B freed)\n",
           4, b_free, b_old - b_free);
    printf("packed B  RG16 + UV16x2    : %d B/vertex  (16-bit colour, see depth below)\n", 4 + 4);
    printf("\n");

    printf("--- 8-bit band width vs vertex density (span = triangle edge) ---\n");
    printf("%8s %10s %12s %12s\n", "rho/m", "edge mm", "band mm", "band texels");
    for (int i = 0; i < N_DENSITY; i++) {
        float edge = QUAD_M / density[i];
        float band_mm = 0.0f, band_tx = 0.0f;
        band_width(edge, 8, &band_mm);
        band_width(edge / texel_m, 8, &band_tx);
        printf("%8.0f %10.1f %12.3f %12.2f\n", density[i], edge * 1000.0f, band_mm * 1000.0f, band_tx);
    }
    printf("\n");

    printf("--- required depth for band <= %.2f mm (%.0f texel) ---\n", tgt_mm, TARGET_BAND_TEXELS);
    printf("%8s %12s %10s %10s %10s\n", "rho/m", "span texels", "bits", "step mm", "band texels");
    for (int i = 0; i < N_DENSITY; i++) {
        float span_tx = (QUAD_M / density[i]) / texel_m;
        int bits = 0;
        if (required_bits(span_tx, TARGET_BAND_TEXELS, &bits) == 0) {
            float band_mm = 0.0f, band_tx = 0.0f;
            band_width(span_tx * texel_m, bits, &band_mm);
            band_width(span_tx, bits, &band_tx);
            printf("%8.0f %12.1f %10d %10.3f %10.2f\n",
                   density[i], span_tx, bits, band_mm * 1000.0f, band_tx);
        }
    }
    printf("\n");
    printf("Depth tracks the sparsest region (bottom row), not the average:\n");
    printf("a mesh averaging rho=8 needs 7 bits, but its sparsest region at rho=1\n");
    printf("needs 10 -- 3 bits are hidden by averaging.\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && argv[1][0] == 'r') return report();

    int b = 0;
    check("vtx_6comp_24B", vertex_bytes(6, 4, &b) == 0 && b == 24);
    check("vtx_4comp_16B", vertex_bytes(4, 4, &b) == 0 && b == 16);
    check("vtx_bad", vertex_bytes(0, 4, &b) == -1);

    float s = 0.0f;
    check("levels_8bit", quant_levels(8, &s) == 0 && s == 256.0f);
    check("levels_12bit", quant_levels(12, &s) == 0 && s == 4096.0f);
    check("levels_bad", quant_levels(0, &s) == -1);

    /* one quantisation step across a span, world units: 1 m over 256 levels */
    float band = 0.0f, band1 = 0.0f;
    check("band_1m_8bit", band_width(1.0f, 8, &band1) == 0 && fabsf(band1 * 1000.0f - 3.906f) < 0.01f);
    check("band_4m_8bit", band_width(4.0f, 8, &band) == 0 && fabsf(band * 1000.0f - 15.625f) < 0.01f);
    check("band_scales_with_span", fabsf(band - 4.0f * band1) < 1e-6f);
    check("band_shrinks_with_depth", band_width(4.0f, 10, &band) == 0 &&
                                     fabsf(band - 4.0f * band1 / 4.0f) < 1e-6f);
    check("band_bad_span", band_width(0.0f, 8, &band) == -1);

    /* screen/texel space: 1024-texel span at 8 bits */
    check("band_1024tex_8bit", band_width(1024.0f, 8, &band) == 0 && fabsf(band - 4.0f) < 1e-6f);

    /* required depth, span in texels, target band in texels */
    int bits = 0;
    check("bits_255", required_bits(255.0f, 1.0f, &bits) == 0 && bits == 8);
    check("bits_1023", required_bits(1023.0f, 1.0f, &bits) == 0 && bits == 10);
    check("bits_1024", required_bits(1024.0f, 1.0f, &bits) == 0 && bits == 10);
    check("bits_1025", required_bits(1025.0f, 1.0f, &bits) == 0 && bits == 11);
    check("bits_4096", required_bits(4096.0f, 1.0f, &bits) == 0 && bits == 12);
    check("bits_bad", required_bits(0.0f, 1.0f, &bits) == -1);

    /* doubling the edge costs one bit; the sparsest region sets the depth */
    int avg = 0, sparse = 0;
    required_bits(1024.0f, 1.0f, &avg);
    required_bits(4096.0f, 1.0f, &sparse);
    check("sparse_costs_more", sparse == avg + 2);
    check("roundtrip", band_width(4096.0f, sparse, &band) == 0 && band <= 1.0f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

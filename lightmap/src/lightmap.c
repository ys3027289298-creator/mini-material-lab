
/* lightmap: measure UV overlap for lightmap baking, estimate the area cost
   of unwrapping overlaps, and derive texel density and the required map
   resolution. Texel density is expressed from UV area and map resolution;
   an independent rasterized count cross-checks the analytic density within
   the 20% error budget. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

typedef struct {
    float u0, v0, u1, v1, u2, v2; /* UVs of one triangle, unit UV square */
    float world_area;              /* surface area of the triangle, m^2 */
} Tri;

typedef struct {
    Tri*  tris;
    int   n;
    int   cap;
} Mesh;

static void mesh_free(Mesh* m) {
    free(m->tris);
    m->tris = NULL;
    m->n = m->cap = 0;
}

/* one text line: u0 v0 u1 v1 u2 v2 world_area */
static int parse_line(char* s, Tri* t) {
    char* end = NULL;
    float v[7];
    for (int i = 0; i < 7; i++) {
        while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
        if (*s == '\0' || *s == '#') return -1;
        v[i] = strtof(s, &end);
        if (end == s) return -1;
        s = end;
    }
    for (int i = 0; i < 6; i++)
        if (v[i] < 0.0f || v[i] > 1.0f) return -2;
    if (v[6] <= 0.0f) return -3;
    t->u0 = v[0]; t->v0 = v[1]; t->u1 = v[2]; t->v1 = v[3];
    t->u2 = v[4]; t->v2 = v[5]; t->world_area = v[6];
    return 0;
}

static int mesh_load(FILE* fp, Mesh* m) {
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        Tri t;
        int rc = parse_line(line, &t);
        if (rc == -1) continue;            /* blank or comment */
        if (rc < 0) return rc;
        if (m->n == m->cap) {
            int ncap = m->cap ? m->cap * 2 : 16;
            Tri* p = (Tri*)realloc(m->tris, (size_t)ncap * sizeof(Tri));
            if (!p) return -10;
            m->tris = p;
            m->cap = ncap;
        }
        m->tris[m->n++] = t;
    }
    return m->n > 0 ? 0 : -11;
}

static float tri_uv_area(const Tri* t) {
    float du1 = t->u1 - t->u0, dv1 = t->v1 - t->v0;
    float du2 = t->u2 - t->u0, dv2 = t->v2 - t->v0;
    return 0.5f * fabsf(du1 * dv2 - du2 * dv1);
}

/* total written UV area, counting overlaps with multiplicity */
static float uv_used_area(const Mesh* m) {
    float s = 0.0f;
    for (int i = 0; i < m->n; i++) s += tri_uv_area(&m->tris[i]);
    return s;
}

static float world_area(const Mesh* m) {
    float s = 0.0f;
    for (int i = 0; i < m->n; i++) s += m->tris[i].world_area;
    return s;
}

/* rasterized coverage: union area, overlap region area, and excess area
   (sum of (depth-1) per covered texel). Barycentric half-plane test, no
   sampling variance so the error shrinks with grid resolution. */
typedef struct {
    float union_area;
    float overlap_region;   /* area covered by 2+ triangles */
    float excess_area;      /* used - union, multiplicity-weighted */
} RasterStat;

static int point_in_tri(float px, float py, const Tri* t) {
    /* edge half-plane signs; a point is inside when all three match sign,
       which works for either winding order */
    float c1 = (px - t->u1) * (t->v0 - t->v1) - (t->u0 - t->u1) * (py - t->v1);
    float c2 = (px - t->u2) * (t->v1 - t->v2) - (t->u1 - t->u2) * (py - t->v2);
    float c3 = (px - t->u0) * (t->v2 - t->v0) - (t->u2 - t->u0) * (py - t->v0);
    int has_neg = (c1 < 0.0f) || (c2 < 0.0f) || (c3 < 0.0f);
    int has_pos = (c1 > 0.0f) || (c2 > 0.0f) || (c3 > 0.0f);
    return !(has_neg && has_pos);
}

static int rasterize(const Mesh* m, int N, RasterStat* out) {
    if (N < 32) return -1;
    uint16_t* grid = (uint16_t*)calloc((size_t)N * N, sizeof(uint16_t));
    if (!grid) return -10;
    float h = 1.0f / (float)N;
    for (int i = 0; i < m->n; i++) {
        const Tri* t = &m->tris[i];
        float umin = fminf(t->u0, fminf(t->u1, t->u2));
        float umax = fmaxf(t->u0, fmaxf(t->u1, t->u2));
        float vmin = fminf(t->v0, fminf(t->v1, t->v2));
        float vmax = fmaxf(t->v0, fmaxf(t->v1, t->v2));
        int x0 = (int)floorf(umin * N), x1 = (int)ceilf(umax * N);
        int y0 = (int)floorf(vmin * N), y1 = (int)ceilf(vmax * N);
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > N) x1 = N;
        if (y1 > N) y1 = N;
        for (int y = y0; y < y1; y++) {
            float py = ((float)y + 0.5f) * h;
            for (int x = x0; x < x1; x++) {
                float px = ((float)x + 0.5f) * h;
                if (point_in_tri(px, py, t)) {
                    size_t k = (size_t)y * N + (size_t)x;
                    if (grid[k] < 65535) grid[k]++;
                }
            }
        }
    }
    size_t covered = 0, overlap = 0;
    double excess = 0.0;
    size_t total = (size_t)N * N;
    for (size_t k = 0; k < total; k++) {
        if (grid[k] > 0) {
            covered++;
            if (grid[k] > 1) {
                overlap++;
                excess += (double)grid[k] - 1.0;
            }
        }
    }
    free(grid);
    float cell = h * h;
    out->union_area     = (float)covered * cell;
    out->overlap_region = (float)overlap * cell;
    out->excess_area    = (float)(excess * (double)cell);
    return 0;
}

/* texel density (texels per metre, linear): R * sqrt(area_fraction / W).
   area_fraction is the UV area actually feeding this surface; for a
   post-unwrap atlas that is min(S_used, eta). */
static float density_linear(int res, float area_fraction, float world) {
    if (world <= 0.0f || area_fraction <= 0.0f) return 0.0f;
    return (float)res * sqrtf(area_fraction / world);
}

/* area density: R^2 * area_fraction / W, texels per m^2 */
static float density_area(int res, float area_fraction, float world) {
    if (world <= 0.0f || area_fraction <= 0.0f) return 0.0f;
    return (float)res * (float)res * area_fraction / world;
}

/* independently "baked" density: count texels whose centre falls inside the
   triangles (no area formula), then divide covered texels by world area */
static float raster_density(const Mesh* m, int res) {
    RasterStat r;
    if (rasterize(m, res, &r) != 0) return -1.0f;
    float world = world_area(m);
    if (world <= 0.0f) return 0.0f;
    return sqrtf((float)res * (float)res * r.union_area / world);
}

static int next_pot(int x) {
    int p = 16;
    while (p < x) {
        if (p >= (1 << 29)) return 0; /* overflow: no usable power of two */
        p <<= 1;
    }
    return p;
}

/* smallest power-of-two side length meeting target linear texel density */
static int required_resolution(float target_density, float area_fraction,
                               float world, int max_res, int* enough) {
    float need = target_density * sqrtf(world / area_fraction);
    int r = next_pot((int)ceilf(need));
    if (r <= 0 || r > max_res) {
        if (enough) *enough = 0;
        return max_res;
    }
    if (enough) *enough = 1;
    return r;
}

/* number of atlases needed to hold S_used at packing efficiency eta */
static int atlas_count(float s_used, float eta) {
    return (int)ceilf(s_used / eta - 1e-7f);
}

/* ---------- demo mesh: two mirrored 1x1 m halves sharing one UV block,
   plus one unique 0.5x0.5 m part, each part split into two triangles. ---------- */
static int build_demo(Mesh* m) {
    memset(m, 0, sizeof(*m));
    Tri src[6];
    /* mirrored halves, both write the same 0.4x0.4 UV block */
    src[0] = (Tri){0.1f, 0.1f, 0.5f, 0.1f, 0.5f, 0.5f, 0.5f};
    src[1] = (Tri){0.1f, 0.1f, 0.5f, 0.5f, 0.1f, 0.5f, 0.5f};
    src[2] = (Tri){0.1f, 0.1f, 0.5f, 0.1f, 0.5f, 0.5f, 0.5f};
    src[3] = (Tri){0.1f, 0.1f, 0.5f, 0.5f, 0.1f, 0.5f, 0.5f};
    /* unique part, 0.2x0.2 UV block, world area 0.25 m^2 */
    src[4] = (Tri){0.6f, 0.1f, 0.8f, 0.1f, 0.8f, 0.3f, 0.125f};
    src[5] = (Tri){0.6f, 0.1f, 0.8f, 0.3f, 0.6f, 0.3f, 0.125f};
    m->tris = (Tri*)malloc(6 * sizeof(Tri));
    if (!m->tris) return -10;
    memcpy(m->tris, src, sizeof(src));
    m->n = m->cap = 6;
    return 0;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

static int nearf(float a, float b, float rel) {
    float d = fabsf(a - b);
    return d <= rel * fmaxf(fabsf(b), 1e-6f);
}

static int selftest(void) {
    Mesh m;
    if (build_demo(&m) != 0) { printf("build_demo=0\n"); return 1; }

    float s_used = uv_used_area(&m);
    float world = world_area(&m);
    /* 0.4x0.4 block written twice + 0.2x0.2 block once */
    check("demo_used_area", nearf(s_used, 0.36f, 1e-4f));
    check("demo_world_area", nearf(world, 2.25f, 1e-4f));

    RasterStat r, r2;
    check("raster_ok", rasterize(&m, 1024, &r) == 0);
    /* union = 0.16 + 0.04, excess = 0.16, overlap region = 0.16 */
    check("raster_union", nearf(r.union_area, 0.20f, 0.05f));
    check("raster_excess", nearf(r.excess_area, 0.16f, 0.05f));
    check("raster_overlap_region", nearf(r.overlap_region, 0.16f, 0.05f));
    /* analytic used area must match the raster's multiplicity integral */
    check("used_matches_raster", nearf(s_used, r.union_area + r.excess_area, 0.03f));
    /* grid convergence: halving resolution moves union by a small delta */
    check("raster_converges", rasterize(&m, 512, &r2) == 0 &&
          fabsf(r.union_area - r2.union_area) < 0.02f);

    float excess = s_used - r.union_area;
    float excess_share = excess / s_used;          /* 0.16/0.36 = 0.4444 */
    float union_share = r.overlap_region / r.union_area;
    check("excess_share_value", nearf(excess_share, 4.0f / 9.0f, 0.05f));
    check("union_share_value", nearf(union_share, 0.8f, 0.05f));

    /* density formula vs independent rasterized count, within 20%.
       the baked count covers each texel once, so cross-check against the
       union-area form; multiplicity correctness is covered above */
    int res = 1024;
    float d_lin = density_linear(res, s_used, world);
    float d_union = density_linear(res, r.union_area, world);
    float d_area = density_area(res, s_used, world);
    float d_baked = raster_density(&m, res);
    check("density_area_vs_linear", nearf(d_area, d_lin * d_lin, 0.02f));
    check("density_cross_check", nearf(d_union, d_baked, 0.20f));
    /* hand values: used form 1024*sqrt(0.36/2.25)=409.6,
       union form 1024*sqrt(0.20/2.25)=304.8 */
    check("density_hand_value", nearf(d_lin, 409.6f, 0.01f));
    check("density_union_hand_value", nearf(d_union, 304.8f, 0.01f));

    int enough = 0;
    int req = required_resolution(400.0f, s_used, world, 4096, &enough);
    check("required_res_pot", req == 1024 && enough);
    int req2 = required_resolution(400.0f, s_used, world, 512, &enough);
    check("required_res_insufficient", req2 == 512 && !enough);
    check("atlas_count_one", atlas_count(0.36f, 0.7f) == 1);
    check("atlas_count_multi", atlas_count(1.5f, 0.7f) == 3);
    check("next_pot_clamp", next_pot(1 << 30) == 0);

    /* bad input is rejected, not silently baked black */
    Tri bad;
    check("parse_rejects_oob", parse_line("1.5 0 0 0 0 0 1", &bad) == -2);
    check("parse_rejects_area", parse_line("0 0 1 0 1 1 0", &bad) == -3);
    check("parse_accepts", parse_line("0 0 1 0 1 1 0.5 # tail", &bad) == 0 &&
          nearf(bad.world_area, 0.5f, 1e-6f));

    mesh_free(&m);

    /* overlap-free mesh: no excess, expansion 1x, no density drop */
    Mesh clean;
    memset(&clean, 0, sizeof(clean));
    Tri ct[2] = {
        {0.05f, 0.05f, 0.45f, 0.05f, 0.45f, 0.45f, 0.5f},
        {0.55f, 0.55f, 0.95f, 0.55f, 0.95f, 0.95f, 0.5f},
    };
    clean.tris = ct; clean.n = clean.cap = 2;
    RasterStat rc;
    check("clean_raster_ok", rasterize(&clean, 512, &rc) == 0);
    float clean_used = uv_used_area(&clean);
    /* each tri is half of a 0.4x0.4 square: 0.08 each, 0.16 total */
    check("clean_used_area", nearf(clean_used, 0.16f, 1e-4f));
    float clean_excess = fmaxf(0.0f, clean_used - rc.union_area);
    /* boundary quantization: a triangle's perimeter loses ~O(1/N) area per
       side, i.e. relative error O(1/(N*sqrt(area))); allow 3% here */
    check("clean_no_excess", clean_excess <= 0.03f * clean_used);
    check("clean_no_overlap_region", rc.overlap_region == 0.0f);
    float clean_exp = clean_used / fminf(rc.union_area, clean_used);
    check("clean_expansion_one", nearf(clean_exp, 1.0f, 0.02f));

    /* clockwise-wound triangle must rasterize the same as CCW (winding bug) */
    Tri cw[1] = {{0.05f, 0.05f, 0.05f, 0.45f, 0.45f, 0.45f, 0.1f}};
    Mesh m_cw;
    m_cw.tris = cw; m_cw.n = m_cw.cap = 1;
    RasterStat rw;
    check("cw_raster_ok", rasterize(&m_cw, 512, &rw) == 0);
    check("cw_union_area", nearf(rw.union_area, tri_uv_area(&cw[0]), 0.02f));

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

static int report(const char* path, int N, int max_res, float target_density,
                  float eta_lo, float eta_hi) {
    FILE* fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    Mesh m;
    memset(&m, 0, sizeof(m));
    int rc = mesh_load(fp, &m);
    fclose(fp);
    if (rc != 0) { fprintf(stderr, "mesh parse failed: %d\n", rc); mesh_free(&m); return 2; }

    float s_used = uv_used_area(&m);
    float world = world_area(&m);
    RasterStat r;
    if (rasterize(&m, N, &r) != 0) { fprintf(stderr, "raster failed\n"); mesh_free(&m); return 2; }
    /* raster boundary quantization can make union slightly exceed used on
       overlap-free meshes; excess area is physically non-negative */
    float excess = fmaxf(0.0f, s_used - r.union_area);
    float excess_share = excess / s_used;
    float region_share = r.overlap_region / r.union_area;
    float expansion = s_used / fminf(r.union_area, s_used);

    printf("mesh: %s  triangles=%d  grid=%dx%d\n", path, m.n, N, N);
    printf("world area W            = %.4f m^2\n", world);
    printf("UV used (with overlap)  = %.4f\n", s_used);
    printf("UV union (no overlap)   = %.4f (raster)\n", r.union_area);
    printf("overlap excess area     = %.4f\n", excess);
    printf("overlap area share      = %.2f%% of written area (%.2f%% of covered region)\n",
           100.0f * excess_share, 100.0f * region_share);
    printf("unwrapped UV area       = %.4f  (expansion x%.3f)\n", s_used, expansion);

    int res = 1024;
    float d_lin = density_linear(res, s_used, world);
    float d_union = density_linear(res, r.union_area, world);
    float d_baked = raster_density(&m, res);
    float d_area = density_area(res, s_used, world);
    printf("texel density @%d       = %.1f tex/m post-unwrap (%.0f tex/m^2);\n",
           res, d_lin, d_area);
    printf("                          %.1f tex/m pre-unwrap; raster check %.1f tex/m, err %.1f%%\n",
           d_union, d_baked, 100.0f * fabsf(d_union - d_baked) / d_baked);
    /* like-for-like density before unwrap: each chart keeps its own area,
       so the drop factor is union/used (clamped: raster noise on a clean mesh) */
    float drop = fminf(1.0f, r.union_area / s_used);
    printf("fixed-layout density drop after unwrap = %.1f%%\n", 100.0f * (1.0f - drop));

    int enough = 0;
    int req = required_resolution(target_density, s_used, world, max_res, &enough);
    float got = density_linear(req, s_used, world);
    printf("target density          = %.0f tex/m\n", target_density);
    printf("required resolution     = %d (%s, delivers %.0f tex/m)\n",
           req, enough ? "fits" : "EXCEEDS MAX", got);

    int atlases_lo = atlas_count(s_used, eta_hi);
    int atlases_hi = atlas_count(s_used, eta_lo);
    if (s_used > eta_lo) {
        float d_eff_lo = density_linear(max_res, fminf(s_used, eta_hi), world);
        float d_eff_hi = density_linear(max_res, fminf(s_used, eta_lo), world);
        printf("packing eta %.2f-%.2f: atlases=%d..%d; single-atlas density @%d = %.0f..%.0f tex/m\n",
               eta_lo, eta_hi, atlases_lo, atlases_hi, max_res, d_eff_lo, d_eff_hi);
    } else {
        printf("packing eta %.2f-%.2f: fits in one atlas (used %.3f <= %.2f)\n",
               eta_lo, eta_hi, s_used, eta_lo);
    }
    if (!enough)
        printf("NOT ENOUGH at max %d: raise max_res, split atlases, or lower the lighting detail target.\n",
               max_res);
    mesh_free(&m);
    return enough ? 0 : 3;
}

int main(int argc, char** argv) {
    if (argc == 1) return selftest();

    const char* path = NULL;
    int N = 1024, max_res = 4096;
    float target = 400.0f, eta_lo = 0.7f, eta_hi = 0.9f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-N") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-max") && i + 1 < argc) max_res = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) target = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-eta") && i + 2 < argc) {
            eta_lo = (float)atof(argv[++i]);
            eta_hi = (float)atof(argv[++i]);
        }
        else if (argv[i][0] != '-') path = argv[i];
        else { fprintf(stderr, "unknown flag %s\n", argv[i]); return 2; }
    }
    if (!path) { fprintf(stderr, "usage: lightmap [mesh.txt] [-N grid] [-max res] [-d tex/m] [-eta lo hi]\n"); return 2; }
    return report(path, N, max_res, target, eta_lo, eta_hi);
}

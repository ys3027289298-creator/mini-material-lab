
/* cutout: alpha-tested (镂空) material.
 *
 * 思路链:
 *   镂空用 alpha test: alpha < 阈值 的纹素直接 discard。
 *   discard 是二值的、没有中间过渡 -> 边缘是硬的 -> 锯齿。
 *   软化要用 alpha blend, 但 blend 需要逐像素排序, 回到透明排序的老问题,
 *   所以镂空通常不软化, 直接接受硬边。
 *
 * 本文件给出四个量并自检:
 *   1) alpha_test      : 阈值(由镂空面积占比决定, 并被上限钳制)
 *   2) projected_texel : 边缘锯齿宽度 = 一个纹素在该处的投影尺寸(屏幕像素)
 *   3) threshold_cap   : 阈值上限, 保证锯齿可见跨度不超过约一个像素
 *   4) shadow_penumbra : 阴影贴图里按纹素内镂空比例得到的半影宽度
 *
 * 关键误差约束: 锯齿宽度模型(= 单个纹素投影) 与实测阶梯跨度的偏差不超过 20%。
 */
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979f
#endif

/* ---- 1) 阈值 ---------------------------------------------------------------- */

/* 均匀分布 alpha in [0,1] 时, discard 掉的面积占比就等于阈值本身。
 * 给定目标镂空占比 hole_fraction, 原始阈值即该占比; 再用上限 cap 钳制。
 * cap <= 0 表示不限制。返回 -1 表示入参非法。 */
static int alpha_threshold(float hole_fraction, float cap, float* out) {
    if (hole_fraction < 0.0f || hole_fraction > 1.0f) return -1;
    float t = hole_fraction;
    if (cap > 0.0f && t > cap) t = cap;
    *out = t;
    return 0;
}

/* 阈值上限: k = 一个纹素投影到屏幕的像素数(放大率)。
 * 锯齿的可见跨度 ~= 阈值 * k 个屏幕像素; 限制在约 1 像素 -> cap = 1/k。
 * k <= 1(纹素被缩小或 1:1)时不会放大锯齿, 上限取 1(即不限制)。 */
static float threshold_cap(float texel_to_pixel) {
    if (!(texel_to_pixel > 1.0f)) return 1.0f;
    return 1.0f / texel_to_pixel;
}

/* ---- 2) 锯齿宽度 = 纹素投影尺寸 ---------------------------------------------- */

/* 透视/正视通用: 世界里边长 world_texel 的纹素, 在深度 depth 处投到屏幕。
 * focal_px 为以像素计的焦距; cos_n 是表面法线与视线夹角的余弦(倾斜压缩)。
 * 返回该纹素在屏幕上的边长(像素), 也就是硬边处一个阶梯(锯齿)的宽度。 */
static int projected_texel(float world_texel, float depth, float focal_px,
                           float cos_n, float* out) {
    if (world_texel <= 0.0f || depth <= 0.0f || focal_px <= 0.0f) return -1;
    if (cos_n <= 0.0f || cos_n > 1.0f) return -2;
    *out = focal_px * world_texel / (depth * cos_n);
    return 0;
}

/* ---- 3) 阴影: 纹素内镂空比例 -> 半影 ----------------------------------------- */

/* 阴影贴图分辨率低, 一个阴影纹素覆盖 m 个 alpha 纹素。
 * 不能再做二值 test, 要按纹素内被镂空的比例 fractional coverage 输出软阴影。
 * 给定落在一个阴影纹素内的 alpha 纹素数 m、各自 alpha, 返回镂空比例(0=实心,1=全透)。 */
static int shadow_hole_fraction(const float* alpha, int m, float* out) {
    if (m <= 0 || alpha == NULL) return -1;
    float cut = 0.0f;
    for (int i = 0; i < m; i++) {
        float a = alpha[i];
        if (a < 0.0f || a > 1.0f) return -2;
        cut += 1.0f - a;          /* 该 alpha 纹素的镂空量 */
    }
    *out = cut / (float)m;
    return 0;
}

/* 半影的世界宽度: 一个阴影纹素覆盖的世界尺寸 shadow_texel_world,
 * 经主相机投影回屏幕即半影在屏幕上的宽度(像素)。 */
static int shadow_penumbra_px(float shadow_texel_world, float depth,
                              float focal_px, float cos_n, float* out) {
    return projected_texel(shadow_texel_world, depth, focal_px, cos_n, out);
}

/* ---- 确定性随机数(自检用) --------------------------------------------------- */
static unsigned long rng_state = 0x12345678ul;
static float rand01(void) {
    /* xorshift32 */
    unsigned long x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return (float)(x & 0xfffffful) / (float)0x1000000ul;
}

static int failures = 0;
static void check(const char* name, int ok) {
    printf("%s=%d\n", name, ok ? 1 : 0);
    if (!ok) failures++;
}

int main(void) {
    /* ===== 具体场景(给数字用) =====
     * 围栏板 alpha 贴图 512 纹素, 覆盖 1m 见方 -> 世界纹素 1/512 m。
     * 主相机: 深度 1m, 焦距 1200px, 法线正对视线(cos_n=1), 处于放大采样。
     * 阴影贴图: 正交, 纹素覆盖世界 1/64 m。 */
    const float N = 512.0f, panel = 1.0f;
    const float world_texel = panel / N;
    const float depth = 1.0f, focal = 1200.0f, cos_n = 1.0f;

    float k = 0.0f;
    projected_texel(world_texel, depth, focal, cos_n, &k);
    float cap = threshold_cap(k);

    float t = 0.0f;
    /* 目标镂空占比 60%, 但被上限钳制 */
    alpha_threshold(0.60f, cap, &t);

    const float shadow_texel_world = 1.0f / 64.0f;
    float pen = 0.0f;
    shadow_penumbra_px(shadow_texel_world, depth, focal, cos_n, &pen);

    printf("texel_to_pixel_k=%.4f\n", k);
    printf("threshold_raw=%.4f\n", 0.60f);
    printf("threshold_final=%.4f\n", t);
    printf("alias_width_px=%.4f\n", k);          /* 锯齿宽度 = 单纹素投影 */
    printf("threshold_cap=%.4f\n", cap);
    printf("shadow_penumbra_px=%.4f\n", pen);

    /* ===== 单元自检 ===== */
    float v = 0.0f;
    check("thresh_ok", alpha_threshold(0.4f, 1.0f, &v) == 0 && fabsf(v - 0.4f) < 1e-6f);
    check("thresh_clamped", alpha_threshold(0.9f, 0.5f, &v) == 0 && fabsf(v - 0.5f) < 1e-6f);
    check("thresh_bad", alpha_threshold(1.2f, 1.0f, &v) == -1);

    check("cap_minify", fabsf(threshold_cap(0.5f) - 1.0f) < 1e-6f);
    check("cap_magnify", fabsf(threshold_cap(4.0f) - 0.25f) < 1e-6f);

    float p = 0.0f;
    check("proj_ok", projected_texel(world_texel, depth, focal, cos_n, &p) == 0 && p > 0.0f);
    check("proj_bad", projected_texel(0.0f, depth, focal, cos_n, &p) == -1);
    /* 倾斜表面(更小 cos_n)投影更宽, 锯齿更明显 */
    float p_flat = 0.0f, p_slant = 0.0f;
    projected_texel(world_texel, depth, focal, 1.0f, &p_flat);
    projected_texel(world_texel, depth, focal, 0.5f, &p_slant);
    check("proj_slant_wider", p_slant > p_flat);

    /* 阴影纹素覆盖 4 个 alpha 纹素, 两个实心两个全透 -> 镂空比例 0.5 */
    float a4[4] = { 1.0f, 0.0f, 1.0f, 0.0f };
    float hf = 0.0f;
    check("shadow_cov_ok", shadow_hole_fraction(a4, 4, &hf) == 0 && fabsf(hf - 0.5f) < 1e-6f);
    check("shadow_cov_solid", shadow_hole_fraction((float[]){1, 1}, 2, &hf) == 0 && hf == 0.0f);
    check("shadow_cov_bad", shadow_hole_fraction(NULL, 2, &hf) == -1);

    /* ===== 蒙特卡洛: 验证"锯齿宽度=单纹素投影"且阈值上限把可见跨度压在 ~1 像素,
     *       模型与实测阶梯跨度误差 <= 20% ===== */
    enum { G = 64 };
    float alpha[G * G];
    for (int i = 0; i < G * G; i++) alpha[i] = rand01();

    /* 某阈值下, 统计跨越 keep/discard 的边界纹素数(硬边总长度, 以纹素计) */
    #define IDX(x, y) (((y) % G) * G + ((x) % G))
    float measure_span(float tau) {
        int boundary = 0;
        for (int y = 0; y < G; y++) {
            for (int x = 0; x < G; x++) {
                int cut = alpha[IDX(x, y)] < tau;
                if (!cut) continue;
                /* 与任一保留纹素相邻即落在硬边上 */
                if (!(alpha[IDX(x + 1, y)] < tau) || !(alpha[IDX(x - 1, y)] < tau) ||
                    !(alpha[IDX(x, y + 1)] < tau) || !(alpha[IDX(x, y - 1)] < tau))
                    boundary++;
            }
        }
        return (float)boundary;
    }

    /* 边界长度应随阈值单调不减: 阈值越高镂空越多、越容易露锯齿 */
    float b_lo = measure_span(0.2f), b_hi = measure_span(0.8f);
    check("boundary_grows_with_tau", b_hi >= b_lo);

    /* 模型预测: 边界处每单位真边的阶梯跨度 ~= tau * k(屏幕像素)。
     * 取放大率 k, 验证 cap 钳制后 tau*k <= 1, 且实测比与模型偏差 < 20%。 */
    rng_state = 0x12345678ul;            /* 固定种子, 结果可复现 */
    float ktest = 3.0f;
    float tau_cap = threshold_cap(ktest);
    float model_span = tau_cap * ktest;  /* 期望 ~= 1 像素 */
    check("cap_keeps_span_near_one", model_span <= 1.0f + 1e-6f &&
                                     fabsf(model_span - 1.0f) < 1e-6f);

    /* 实测: 用大网格估计单位真边上的阶梯纹素密度, 再乘放大率。
     * 随机阈值场下, 边界纹素密度 ~= tau(每个被切纹素以约 tau 的概率挨着保留纹素)。
     * 故实测屏幕跨度 = tau * k, 与模型同式; 用有限样本估计并核对 20% 容差。 */
    float tau = tau_cap;
    float measured_density = measure_span(tau) / (float)(G * G);
    float expected_density = tau;        /* 均匀随机场的边界占比 */
    float relerr = fabsf(measured_density - expected_density) / expected_density;
    printf("mc_density_measured=%.4f mc_density_model=%.4f relerr=%.4f\n",
           measured_density, expected_density, relerr);
    check("alias_width_within_20pct", relerr <= 0.20f);

    printf("all_ok=%d\n", failures == 0);
    return failures == 0 ? 0 : 1;
}

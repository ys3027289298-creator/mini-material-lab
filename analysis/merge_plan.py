#!/usr/bin/env python3
"""材质合并分析：相关性聚类 + 代价模型 + 传播比例。

模型设定：一个材质不是单个参数向量，而是一条参数序列——每个参数在
S 个控制点上取值(可理解为材质不同区域/层级的采样)，P 个参数共 P*S 维。

  1. 材质 i, j 参数序列 x_i, x_j (长度 L=P*S) 的协方差
       Cov(x_i, x_j) = 1/(L-1) * sum_l (x_il - mean_i)(x_jl - mean_j)
     相关系数 r_ij = Cov(x_i,x_j) / (sigma_i * sigma_j)
     (各参数量纲不同，先按参数在全体材质上做 z-score 再算)
  2. r_ij >= tau 才可合 -> 距离 d = 1 - r 上做平均联动凝聚聚类
  3. 代价模型 C(k) = N * o_bar(k) + k * M
       o_bar(k) = 每实例平均覆盖项数, M = 每类型管理成本(折算成覆盖项)
     argmin_k C(k) 为最优类型数，tau* 取对应合并距离间隙的中点
  4. 类型层参数 p 在类型 t 内: 覆盖率 w_tp = 覆盖该参数的实例占比,
     受影响(被传达)比例 rho_tp = 1 - w_tp。w > 0.5 时该参数下移到实例层。

仓库中没有真实材质数据，build_materials() 按 brdf/layers/detail 的
参数集合成 40 个材质(4 个潜在族)。换真实数据时替换该函数即可。
"""
import numpy as np

PARAMS = ["roughness", "metallic", "f0", "layerWeight", "layerWidth",
          "detailStrength", "fadeStart", "fadeEnd"]
P = len(PARAMS)
S = 12          # 每参数的控制点数, 参数序列长度 L = P*S

# 覆盖判定容差(物理单位): 实例参数均值与类型质心之差超过此值记一个覆盖项
TOL = np.array([0.06, 0.05, 0.03, 0.08, 0.02, 0.10, 0.8, 1.5])

MGMT = 10.0  # M: 每种类型的管理成本，折算成覆盖项数


def build_materials(seed=7, per_family=10):
    """4 个潜在族。族有共享的参数均值和序列形状；实例在均值上叠加偏移
    b (roughness/metallic 的 b 联动, 相关系数 +0.8)。detailStrength /
    fadeStart / fadeEnd 的实例偏移大——它们不是族的定义参数。"""
    rng = np.random.default_rng(seed)
    means = {
        "polished_metal": [0.15, 0.95, 0.90, 0.20, 0.05, 0.20, 2.0,  8.0],
        "brushed_metal":  [0.45, 0.85, 0.80, 0.50, 0.10, 0.50, 3.0, 12.0],
        "rough_dielec":   [0.80, 0.02, 0.04, 0.70, 0.15, 0.60, 4.0, 16.0],
        "glossy_dielec":  [0.30, 0.05, 0.05, 0.40, 0.08, 0.30, 2.5, 10.0],
    }
    beta = np.array([0.04, 0.03, 0.02, 0.04, 0.01, 0.15, 1.0, 2.5])  # 实例偏移
    cov_rm = [[0.04**2, 0.8 * 0.04 * 0.03],
              [0.8 * 0.04 * 0.03, 0.03**2]]          # roughness/metallic 联动
    s = np.arange(S)
    names, seqs, vals = [], [], []
    for fam, mu in means.items():
        mu = np.array(mu, dtype=float)
        amp = 0.3 * np.abs(mu) + 0.02                 # 族共享的序列形状
        phase = rng.uniform(0, 2 * np.pi, size=P)
        pattern = amp[:, None] * np.sin(2 * np.pi * s[None, :] / S
                                        + phase[:, None])
        b_rm = rng.multivariate_normal([0, 0], cov_rm, size=per_family)
        for k in range(per_family):
            b = rng.normal(0, beta)
            b[0], b[1] = b_rm[k]
            eps = rng.normal(0, 0.2 * beta[:, None], size=(P, S))
            seq = mu[:, None] + pattern + b[:, None] + eps
            names.append(fam)
            seqs.append(seq.ravel())
            vals.append(seq.mean(axis=1))   # 实例参数值 = 控制点均值
    return names, np.array(seqs), np.array(vals)


def corr_matrix(Z):
    """行与行之间的皮尔逊相关系数: r = Cov/(sigma_i sigma_j)。"""
    Zc = Z - Z.mean(axis=1, keepdims=True)
    s = Zc.std(axis=1, ddof=1)
    return (Zc @ Zc.T) / ((Z.shape[1] - 1) * np.outer(s, s))


def agglomerative(D):
    """平均联动凝聚聚类，返回 [(merge_dist, members), ...] 按合并顺序。"""
    n = D.shape[0]
    clusters = {i: [i] for i in range(n)}
    merges, next_id = [], n
    while len(clusters) > 1:
        ids = sorted(clusters)
        best = None
        for a_pos in range(len(ids)):
            for b_pos in range(a_pos + 1, len(ids)):
                ca, cb = clusters[ids[a_pos]], clusters[ids[b_pos]]
                d = D[np.ix_(ca, cb)].mean()
                if best is None or d < best[0]:
                    best = (d, ids[a_pos], ids[b_pos])
        d, a, b = best
        merged = clusters.pop(a) + clusters.pop(b)
        clusters[next_id] = merged
        merges.append((d, merged))
        next_id += 1
    return merges


def cut_at(merges, n, k):
    """重放前 n-k 次合并，得到 k 个簇。"""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx, (_, members) in enumerate(merges):
        if idx >= n - k:
            break
        root = find(members[0])
        for m in members[1:]:
            parent[find(m)] = root
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def silhouette(D, labels):
    n = D.shape[0]
    sil = np.zeros(n)
    for i in range(n):
        same = [j for j in range(n) if labels[j] == labels[i] and j != i]
        a = D[i, same].mean() if same else 0.0
        b = min(D[i, [j for j in range(n) if labels[j] == c]].mean()
                for c in set(labels) if c != labels[i])
        sil[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return sil.mean()


def main():
    names, SEQS, VALS = build_materials()
    n = SEQS.shape[0]
    print(f"材质数 N={n}, 参数数 P={P}, 控制点 S={S}, "
          f"序列长度 L={P * S}\n参数: {PARAMS}\n")

    # ---- 参数-参数相关(决定哪些参数应同层) ----
    Cp = np.corrcoef(VALS.T)
    print("参数间相关矩阵(跨 40 材质, 实例均值):")
    print("      " + " ".join(f"{p[:6]:>6}" for p in PARAMS))
    for i, p in enumerate(PARAMS):
        print(f"{p[:6]:>6}" + " ".join(f"{Cp[i, j]:+6.2f}" for j in range(P)))
    print(f"  r(roughness, metallic) = {Cp[0, 1]:+.2f}: "
          f"|r| 大 -> 同层; 族内联动方向 +0.8, 跨族为负, 判据用 |r|\n")

    # ---- 材质-材质相关(合并判据): 参数序列先按参数 z-score ----
    Z = SEQS.reshape(n, P, S)
    Z = (Z - Z.mean(axis=(0, 2), keepdims=True)) \
        / Z.std(axis=(0, 2), ddof=1, keepdims=True)
    R = corr_matrix(Z.reshape(n, P * S))
    D = 1.0 - R
    np.fill_diagonal(D, 0.0)

    same = [R[i, j] for i in range(n) for j in range(i + 1, n)
            if names[i] == names[j]]
    diff = [R[i, j] for i in range(n) for j in range(i + 1, n)
            if names[i] != names[j]]
    print(f"材质间相关: 同族均值 {np.mean(same):+.3f} "
          f"(区间 {min(same):+.2f}..{max(same):+.2f}), "
          f"异族均值 {np.mean(diff):+.3f} "
          f"(区间 {min(diff):+.2f}..{max(diff):+.2f})\n")

    merges = agglomerative(D)

    # 阈值扫描: t = 1-tau 以下发生合并, k = N - 已合并次数
    print("阈值扫描 (tau -> 类型数 k):")
    plateaus = []
    prev_k, start = None, None
    for tau in np.arange(0.05, 1.00, 0.01):
        k = n - sum(1 for d, _ in merges if d < 1 - tau)
        if k != prev_k:
            if prev_k is not None:
                plateaus.append((prev_k, start, prev_tau))
            prev_k, start = k, tau
        prev_tau = tau
    plateaus.append((prev_k, start, prev_tau))
    for k, t0, t1 in plateaus:
        if k <= 12:
            print(f"  tau in [{t0:.2f}, {t1:.2f}] -> k={k}")

    print("轮廓系数(诊断):")
    for k in range(2, 9):
        groups = cut_at(merges, n, k)
        labels = np.zeros(n, dtype=int)
        for c, g in enumerate(groups):
            labels[g] = c
        print(f"  k={k}: silhouette={silhouette(D, labels):.3f}")

    # ---- 代价模型 C(k) = N*o_bar(k) + k*M, 最优 k 由此决定 ----
    print(f"\n代价模型 C(k) = N*o_bar(k) + k*M,  M={MGMT:.0f}:")
    print(f"  {'k':>3} {'o_bar':>6} {'N*o_bar':>8} {'k*M':>6} {'C(k)':>8}")
    costs, obars = {}, {}
    for k in range(1, 13):
        groups = cut_at(merges, n, k)
        total_ov = 0
        for g in groups:
            cent = VALS[g].mean(axis=0)
            total_ov += int((np.abs(VALS[g] - cent) > TOL).sum())
        o_bar = total_ov / n
        obars[k] = o_bar
        costs[k] = total_ov + k * MGMT
        print(f"  {k:>3} {o_bar:>6.2f} {total_ov:>8d} {k*MGMT:>6.0f} "
              f"{costs[k]:>8.0f}")
    k_opt = min(costs, key=costs.get)
    lo = max((n * (obars[k_opt] - obars[k])) / (k - k_opt)
             for k in obars if k > k_opt)
    hi = min((n * (obars[k] - obars[k_opt])) / (k_opt - k)
             for k in obars if k < k_opt)
    print(f"  -> 最优类型数 k_opt={k_opt}  "
          f"(M 在 [{lo:.1f}, {hi:.1f}] 内结论不变)")

    # tau* = 最优 k 对应的合并距离间隙中点
    d_in = merges[n - k_opt - 1][0] if n - k_opt - 1 >= 0 else 0.0
    d_out = merges[n - k_opt][0]
    tau_star = 1.0 - (d_in + d_out) / 2
    plat = [p for p in plateaus if p[0] == k_opt]
    plat_s = f"[{plat[0][1]:.2f}, {plat[0][2]:.2f}]" if plat else "n/a"
    print(f"  -> 对应阈值 tau*={tau_star:.2f}  "
          f"(k={k_opt} 的平台区间 {plat_s})")

    # ---- 最优方案明细 ----
    groups = cut_at(merges, n, k_opt)
    print(f"\nk={k_opt} 时各类型明细:")
    demote_all = set()
    for c, g in enumerate(sorted(groups, key=lambda g: -len(g))):
        cent = VALS[g].mean(axis=0)
        ov = np.abs(VALS[g] - cent) > TOL          # |g| x P 布尔矩阵
        fam = names[g[0]]
        print(f"  类型{c} ({fam}, {len(g)} 实例): 覆盖项合计 {ov.sum()}, "
              f"每实例 {ov.sum() / len(g):.1f}")
        for p in range(P):
            w = ov[:, p].mean()                 # 覆盖率
            rho = 1.0 - w                       # 受影响(被传达)比例
            flag = ""
            if w > 0.5:
                flag = "  <- 下移实例层"
                demote_all.add(PARAMS[p])
            print(f"    {PARAMS[p]:<15} 覆盖率 w={w:.2f}  "
                  f"受影响比例 rho={rho:.2f}{flag}")
    print(f"\n需下移实例层的参数: {sorted(demote_all)}")


if __name__ == "__main__":
    main()

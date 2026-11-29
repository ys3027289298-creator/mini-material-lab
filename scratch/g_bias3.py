"""Decision-oriented summary: gamma threshold for a given bias budget.

Reference split:  G = G1(v) G1(l)          (current brdf.c)
Merged one-eval:  Gm = G1(v)  (view-merge; light-merge is the symmetric swap)
Exact identity (verified in g_bias2.py):
    rel(mv) = G1(l)^-1 - 1 = Lambda(l) / (1 + Lambda(l)) ... simplified via G1=1/(1+L)
Absolute bias:    G1(v) - G1(v) G1(l) = G1(v) * (1 - G1(l))
Only geometry where the term carries weight (n.v, n.l above a small floor).
"""
import math


def g1(ndx, alpha):
    a2 = alpha * alpha
    c = a2 + (1.0 - a2) * ndx * ndx
    return 2.0 * ndx / (ndx + math.sqrt(c))


# 1) G1(theta) tables: angle off-normal at which G1 crosses given levels
print("=== light elevation theta_l where G1 crosses levels (alpha sweep) ===")
print("alpha   G1=0.95 (5% budget)  G1=0.909 (10%)  G1=0.80 (25%)")
for a in (0.1, 0.25, 0.5, 0.75, 1.0):
    vals = {}
    for target in (0.95, 0.909, 0.80):
        hit = None
        for k in range(9000):
            th = k / 100.0  # degrees
            if g1(math.cos(math.radians(th)), a) <= target:
                hit = th
                break
        vals[target] = hit
    print(f"{a:5.2f}   {str(vals[0.95]):>18} {str(vals[0.909]):>15} {str(vals[0.80]):>15}")

# 2) worst in-plane configs: map theta_l threshold -> gamma for grazing view
print()
print("=== gamma threshold for 10% relative bias, grazing view theta_v=89 ===")
print("alpha   same-side gamma   opposite-side gamma")
tv = 89.0
for a in (0.1, 0.25, 0.5, 0.75, 1.0):
    th_l = None
    for k in range(9000):
        th = k / 100.0
        if g1(math.cos(math.radians(th)), a) <= 0.909:
            th_l = th
            break
    g_same = abs(tv - th_l)
    g_opp = tv + th_l
    print(f"{a:5.2f}   {g_same:14.1f}   {g_opp:17.1f}   (theta_l={th_l:.1f})")

# 3) symmetric retroreflection: v == l, absolute and relative bias vs elevation
print()
print("=== retroreflection v==l: split G1^2 vs merged G1 (alpha=0.5) ===")
a = 0.5
print("theta   G1      split      merged    rel%      abs bias")
for th in (0, 15, 30, 45, 60, 70, 80, 85, 89):
    g = g1(math.cos(math.radians(th)), a)
    print(f"{th:4d}  {g:6.4f}  {g*g:8.5f}  {g:8.5f}  {(1/g-1)*100:+7.1f}  {g-g*g:8.5f}")

# 4) peak absolute bias over the hemisphere for each alpha
print()
print("=== peak |absolute bias| of view-merge over hemisphere (grazing view tv=89) ===")
for a in (0.1, 0.25, 0.5, 0.75, 1.0):
    gv = g1(math.cos(math.radians(89)), a)
    best = (0, None)
    for k in range(9000):
        th = k / 100.0
        gl = g1(math.cos(math.radians(th)), a)
        ab = gv * (1 - gl)
        if ab > best[0]:
            best = (ab, th)
    print(f"alpha={a:4.2f}: peak abs bias {best[0]:.4f} at theta_l={best[1]:.1f} deg")

# 5) cost model: operations saved by one-eval merge
print()
print("=== op count per G1 call (from brdf.c smith_g1) ===")
print("per call: 1 sqrt, 1 div, ~6 mul/add -> merge saves exactly one such call per pixel-light pair")

# 6) sanity: exact product vs merged at a benign config
print()
print("=== benign config sanity (theta_v=30, theta_l=45, alpha=0.5) ===")
gv = g1(math.cos(math.radians(30)), 0.5)
gl = g1(math.cos(math.radians(45)), 0.5)
print(f"G1(v)={gv:.4f} G1(l)={gl:.4f} split={gv*gl:.5f} merged(v)={gv:.5f} "
      f"rel={(1/gl-1)*100:+.2f}%")

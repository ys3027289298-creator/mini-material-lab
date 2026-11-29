"""Bias of one-evaluation (merged) G2 vs per-direction split G2, Schlick-GGX Smith.

Reference (split, what brdf.c currently does):
    G_split = G1(n.v, a) * G1(n.l, a)
Merged (one evaluation):
    G_mv = G1(n.v, a)          # view-only masking, reuse for both
    G_ml = G1(n.l, a)          # light-only variant (symmetric case)
Pure stdlib so it runs under `python3 -I`.
"""
import math


def g1(ndx, alpha):
    a2 = alpha * alpha
    c = a2 + (1.0 - a2) * ndx * ndx
    return 2.0 * ndx / (ndx + math.sqrt(c))


def sweep(alpha, tv_deg=89.0):
    """Grazing view; sweep light elevation + azimuth. Return list of tuples."""
    tv = math.radians(tv_deg)
    cv, sv = math.cos(tv), math.sin(tv)
    rows = []
    for tl_deg in [x * 89.5 / 399 for x in range(400)]:
        tl = math.radians(tl_deg)
        cl, sl = math.cos(tl), math.sin(tl)
        for dp_deg in [x * 180.0 / 499 for x in range(500)]:
            dp = math.radians(dp_deg)
            cos_g = cv * cl + sv * sl * math.cos(dp)
            gamma = math.degrees(math.acos(max(-1.0, min(1.0, cos_g))))
            gv = g1(cv, alpha)
            gl = g1(cl, alpha)
            gs = gv * gl
            if gs > 1e-4:
                rows.append((gamma, gs, gv, gl, cl))
    return rows


def envelope(rows, want):
    """Max |rel bias| of given variant per 1-degree gamma bin."""
    env = {}
    for gamma, gs, gv, gl, cl in rows:
        gm = gv if want == "v" else gl
        rel = abs((gm - gs) / gs)
        b = int(gamma)
        env[b] = max(env.get(b, 0.0), rel)
    return sorted(env.items())


print("=== grazing view theta_v=89deg: max bias vs alpha ===")
for a in (0.1, 0.25, 0.5, 0.75, 1.0):
    rows = sweep(a)
    gv0 = g1(math.cos(math.radians(89)), a)
    mv = max(((abs((gv - gs) / gs), gamma, cl) for gamma, gs, gv, gl, cl in rows))
    ml = max(((abs((gl - gs) / gs), gamma, cl) for gamma, gs, gv, gl, cl in rows))
    print(f"a={a:4.2f}  G1(v)={gv0:.4f}")
    print(f"   merged G1(v): max rel {mv[0]*100:+7.1f}%  at gamma={mv[1]:5.1f} deg, n.l={mv[2]:.3f}")
    print(f"   merged G1(l): max rel {ml[0]*100:+7.1f}%  at gamma={ml[1]:5.1f} deg, n.l={ml[2]:.3f}")

print()
print("=== first gamma where bias envelope crosses 10/25/50%, merged G1(v), theta_v=89 ===")
for a in (0.25, 0.5, 0.75):
    env = envelope(sweep(a), "v")
    line = f"a={a:4.2f} "
    peak = max(v for _, v in env)
    for thr in (0.10, 0.25, 0.50):
        cross = [b for b, v in env if v >= thr]
        line += f" {int(thr*100)}%@{cross[0]:3d}deg" if cross else f" {int(thr*100)}%@never"
    line += f"  peak={peak*100:.1f}%"
    print(line)

print()
print("=== absolute G2 values at grazing, alpha=0.5, theta_v=89 ===")
a = 0.5
cv = math.cos(math.radians(89))
gv = g1(cv, a)
print(f"G1(v) = {gv:.4f}")
for tl in (0, 30, 60, 80, 89):
    cl = math.cos(math.radians(tl))
    gl = g1(cl, a)
    print(f"theta_l={tl:3d}  n.l={cl:.4f}  G_split={gv*gl:.5f}  G_merged(v)={gv:.5f}"
          f"  rel={(gv-gv*gl)/(gv*gl)*100:+7.1f}%  abs={gv-gv*gl:+.5f}")

print()
print("=== retroreflection v == l (gamma=0): split vs merged ===")
for a in (0.25, 0.5, 1.0):
    for tv in (0, 45, 80, 89):
        g = g1(math.cos(math.radians(tv)), a)
        print(f"a={a} tv={tv:3d}: split={g*g:.6f} merged={g:.6f} absdiff={g-g*g:+.2e}")
    print()

print("=== theta_v=60, alpha=0.5: max bias for comparison ===")
rows = sweep(0.5, tv_deg=60.0)
mv = max(abs((gv - gs) / gs) for _, gs, gv, gl, cl in rows)
print(f"max rel bias merged(v): {mv*100:.1f}%")

print()
print("=== analytic limit check: tv->90, merged(v) over-bias = 1/G1(l)-1, tl=60 a=0.5 ===")
for tv in (80, 85, 88, 89, 89.9):
    cv = math.cos(math.radians(tv))
    cl = math.cos(math.radians(60))
    gv, gl = g1(cv, 0.5), g1(cl, 0.5)
    print(f"tv={tv:5.1f}: measured rel={(gv-gv*gl)/(gv*gl)*100:6.1f}%  "
          f"limit 1/G1(l)-1={(1/gl-1)*100:6.1f}%")

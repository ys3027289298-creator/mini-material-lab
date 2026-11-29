"""Bias of merged (one-evaluation) G2 vs split G1(v)*G1(l), Schlick-GGX Smith.

Variants compared against the split reference G_split = G1(v)*G1(l):
  mv: G1(v)          view-only single eval
  ml: G1(l)          light-only single eval
  mm: (G1(v)+G1(l))/2  symmetric midpoint merge
Pure stdlib; run with `python3 -I`.
"""
import math


def g1(ndx, alpha):
    a2 = alpha * alpha
    c = a2 + (1.0 - a2) * ndx * ndx
    return 2.0 * ndx / (ndx + math.sqrt(c))


# ---------------- coplanar sweep: dp in {0, pi}, so gamma is a direct function of tl
def coplanar(alpha, tv_deg, dp_deg):
    tv = math.radians(tv_deg)
    dp = math.radians(dp_deg)
    cv, sv = math.cos(tv), math.sin(tv)
    out = []
    for tl_deg in [x * 89.0 / 200 for x in range(201)]:
        tl = math.radians(tl_deg)
        cl, sl = math.cos(tl), math.sin(tl)
        cos_g = cv * cl + sv * sl * math.cos(dp)
        gamma = math.degrees(math.acos(max(-1.0, min(1.0, cos_g))))
        gv, gl = g1(cv, alpha), g1(cl, alpha)
        gs = gv * gl
        if gs <= 1e-6:
            continue
        out.append((gamma, cl,
                    (gv - gs) / gs,
                    (gl - gs) / gs,
                    (0.5 * (gv + gl) - gs) / gs))
    return out


print("=== COPLANAR, theta_v=89, dp=180 (v and l on opposite sides of n) ===")
print(" gamma  n.l    G_split  rel% mv=G1(v)  ml=G1(l)  mm=midpoint")
for a in (0.5,):
    for gamma, cl, rv, rl, rm in coplanar(a, 89.0, 180.0):
        if int(gamma) % 5 == 0 or gamma < 2:
            cv = math.cos(math.radians(89))
            gs = g1(cv, a) * g1(cl, a)
            print(f"{gamma:5.1f} {cl:6.3f}  {gs:.5f}   {rv*100:+8.1f}  {rl*100:+8.1f}  {rm*100:+8.1f}")

print()
print("=== COPLANAR, theta_v=89, dp=0 (same side; gamma = |tl-tv|) ===")
print(" gamma  n.l    rel% mv      ml       mm")
for gamma, cl, rv, rl, rm in coplanar(0.5, 89.0, 0.0):
    if int(gamma) % 5 == 0 or gamma < 2:
        print(f"{gamma:5.1f} {cl:6.3f}  {rv*100:+8.1f}  {rl*100:+8.1f}  {rm*100:+8.1f}")

# ---------------- full hemisphere: max |bias| envelope per gamma bin
def envelope(alpha, tv_deg, variant):
    tv = math.radians(tv_deg)
    cv, sv = math.cos(tv), math.sin(tv)
    env = {}
    for i in range(180):
        tl = math.radians(i * 89.0 / 180 + 0.25)
        cl, sl = math.cos(tl), math.sin(tl)
        for j in range(360):
            dp = math.radians(j)
            cos_g = cv * cl + sv * sl * math.cos(dp)
            gamma = math.degrees(math.acos(max(-1.0, min(1.0, cos_g))))
            gv, gl = g1(cv, alpha), g1(cl, alpha)
            gs = gv * gl
            if gs <= 1e-6:
                continue
            if variant == "mv":
                rel = (gv - gs) / gs
            elif variant == "ml":
                rel = (gl - gs) / gs
            else:
                rel = (0.5 * (gv + gl) - gs) / gs
            b = int(gamma)
            env[b] = max(env.get(b, 0.0), abs(rel))
    return sorted(env.items())


print()
print("=== worst-case |bias| envelope over full hemisphere, theta_v=89 ===")
for a in (0.25, 0.5, 0.75):
    print(f"-- alpha={a}")
    for var in ("mv", "ml", "mm"):
        env = envelope(a, 89.0, var)
        peak_b, peak_v = max(env, key=lambda kv: kv[1])
        crosses = {}
        for thr in (0.05, 0.10, 0.25):
            hit = [b for b, v in env if v >= thr]
            crosses[thr] = hit[0] if hit else None
        print(f"  {var}: peak {peak_v*100:7.1f}% at gamma={peak_b:3d}  "
              f"5%@{crosses[0.05]}  10%@{crosses[0.10]}  25%@{crosses[0.25]}")

print()
print("=== same envelope, moderate view theta_v=60, alpha=0.5 ===")
for var in ("mv", "ml", "mm"):
    env = envelope(0.5, 60.0, var)
    peak_b, peak_v = max(env, key=lambda kv: kv[1])
    hit10 = [b for b, v in env if v >= 0.10]
    print(f"  {var}: peak {peak_v*100:6.1f}% at gamma={peak_b:3d}  10%@{hit10[0] if hit10 else None}")

# ---------------- analytic identity verification
print()
print("=== identity: rel(mv) = 1/G1(l) - 1 ; rel(ml) = 1/G1(v) - 1 ===")
for tv, tl, a in [(89, 60, 0.5), (80, 10, 0.25), (70, 70, 0.75)]:
    gv = g1(math.cos(math.radians(tv)), a)
    gl = g1(math.cos(math.radians(tl)), a)
    gs = gv * gl
    print(f"tv={tv} tl={tl} a={a}: mv measured={(gv-gs)/gs:+.6f} "
          f"formula={1/gl-1:+.6f} | ml measured={(gl-gs)/gs:+.6f} formula={1/gv-1:+.6f}")

# ---------------- gamma threshold for a 10% budget, in-plane opposite sides
print()
print("=== gamma where mv bias hits 10% (coplanar dp=180), for each alpha ===")
for a in (0.1, 0.25, 0.5, 0.75, 1.0):
    rows = coplanar(a, 89.0, 180.0)
    hit = next((gamma for gamma, cl, rv, rl, rm in rows if rv >= 0.10), None)
    # also the midpoint 10% crossing
    hitm = next((gamma for gamma, cl, rv, rl, rm in rows if rm >= 0.10), None)
    print(f"alpha={a:4.2f}: mv 10% at gamma={hit:5.1f} deg   mm 10% at gamma={hitm}")

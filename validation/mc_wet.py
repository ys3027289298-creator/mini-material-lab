"""Field check for the wet-roughness model in wet/src/wet.c.

1D height field of parabolic pits, depth d ~ lognormal(d50, sigma),
fixed footprint half-width a.  Water of level t fills every pit with
d <= t; a filled pit is removed (flat water at its rim).  The slope
variance of the field is measured and turned into an equivalent GGX
alpha by slope-variance matching:

    alpha_eq^2 = alpha_w^2 + (alpha_d^2 - alpha_w^2) * (sigma_t^2/sigma_0^2)

For a fixed-aspect pit family the slope variance of one pit is
proportional to d^2, so the filled fraction of slope variance is the
d^2-weighted (lognormal shifted by 2 sigma^2) CDF of the depth
distribution, which is exactly what wet.c uses.

This checks the model's own assumptions: pits fill flush, pits do not
interact, slope statistics carry the roughness.  It is not lab data.

Run: python3 validation/mc_wet.py
"""
import math
import numpy as np
from scipy.stats import norm

# --- same constants as wet.c
ALPHA_DRY = 0.50
ALPHA_WET = 0.030
D50 = 12.5
SIGMA = 0.55
Q_FILL = 0.995
KELVIN_A = 1.048          # nm, 2*gamma*Vm/(R*T) at 25 C
PORE_ASPECT = 0.60        # pit mouth radius / depth

D_FILL = D50 * math.exp(SIGMA * norm.ppf(Q_FILL))
A50 = PORE_ASPECT * D50


def film_thickness(rh, cos_theta=1.0):
    if rh <= 0.0 or cos_theta <= 0.0:
        return 0.0
    if rh >= 1.0:
        return float("inf")
    return KELVIN_A * cos_theta / math.log(1.0 / rh)


def filled_fraction(t):
    if t <= 0.0:
        return 0.0
    if t >= D_FILL:
        return 1.0
    s = (math.log(t / D50) - 2.0 * SIGMA * SIGMA) / SIGMA
    s_fill = (math.log(D_FILL / D50) - 2.0 * SIGMA * SIGMA) / SIGMA
    return min(1.0, max(0.0, norm.cdf(s) / norm.cdf(s_fill)))


def alpha_film(t):
    f = filled_fraction(t)
    return math.sqrt(ALPHA_WET ** 2 + (ALPHA_DRY ** 2 - ALPHA_WET ** 2) * (1.0 - f))


def boundary_thickness(theta):
    """Pinned spherical caps tile the surface: t*(theta)."""
    if theta <= 0.0:
        return 0.0
    if theta >= math.pi / 2:
        return float("inf")
    h = math.tan(theta / 2.0)
    return A50 / 6.0 * h * (3.0 + h * h)


def bead_slope_var(theta):
    """Area-weighted mean of tan^2(phi) over a spherical cap of angle theta."""
    u = math.sin(theta / 2.0) ** 2
    if u <= 0.0:
        return 0.0
    return (math.log(1.0 / (1.0 - u)) - u) / u


def bead_coverage(t, theta):
    t_star = boundary_thickness(theta)
    if not math.isfinite(t_star) or t_star <= 0.0:
        return 1.0
    if t >= t_star:
        return 1.0
    return (t / t_star) ** (2.0 / 3.0)


def alpha_bead(t, theta):
    c = bead_coverage(t, theta)
    return math.sqrt(c * (bead_slope_var(theta) + ALPHA_WET ** 2)
                     + (1.0 - c) * alpha_film(t) ** 2)


# ---------------------------------------------------------------- 1D field
SLOT = 8.0         # nm between pit centres
HALF = 3.0         # pit half-width, nm
DX = 0.05
N_PITS = 30000


def build_field(depths, filled_mask=None):
    n = int(N_PITS * SLOT / DX) + 2
    z = np.zeros(n)
    off = np.arange(-HALF, HALF + 1e-9, DX)
    for i, d in enumerate(depths):
        if filled_mask is not None and not filled_mask[i]:
            continue
        c = (i + 0.5) * SLOT
        j = int(round((c + off[0]) / DX))
        prof = d * np.clip(1.0 - (off / HALF) ** 2, 0.0, None)
        z[j:j + len(off)] = np.maximum(z[j:j + len(off)], prof)
    return z


def slope_var(z):
    g = np.gradient(z, DX)
    return float(np.mean(g * g))


def main():
    global D50, SIGMA, D_FILL
    rng = np.random.default_rng(2)
    depths = np.empty(N_PITS)
    n = 0
    while n < N_PITS:                     # truncated at the fill depth
        cand = D50 * np.exp(SIGMA * rng.normal(size=N_PITS))
        cand = cand[cand < D_FILL]
        take = min(len(cand), N_PITS - n)
        depths[n:n + take] = cand[:take]
        n += take

    s0 = slope_var(build_field(depths))
    print(f"field: {N_PITS} pits, d50={D50} nm, sigma={SIGMA}, "
          f"d_fill={D_FILL:.3f} nm, slope_var0={s0:.4f}")

    print("\n t(nm)   F_model  F_field  alpha_field  alpha_model   rel")
    errs = []
    for t in [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49, 51.5, 60, 120, 600]:
        s = slope_var(build_field(depths, depths > t))
        ratio = s / s0
        a_field = math.sqrt(ALPHA_WET ** 2
                            + (ALPHA_DRY ** 2 - ALPHA_WET ** 2) * ratio)
        a_model = alpha_film(t)
        rel = abs(a_model - a_field) / max(a_field, 0.02)
        if 0 < t < D_FILL * 0.99:
            errs.append(rel)
        print(f" {t:6.1f}  {filled_fraction(t):.4f}   {1-ratio:.4f}   "
              f"{a_field:.4f}       {a_model:.4f}     {rel*100:5.1f}%")

    print(f"\nfilm model max error = {max(errs)*100:.1f}%  (target < 20%)")

    # saturation plateau: alpha must not change once the pits are full
    a1, a2, a3 = alpha_film(D_FILL), alpha_film(10 * D_FILL), alpha_film(1e6)
    print(f"alpha_sat: {a1:.4f}  at 10x fill depth {a2:.4f}  at huge t {a3:.4f}")
    print(f"alpha_sat = {a1/ALPHA_DRY*100:.1f}% of dry ({ALPHA_DRY})")

    # bead geometry: numeric check of the closed-form slope average
    print("\ntheta  I_closed  I_numeric   t*(nm)   RH*")
    for deg in [10, 30, 60, 75, 90, 120]:
        th = math.radians(deg)
        num = 0.0
        if th > 0 and th < math.pi / 2:
            rho = np.linspace(0.0, 1.0, 200000)
            s = math.sin(th / 2.0) * rho
            t2 = s * s / (1.0 - s * s)
            num = float(np.trapezoid(t2 * rho, rho) / np.trapezoid(rho, rho))
        else:
            num = bead_slope_var(th)
        ts = boundary_thickness(th)
        rh_s = math.exp(-KELVIN_A * math.cos(th) / ts) if math.isfinite(ts) and ts > 0 and math.cos(th) > 0 else float("nan")
        print(f"{deg:4d}   {bead_slope_var(th):.5f}   {num:.5f}   "
              f"{ts:7.2f}   {rh_s:.4f}")

    print("\nbead vs film alpha at theta=60 deg:")
    for rh in [0.5, 0.7, 0.8, 0.9]:
        t = film_thickness(rh, math.cos(math.radians(60)))
        print(f"  RH {rh:.1f}: t={t:5.2f} nm  bead={alpha_bead(t, math.radians(60)):.4f}  "
              f"film={alpha_film(t):.4f}")

    # parameter sensitivity (shape of the mapping)
    print("\nsensitivity of alpha_eq(RH) to the pit calibration:")
    for label, dd, ss in [("base", 12.5, 0.55), ("d50 -30%", 0.7 * 12.5, 0.55),
                          ("d50 +30%", 1.3 * 12.5, 0.55),
                          ("sigma +0.10", 12.5, 0.65),
                          ("sigma -0.10", 12.5, 0.45)]:
        D50, SIGMA = dd, ss
        D_FILL = D50 * math.exp(SIGMA * norm.ppf(Q_FILL))
        print(f"  {label:11s} d_fill={D_FILL:6.2f} nm  "
              + "  ".join(f"a({r:.2f})={alpha_film(film_thickness(r)):.4f}"
                          for r in (0.90, 0.95, 0.97)))
    D50, SIGMA = 12.5, 0.55
    D_FILL = D50 * math.exp(SIGMA * norm.ppf(Q_FILL))

    ok = max(errs) < 0.20
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

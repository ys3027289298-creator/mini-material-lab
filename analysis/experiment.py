"""
Experiment: how many spectral samples does a given film thickness need,
and how much does a thickness-adaptive budget save versus a fixed budget?

Key quantities
--------------
Delta = OPD = 2 n d  (nm). Across a band [lam1, lam2] the cosine phase
phi = 2 pi Delta / lam runs through M fringes:
    M = Delta * (1/lam1 - 1/lam2)
With uniform-wavenumber (uniform 1/lam) trapezoid sampling, Nyquist needs
    N_nyq = 2 M
samples. Below it the integral aliases (large error); above it a smooth
spectral window makes the error collapse. We measure the empirical minimum N
at several RGB tolerances and compare against this analytic line.
"""
import numpy as np

from thinfilm_model import (
    LAM_MIN, LAM_MAX, soap_interface, oil_on_water_interface,
    integrate_rgb, reference_rgb, relative_error,
)

K_SPAN = 1.0 / LAM_MIN - 1.0 / LAM_MAX          # wavenumber span, nm^-1


def fringe_count(opd):
    """Number of cosine cycles of phi across the integration band."""
    return opd * K_SPAN


def nyquist_n(opd):
    return 2.0 * fringe_count(opd)


def min_samples_for_tolerance(opd, r1, r2, tol, n_grid, mode="k"):
    """Smallest N in n_grid whose RGB relative error is <= tol (else None)."""
    ref = reference_rgb(opd, r1, r2)
    for n in n_grid:
        rgb = integrate_rgb(opd, n, r1, r2, mode=mode)
        if relative_error(rgb, ref) <= tol:
            return n
    return None


def main():
    r1, r2 = soap_interface()
    n_grid = np.arange(3, 257)
    opds = np.array([0, 25, 50, 100, 150, 200, 300, 400, 600, 800,
                     1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000,
                     12000, 15000], dtype=float)
    tols = [1e-2, 1e-3, 1e-4]

    print("=== minimum N to reach relative-RGB-error tolerance (uniform wavenumber) ===")
    header = f"{'OPD(nm)':>8} {'fringes M':>10} {'N_nyq':>7} " + \
             " ".join(f"{'N(tol=' + format(t, '.0e') + ')':>11}" for t in tols)
    print(header)
    table = {}
    for opd in opds:
        need = [min_samples_for_tolerance(opd, r1, r2, t, n_grid) for t in tols]
        table[opd] = need
        print(f"{opd:8.0f} {fringe_count(opd):10.2f} {nyquist_n(opd):7.1f} "
              + " ".join(f"{(str(v) if v is not None else '>256'):>11}" for v in need))

    # ---- linear law: empirical N vs OPD for each tolerance ------------------
    print("\n=== empirical slope dN/dOPD and intercept (linear fit on resolved rows) ===")
    rows = np.array([(opd, *table[opd]) for opd in opds if table[opd][0] is not None])
    slopes = {}
    for j, t in enumerate(tols):
        x, y = rows[:, 0], rows[:, j + 1].astype(float)
        m, b = np.polyfit(x, y, 1)
        slopes[t] = m
        print(f"tol={t:.0e}: N ~ {m:.5f} * OPD + {b:.2f}   "
              f"(Nyquist slope={2*K_SPAN:.5f})")

    # ---- wavenumber vs wavelength sampling ----------------------------------
    print("\n=== uniform-wavenumber vs uniform-wavelength (OPD=4000 nm) ===")
    opd = 4000.0
    ref = reference_rgb(opd, r1, r2)
    for n in [16, 24, 32, 48, 64, 96]:
        ek = relative_error(integrate_rgb(opd, n, r1, r2, "k"), ref)
        el = relative_error(integrate_rgb(opd, n, r1, r2, "lam"), ref)
        print(f"N={n:3d}  err(k)={ek:9.2e}   err(lam)={el:9.2e}   "
              f"lam/k ratio={el/max(ek,1e-12):6.1f}x")

    # ---- adaptive vs fixed cost over a thickness distribution ---------------
    print("\n=== adaptive vs fixed sample budget over thickness distribution ===")
    tol = 1e-3
    # continuous required-N curve over a fine OPD grid
    fine_opd = np.linspace(1.0, 8000.0, 400)
    need_n = np.array([
        min_samples_for_tolerance(o, r1, r2, tol, n_grid) or n_grid[-1]
        for o in fine_opd
    ])

    def summarize(weights, label):
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
        n_fixed = np.max(need_n)                    # fixed = worst case
        mean_adapt = np.sum(need_n * w)
        print(f"\n[{label}]")
        print(f"  fixed budget N_fixed (worst case)        = {n_fixed}")
        print(f"  mean adaptive N                          = {mean_adapt:6.2f}")
        print(f"  mean samples saved                       = {n_fixed - mean_adapt:6.2f} "
              f"({100*(1 - mean_adapt/n_fixed):5.1f}% fewer)")
        # GPU-friendly quantization into power-of-two buckets
        buckets = np.power(2, np.ceil(np.log2(need_n))).astype(int)
        mean_bucket = np.sum(buckets * w)
        print(f"  adaptive quantized to pow2 buckets, mean = {mean_bucket:6.2f} "
              f"({100*(1 - mean_bucket/n_fixed):5.1f}% fewer, "
              f"distinct buckets={sorted(set(buckets.tolist()))})")

    summarize(np.ones_like(fine_opd), "uniform thickness over range")
    # films cluster thin: exponential / Rayleigh-ish distribution of OPD
    summarize(np.exp(-fine_opd / 2000.0), "exponential, mean OPD ~ 2000 nm (films mostly thin)")
    summarize(fine_opd * np.exp(-fine_opd / 2000.0), "Rayleigh-like (peak ~ 2000 nm)")

    # ---- GPU-friendly closed-form rule and full-range validation ------------
    print("=== closed-form adaptive rule N = next_pow2(base + slope*OPD) ===")
    # slopes padded so that next_pow2 rounding never lands just below the
    # Nyquist cliff at a bucket boundary (measured Nyquist slope = 0.00315)
    rules = {1e-2: (8, 0.0026), 1e-3: (10, 0.0026), 1e-4: (20, 0.0033)}
    sweep = np.linspace(1.0, 12000.0, 300)
    for tol, (base, slope) in rules.items():
        worst = 0.0
        n_used = set()
        for o in sweep:
            n = int(2 ** np.ceil(np.log2(max(2, base + slope * o))))
            n_used.add(n)
            ref = reference_rgb(o, r1, r2)
            e = relative_error(integrate_rgb(o, n, r1, r2), ref)
            worst = max(worst, e)
        print(f"  tol={tol:.0e}: buckets={sorted(n_used)}  "
              f"worst-case error over 0-12000nm = {worst:.2e} (bound met: {worst <= tol})")

    # ---- the thick-film escape hatch: oscillation averages out ---------------
    print("\n=== thick-film desaturation: oscillating term vs sensor window ===")
    # amplitude of a pure cosine after a Gaussian sensor ~ gaussian in OPD
    c, s = 550.0, 35.0
    opd_axis = np.linspace(0, 8000, 400)
    env = np.exp(-2 * (np.pi * s * opd_axis / c ** 2) ** 2)
    for o in [500, 2000, 4000, 8000]:
        e = np.exp(-2 * (np.pi * s * o / c ** 2) ** 2)
        print(f"  OPD={o:5d} nm: residual color modulation ~ {100*e:5.1f}% of peak")


if __name__ == "__main__":
    main()

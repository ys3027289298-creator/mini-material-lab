#!/usr/bin/env python3
"""
Final verification: closed-form inversion of the repetition model and the
+-20% error budget for both prescribed numbers.

Model (all frequencies in cycles/tile, tile period T):
  Tiling lines at f_m = m/T, spacing 1/T.
  Repetition strength
    S = sum_m CSF(m/T) * [P_m - P_floor,m]                       (baseline)
  After low/high split at fc and Gaussian warp rms sigma:
    S(sigma, fc) = sum_{m<=fc} CSF_m L_m J_m + sum_{m>fc} CSF_m L_m
    J_m = exp(-2 pi^2 m^2 (sigma/T)^2)
  where L_m is the line energy of the unwarped tiling at harmonic m.
  Inversion (single effective harmonic m_eff, low-band-only texture):
    sigma/T = sqrt(ln(1/tau) / (2 pi^2 m_eff^2)), tau = S_after/S_before
"""
import sys
import numpy as np
from scipy.ndimage import map_coordinates


def tileable_noise(n, beta, rng, low_boost=0.0):
    fx = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    psd = k ** (-beta) + low_boost * np.exp(-0.5 * ((k - 1.5) / 0.7) ** 2)
    amp = np.sqrt(psd)
    amp[0, 0] = 0.0
    ph = rng.uniform(0, 2 * np.pi, size=(n, n))
    img = np.fft.ifft2(amp * np.exp(1j * ph)).real
    return img / img.std()


def lowpass(size, fc):
    fx = np.fft.fftfreq(size, d=1.0 / size)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    w = np.where(k <= fc, 1.0, 0.0)
    edge = (k > fc) & (k <= fc + 1.0)
    return np.where(edge, 0.5 * (1.0 + np.cos(np.pi * (k - fc))), w), k


def split_bands(img, fc):
    n = img.shape[0]
    w, _ = lowpass(n, fc)
    lo = np.fft.ifft2(np.fft.fft2(img) * w).real
    return lo, img - lo


def world_disp(N, reps, k_warp, sigma_px, rng):
    w, _ = lowpass(N, k_warp * reps)
    out = []
    for _ in range(2):
        ph = rng.uniform(0, 2 * np.pi, size=(N, N))
        f = np.fft.ifft2(w * np.exp(1j * ph)).real
        out.append(f / f.std() * sigma_px)
    return out


def render(low, dx, dy, n, reps):
    N = n * reps
    if dx is None:
        return np.tile(low, (reps, reps))
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    wy = np.mod(yy + dy, n)
    wx = np.mod(xx + dx, n)
    return map_coordinates(low, [wy, wx], order=3,
                           mode="wrap", prefilter=False)


def csf(k):
    return (k / (k + 0.8)) * np.exp(-0.5 * (k / 6.6) ** 2)


def harmonic_energies(plane, reps, mmax=8):
    """True line energy at each harmonic ring (lattice bins only)."""
    N = plane.shape[0]
    spec = np.abs(np.fft.fft2(plane)) ** 2
    a, b = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    lat = (a % reps == 0) & (b % reps == 0)
    fx = np.fft.fftfreq(N, d=1.0 / N) / reps
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    ring = np.round(np.hypot(kx, ky)).astype(int)
    Lm = np.zeros(mmax + 1)
    for m in range(1, mmax + 1):
        Lm[m] = spec[lat & (ring == m)].sum()
    return Lm


def rep_strength(plane, reps, fc=np.inf):
    Lm = harmonic_energies(plane, reps)
    m = np.arange(1, len(Lm))
    w = csf(m) * (m <= fc)
    return float((w * Lm[m]).sum())


def foldover(dx, dy):
    j = ((1 + np.gradient(dx, axis=1)) * (1 + np.gradient(dy, axis=0))
         - np.gradient(dx, axis=0) * np.gradient(dy, axis=1))
    return float((j <= 0).mean())


def main():
    n, reps = 96, 6
    seeds = range(12)
    fc = 3.0
    k_warp = 1.0
    target_tau = 0.25          # leave 25% of low-band repetition
    sig_true = 0.10

    # effective harmonic of the low band: CSF*energy-weighted mean m
    rng = np.random.default_rng(0)
    tex = tileable_noise(n, 2.0, rng, 3.0)
    lo, _ = split_bands(tex, fc)
    Lm = harmonic_energies(np.tile(lo, (reps, reps)), reps)
    m = np.arange(1, 7)
    weights = csf(m) * Lm[m]
    m_eff = float((m * weights).sum() / weights.sum())
    print(f"effective harmonic m_eff = {m_eff:.2f} (cycles/tile)")

    # closed-form prescription for the same target tau
    s_formula = np.sqrt(np.log(1.0 / target_tau) / (2 * np.pi ** 2 * m_eff ** 2))
    print(f"formula sigma/T for tau={target_tau}: {s_formula:.4f}")
    s_prescribed = 0.10
    err = abs(s_formula - s_prescribed) / s_prescribed
    print(f"vs prescribed 0.10 -> error {100*err:.1f}% "
          f"({'within' if err <= 0.20 else 'outside'} 20%)")

    print("\nmeasured tau over textures (beta 1.5..2.5, seeds), "
          "sigma=0.10, k_warp=1.0, low band only:")
    taus, folds = [], []
    for beta in (1.5, 2.0, 2.5):
        for sd in seeds:
            rng = np.random.default_rng(sd)
            tex = tileable_noise(n, beta, rng, 3.0)
            lo, _ = split_bands(tex, fc)
            S0 = rep_strength(render(lo, None, None, n, reps), reps, fc)
            rng2 = np.random.default_rng(7000 + sd)
            dx, dy = world_disp(n * reps, reps, k_warp, sig_true * n, rng2)
            S1 = rep_strength(render(lo, dx, dy, n, reps), reps, fc)
            taus.append(S1 / S0)
            folds.append(foldover(dx, dy))
    tau_meas = float(np.mean(taus))
    print(f"  measured tau = {tau_meas:.3f} (spread {np.std(taus):.3f}), "
          f"fold {100*np.mean(folds):.2f}%")

    # invert the MEASURED tau and compare with true sigma
    s_back = np.sqrt(np.log(1.0 / tau_meas) / (2 * np.pi ** 2 * m_eff ** 2))
    err2 = abs(s_back - sig_true) / sig_true
    print(f"  inverse formula recovers sigma/T = {s_back:.4f} "
          f"vs true {sig_true}: error {100*err2:.1f}% "
          f"({'within' if err2 <= 0.20 else 'outside'} 20%)")

    print("\nfc error budget: what changes within +-20% of fc=3 (sigma=0.10)?")
    print(f"{'fc':>4} {'tau(low)':>9} {'E_hi%':>7}")
    for fc2 in (2.4, 3.0, 3.6):
        tt, eh = [], []
        for beta in (1.5, 2.0, 2.5):
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc2)
                w, k = lowpass(n, fc2)
                e = np.abs(np.fft.fft2(tex)) ** 2 * csf(k) ** 2
                e[0, 0] = 0.0
                eh.append(e[w < 0.5].sum() / e.sum())
                S0 = rep_strength(render(lo, None, None, n, reps), reps, fc2)
                rng2 = np.random.default_rng(8000 + sd)
                dx, dy = world_disp(n * reps, reps, min(1.0, fc2),
                                    sig_true * n, rng2)
                S1 = rep_strength(render(lo, dx, dy, n, reps), reps, fc2)
                tt.append(S1 / S0)
        print(f"{fc2:>4.1f} {np.mean(tt):>9.3f} {100*np.mean(eh):>7.1f}")

    print("\nsigma error budget: measured tau at 0.08 / 0.10 / 0.12:")
    for s in (0.08, 0.10, 0.12):
        tt, ff = [], []
        for beta in (1.5, 2.0, 2.5):
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, _ = split_bands(tex, fc)
                S0 = rep_strength(render(lo, None, None, n, reps), reps, fc)
                rng2 = np.random.default_rng(9000 + sd)
                dx, dy = world_disp(n * reps, reps, k_warp, s * n, rng2)
                S1 = rep_strength(render(lo, dx, dy, n, reps), reps, fc)
                tt.append(S1 / S0)
                ff.append(foldover(dx, dy))
        print(f"  s={s:.2f}: tau={np.mean(tt):.3f}, fold={100*np.mean(ff):.2f}%")


if __name__ == "__main__":
    sys.exit(main())

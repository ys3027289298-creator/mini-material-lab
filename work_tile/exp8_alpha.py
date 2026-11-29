#!/usr/bin/env python3
"""
Calibration v8: empirical attenuation constant for the smooth band-limited
warp, with held-out validation of the closed-form inversion.

Measured per-harmonic attenuation is fit as
    J_m(sigma) = exp(-alpha * (2 pi m sigma/T)^2)
alpha absorbs the bandwidth of the (necessarily smooth) displacement field.
Inversion:
    sigma/T = sqrt(ln(1/tau) / (2 alpha pi^2 m_eff^2))
Train seeds 0..7, validation seeds 100..107 (independent realizations).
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


def rep_strength(plane, reps, fc):
    Lm = harmonic_energies(plane, reps)
    m = np.arange(1, len(Lm))
    return float((csf(m) * Lm[m] * (m <= fc)).sum())


def foldover(dx, dy):
    j = ((1 + np.gradient(dx, axis=1)) * (1 + np.gradient(dy, axis=0))
         - np.gradient(dx, axis=0) * np.gradient(dy, axis=1))
    return float((j <= 0).mean())


def measure_tau(n, reps, fc, k_warp, s, seeds, seed_base):
    taus, folds = [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        tex = tileable_noise(n, 2.0, rng, 3.0)
        lo, _ = split_bands(tex, fc)
        S0 = rep_strength(render(lo, None, None, n, reps), reps, fc)
        rng2 = np.random.default_rng(seed_base + sd)
        dx, dy = world_disp(n * reps, reps, k_warp, s * n, rng2)
        S1 = rep_strength(render(lo, dx, dy, n, reps), reps, fc)
        taus.append(S1 / S0)
        folds.append(foldover(dx, dy))
    return float(np.mean(taus)), float(np.mean(folds))


def main():
    n, reps, fc, k_warp = 96, 6, 3.0, 1.0
    train, val = list(range(8)), list(range(100, 108))

    # m_eff from a representative texture (texture property, warp-independent)
    tex = tileable_noise(n, 2.0, np.random.default_rng(0), 3.0)
    lo, _ = split_bands(tex, fc)
    Lm = harmonic_energies(np.tile(lo, (reps, reps)), reps)
    m = np.arange(1, 7)
    wgt = csf(m) * Lm[m]
    m_eff = float((m * wgt).sum() / wgt.sum())
    print(f"m_eff = {m_eff:.3f} cycles/tile")

    # fit alpha from training taus: ln(1/tau) = alpha * 2 pi^2 m_eff^2 s^2
    sigmas = [0.05, 0.07, 0.09, 0.11, 0.13, 0.15]
    xs, ys = [], []
    print("\ntraining fits:")
    for s in sigmas:
        tau, fold = measure_tau(n, reps, fc, k_warp, s, train, 7000)
        xs.append(2 * np.pi ** 2 * m_eff ** 2 * s ** 2)
        ys.append(np.log(1.0 / tau))
        print(f"  s={s:.2f} tau={tau:.3f} fold={100*fold:.2f}%")
    alpha = float(np.polyfit(np.array(xs), np.array(ys), 1)[0])
    print(f"fitted alpha = {alpha:.3f} (white-noise theory gives 1.0)")

    def prescribe(tau):
        return np.sqrt(np.log(1.0 / tau) / (2 * alpha * np.pi ** 2 * m_eff ** 2))

    # validate on held-out seeds: for each target tau, prescribe sigma,
    # then measure what tau actually results
    print("\nheld-out validation (independent seeds):")
    print(f"{'tau_target':>10} {'sigma_given':>11} {'tau_meas':>9} "
          f"{'err_tau':>8} {'fold%':>6}")
    max_err = 0.0
    for tau_t in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        s = prescribe(tau_t)
        tau_m, fold = measure_tau(n, reps, fc, k_warp, s, val, 9000)
        err = abs(tau_m - tau_t) / tau_t
        max_err = max(max_err, err)
        print(f"{tau_t:>10.2f} {s:>11.4f} {tau_m:>9.3f} "
              f"{100*err:>7.1f}% {100*fold:>6.2f}")
    print(f"max inversion error = {100*max_err:.1f}% "
          f"({'PASS' if max_err <= 0.20 else 'FAIL'})")

    # prescribed operating point tau=0.25 -> sigma
    s25 = prescribe(0.25)
    print(f"\noperating point for tau=0.25: sigma/T = {s25:.3f} "
          f"-> prescribe 0.12 (rounded), measured check:")
    tau_m, fold = measure_tau(n, reps, fc, k_warp, 0.12, val, 9000)
    print(f"  tau at 0.12 = {tau_m:.3f}, fold = {100*fold:.2f}%")
    print(f"  0.12 within +-20% of formula value {s25:.3f}? "
          f"{abs(0.12-s25)/s25 <= 0.20}")

    # robustness across beta at the chosen point
    print("\nbeta robustness at fc=3, sigma=0.12:")
    for beta in (1.5, 2.0, 2.5):
        taus = []
        for sd in val:
            rng = np.random.default_rng(sd)
            tex = tileable_noise(n, beta, rng, 3.0)
            lo, _ = split_bands(tex, fc)
            S0 = rep_strength(render(lo, None, None, n, reps), reps, fc)
            rng2 = np.random.default_rng(9500 + sd)
            dx, dy = world_disp(n * reps, reps, k_warp, 0.12 * n, rng2)
            S1 = rep_strength(render(lo, dx, dy, n, reps), reps, fc)
            taus.append(S1 / S0)
        print(f"  beta={beta}: tau={np.mean(taus):.3f} "
              f"+/- {np.std(taus):.3f}")


if __name__ == "__main__":
    sys.exit(main())

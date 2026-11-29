#!/usr/bin/env python3
"""
Calibration v5: lattice-energy metric (binning-free).

A perfectly tiled plane has ALL its Fourier energy on the harmonic lattice
(a*reps, b*reps). A fully random plane has ~1/reps^2 of its energy there by
chance. Define
    L     = CSF-weighted energy on lattice / total CSF-weighted energy
    R*    = (L - 1/reps^2) / (1 - 1/reps^2)      # tiled: 1, random: 0
Theory: a Gaussian rms displacement sigma (in tile units T=1) attenuates a
harmonic at spatial frequency m by J_m = exp(-2 pi^2 m^2 sigma^2); the high
band is never warped, so its lattice fraction remains 1.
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


def render(low, high, dx, dy, n, reps):
    N = n * reps
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    plane = np.tile(high, (reps, reps)) if high is not None else np.zeros((N, N))
    if dx is None:
        return plane + np.tile(low, (reps, reps))
    wy = np.mod(yy + dy, n)
    wx = np.mod(xx + dx, n)
    return plane + map_coordinates(low, [wy, wx], order=3,
                                   mode="wrap", prefilter=False)


def csf2d(N, reps):
    fx = np.fft.fftfreq(N, d=1.0 / N) / reps
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    w = (k / (k + 0.8)) * np.exp(-0.5 * (k / 6.6) ** 2)
    w[0, 0] = 0.0
    return w


def lattice_R(plane, reps):
    N = plane.shape[0]
    e = np.abs(np.fft.fft2(plane)) ** 2 * csf2d(N, reps)
    a, b = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    lat = (a % reps == 0) & (b % reps == 0)
    L = e[lat].sum() / e.sum()
    null = 1.0 / reps ** 2
    return (L - null) / (1.0 - null), L


def band_energy_frac(img, fc):
    n = img.shape[0]
    w, k = lowpass(n, fc)
    e = np.abs(np.fft.fft2(img)) ** 2 * csf2d(n, 1) ** 2
    e[0, 0] = 0.0
    return float(e[w >= 0.5].sum() / e.sum())


def foldover(dx, dy):
    j = ((1 + np.gradient(dx, axis=1)) * (1 + np.gradient(dy, axis=0))
         - np.gradient(dx, axis=0) * np.gradient(dy, axis=1))
    return float((j <= 0).mean())


def seam_jump(plane, n, reps):
    """Mean |first derivative| ON cell borders vs inside cells."""
    gx = np.abs(np.diff(plane, axis=1))
    border = np.zeros_like(gx, dtype=bool)
    for r in range(1, reps):
        border[:, r * n - 1] = True
    return float(gx[border].mean() / gx[~border].mean())


def theory(m, s):
    return np.exp(-2 * np.pi ** 2 * m ** 2 * s ** 2)


def main():
    n, reps = 96, 6
    seeds = range(10)
    betas = [1.5, 2.0, 2.5]
    fc0 = 3.0
    null_level = 1.0 / reps ** 2

    print("sanity: random-plane R* (should be ~0):")
    vals = []
    for sd in seeds:
        rnd = tileable_noise(n * reps, 2.0, np.random.default_rng(99 + sd), 3.0)
        vals.append(lattice_R(rnd, reps)[0])
    print(f"  R*_random = {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    print("\n(1) sigma sweep, fc=3, kwarp=1.5 (mean over seeds; per-beta R*)")
    print(f"{'sigma':>5} " + " ".join(f"b={b:>4}" for b in betas)
          + "  fold%  theory(energy-weighted)")
    for s in [0.0, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16]:
        per_beta, folds = [], []
        for beta in betas:
            rr, ff = [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc0)
                e_lo = band_energy_frac(tex, fc0)
                if s == 0.0:
                    plane = render(lo, hi, None, None, n, reps)
                    rr.append(lattice_R(plane, reps)[0])
                    ff.append(0.0)
                    continue
                rng2 = np.random.default_rng(2000 + sd)
                dx, dy = world_disp(n * reps, reps, 1.5, s * n, rng2)
                plane = render(lo, hi, dx, dy, n, reps)
                rr.append(lattice_R(plane, reps)[0])
                ff.append(foldover(dx, dy))
            per_beta.append(np.mean(rr))
            folds.append(np.mean(ff))
        # energy-weighted theory using m=1..6 CSF-weighted line weights at fc=3
        m = np.arange(1, 7)
        wm = csf2d(n, 1)[m, 0] ** 0  # placeholder; proper weights below
        th = None
        if s > 0:
            # low-band residual: J_m weighted by per-bin tile energy at ring m
            rng = np.random.default_rng(0)
            tex = tileable_noise(n, 2.0, rng, 3.0)
            w, k = lowpass(n, fc0)
            spec = np.abs(np.fft.fft2(tex)) ** 2
            csf = (k / (k + 0.8)) * np.exp(-0.5 * (k / 6.6) ** 2)
            csf[0, 0] = 0.0
            ring = np.bincount(np.round(k).astype(int).ravel(),
                               (spec * csf * w).ravel(), minlength=7)
            mm = np.arange(1, 7)
            th = (ring[mm] * theory(mm, s)).sum() / ring[mm].sum()
        print(f"{s:>5.2f} " + " ".join(f"{v:>6.3f}" for v in per_beta)
              + f"  {100*np.mean(folds):>5.2f}  "
              + (f"{th:.3f}" if th is not None else "  -  "))

    print("\n(2) cutoff sweep at sigma=0.08 (R* and high-band energy)")
    print(f"{'fc':>4} " + " ".join(f"b={b:>4}" for b in betas)
          + "   E_hi% per beta")
    for fc2 in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        per_beta, ehis = [], []
        for beta in betas:
            rr, eh = [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc2)
                eh.append(1 - band_energy_frac(tex, fc2))
                rng2 = np.random.default_rng(3000 + sd)
                dx, dy = world_disp(n * reps, reps, min(1.5, fc2), 0.08 * n, rng2)
                plane = render(lo, hi, dx, dy, n, reps)
                rr.append(lattice_R(plane, reps)[0])
            per_beta.append(np.mean(rr))
            ehis.append(np.mean(eh))
        print(f"{fc2:>4.1f} " + " ".join(f"{v:>6.3f}" for v in per_beta)
              + "   " + " ".join(f"{100*e:>5.1f}" for e in ehis))

    print("\n(3) seam continuity (ratio border/inside derivative, 1 = no seam)")
    rng = np.random.default_rng(1)
    tex = tileable_noise(n, 2.0, rng, 3.0)
    lo, hi = split_bands(tex, fc0)
    rng2 = np.random.default_rng(2)
    dx, dy = world_disp(n * reps, reps, 1.5, 0.08 * n, rng2)
    plane = render(lo, hi, dx, dy, n, reps)
    print(f"  seam ratio = {seam_jump(plane, n, reps):.3f}")
    plain = np.tile(tex, (reps, reps))
    print(f"  plain tiling = {seam_jump(plain, n, reps):.3f}")

    print("\n(4) +-20% tolerance around fc=3, sigma=0.08")
    for fc2, s in [(2.4, 0.08), (3.0, 0.08), (3.6, 0.08),
                   (3.0, 0.064), (3.0, 0.096)]:
        rr, ff = [], []
        for beta in betas:
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc2)
                rng2 = np.random.default_rng(4000 + sd)
                dx, dy = world_disp(n * reps, reps, min(1.5, fc2), s * n, rng2)
                plane = render(lo, hi, dx, dy, n, reps)
                rr.append(lattice_R(plane, reps)[0])
                ff.append(foldover(dx, dy))
        print(f"fc={fc2:>3.1f} s={s:.3f}  R*={np.mean(rr):.3f} "
              f"+/-{np.std(rr):.3f}  fold={100*np.mean(ff):.2f}%")


if __name__ == "__main__":
    sys.exit(main())

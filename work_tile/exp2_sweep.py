#!/usr/bin/env python3
"""
Tile repetition suppression, v2.

Key correction vs v1:
  The displacement field must be INDEPENDENT per tile instance (in a real
  engine this is a world-space non-repeating warp noise / per-instance
  random phase). A warp that repeats with the same period preserves the
  periodicity exactly. The high-frequency band keeps the same tiled sample
  in every cell (cheap); only the low band is warped per cell.

Metric:
  R = autocorrelation at exact tile-lag points (periodicity peak) minus the
  local autocorrelation floor, on a CSF-weighted reps x reps tiling.
  Baseline (plain tiling): R0 = 1 by construction.
"""
import argparse
import sys
import numpy as np
from scipy.ndimage import map_coordinates


# ---------------------------------------------------------------- textures
def tileable_noise(n, beta, rng, low_boost=0.0):
    fx = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    psd = k ** (-beta)
    if low_boost > 0.0:
        psd = psd + low_boost * np.exp(-0.5 * ((k - 1.5) / 0.7) ** 2)
    amp = np.sqrt(psd)
    amp[0, 0] = 0.0
    phase = rng.uniform(0, 2 * np.pi, size=(n, n))
    img = np.fft.ifft2(amp * np.exp(1j * phase)).real
    img /= img.std()
    return img


def band_mask(n, fc):
    """Cosine-rolloff low-pass weight, rolloff over 1 frequency bin."""
    fx = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    w = np.where(k <= fc, 1.0, 0.0)
    edge = (k > fc) & (k <= fc + 1.0)
    w = np.where(edge, 0.5 * (1.0 + np.cos(np.pi * (k - fc))), w)
    return w, k


def split_bands(img, fc):
    spec = np.fft.fft2(img)
    w, _ = band_mask(img.shape[0], fc)
    low = np.fft.ifft2(spec * w).real
    high = img - low
    return low, high


def displacement(n, k_cut, sigma_px, rng):
    """One tileable band-limited displacement field, std = sigma_px."""
    w, _ = band_mask(n, k_cut)
    fields = []
    for _ in range(2):
        phase = rng.uniform(0, 2 * np.pi, size=(n, n))
        f = np.fft.ifft2(w * np.exp(1j * phase)).real
        fields.append(f / f.std() * sigma_px)
    return fields[0], fields[1]


def warp_cell(img, dx, dy):
    n = img.shape[0]
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return map_coordinates(img, [yy + dy, xx + dx], order=3,
                           mode="wrap", prefilter=False)


def build_plane(low, high, fc, sigma_frac, reps, rng):
    """High band tiled identically; low band warped independently per cell."""
    n = low.shape[0]
    plane = np.tile(high, (reps, reps)).copy()
    for cy in range(reps):
        for cx in range(reps):
            dx, dy = displacement(n, fc, sigma_frac * n, rng)
            plane[cy * n:(cy + 1) * n, cx * n:(cx + 1) * n] += warp_cell(low, dx, dy)
    return plane


# ---------------------------------------------------------------- metric
def csf_grid(N, reps):
    """CSF on the plane-sized FFT grid. FFT bins are cycles/plane;
    cycles/tile = bin / reps."""
    fx = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky) / reps  # now in cycles/tile
    kp = 3.0
    w = (k / (k + 0.8)) * np.exp(-0.5 * (k / (2.2 * kp)) ** 2)
    w[0, 0] = 0.0
    return w


def repetition_metric(plane, n, reps):
    """R = peak at tile lags minus local floor, CSF-weighted autocorr."""
    N = plane.shape[0]
    spec = np.fft.fft2(plane)
    ac = np.fft.ifft2(np.abs(spec) ** 2 * csf_grid(N, reps)).real
    ac /= ac[0, 0]
    ac = np.fft.fftshift(ac)
    c = N // 2
    # exact axial tile-lag points: R is the periodicity peak level itself
    # (the local annulus floor is reported separately for calibration)
    peaks = [ac[c + n, c], ac[c - n, c], ac[c, c + n], ac[c, c - n]]
    peak = np.mean(peaks)
    # floor: median over annulus 0.55n..0.95n (avoids origin and tile ring)
    yy, xx = np.mgrid[0:N, 0:N]
    r = np.hypot(yy - c, xx - c)
    ann = (r >= 0.55 * n) & (r <= 0.95 * n)
    floor = np.median(ac[ann])
    return peak, peak, floor


def visible_energy_fractions(img, fc):
    """CSF-weighted energy fraction above/below fc, in cycles/tile units."""
    n = img.shape[0]
    spec = np.fft.fft2(img)
    w, k = band_mask(n, fc)
    # rescale CSF to tile-frequency units
    fx = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    kk = np.hypot(kx, ky)
    csf = (kk / (kk + 0.8)) * np.exp(-0.5 * (kk / (2.2 * 3.0)) ** 2)
    csf[0, 0] = 0.0
    e = np.abs(spec) ** 2 * csf ** 2
    e_low = (e * w).sum()
    e_tot = e.sum()
    return e_low / e_tot, (e_tot - e_low) / e_tot


def folding_rate(dx, dy):
    """Fraction of pixels with non-positive Jacobian determinant (foldover)."""
    jxx = 1.0 + np.gradient(dx, axis=1)
    jyx = np.gradient(dx, axis=0)
    jxy = np.gradient(dy, axis=1)
    jyy = 1.0 + np.gradient(dy, axis=0)
    det = jxx * jyy - jyx * jxy
    return float((det <= 0).mean())


def run(n, seed, beta, low_boost, reps):
    rng = np.random.default_rng(seed)
    tex = tileable_noise(n, beta, rng, low_boost)
    plane0 = np.tile(tex, (reps, reps))
    R0, p0, f0 = repetition_metric(plane0, n, reps)
    print(f"seed={seed} beta={beta} low_boost={low_boost} "
          f"baseline R0={R0:.4f} (peak={p0:.4f} floor={f0:.4f})")

    fcs = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    sigmas = [0.0, 0.03, 0.06, 0.09, 0.12, 0.16, 0.20]
    grid = np.zeros((len(sigmas), len(fcs)))
    fold = np.zeros((len(sigmas), len(fcs)))
    ehigh = np.zeros(len(fcs))
    for j, fc in enumerate(fcs):
        low, high = split_bands(tex, fc)
        _, ehigh[j] = visible_energy_fractions(tex, fc)
        for i, sf in enumerate(sigmas):
            rng2 = np.random.default_rng(seed * 7919 + 17 + i * 101 + j)
            plane = build_plane(low, high, fc, sf, reps, rng2)
            R, _, _ = repetition_metric(plane, n, reps)
            grid[i, j] = R / R0
            if sf > 0:
                dx, dy = displacement(n, fc, sf * n, rng2)
                fold[i, j] = folding_rate(dx, dy)
    np.set_printoptions(precision=3, suppress=True, linewidth=170)
    print("rows=sigma:", sigmas)
    print("cols=fc:   ", fcs)
    print("R/R0:")
    print(grid)
    print("predicted residual (visible E_high fraction):")
    print(ehigh)
    print("foldover rate (sigma>0 rows):")
    print(fold[1:, :])
    return grid, fcs, sigmas, ehigh, fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--low-boost", type=float, default=3.0)
    args = ap.parse_args()
    run(args.n, args.seed, args.beta, args.low_boost, args.reps)


if __name__ == "__main__":
    sys.exit(main())

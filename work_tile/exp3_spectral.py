#!/usr/bin/env python3
"""
Tile repetition suppression, v3.

Model (seam-free, engine-realistic):
  output(x) = low_tile[ wrap(x + d(x)) ] + high_tile[ wrap(x) ]
  - d(x): world-space continuous band-limited noise, one realization over the
    whole plane, so cell borders stay continuous while every tile instance is
    displaced differently -> periodicity broken, no seams.
  - the high band is sampled plainly (same tiled detail in every cell).

Repetition metric in the spectral form requested by the task:
  tiling creates spectral LINES at f_m = m/T (T = tile size), spacing 1/T.
  R = sum_m CSF(f_m) * [P(f_m) - P_floor(f_m)]
  where P_floor is the local continuum interpolated between harmonic bins.
  Normalized to the unwarped tiling (R0 = 1). A fully stochastic, non-tiled
  texture of the same spectrum gives the null level R_null.
"""
import argparse
import sys
import numpy as np
from scipy.ndimage import map_coordinates


# ----------------------------------------------------------- texture & bands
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
    return img / img.std()


def lowpass_weights(size, fc):
    """Cosine-rolloff low-pass; fc in cycles per 'tile unit' (grid = size)."""
    fx = np.fft.fftfreq(size, d=1.0 / size)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    w = np.where(k <= fc, 1.0, 0.0)
    edge = (k > fc) & (k <= fc + 1.0)
    return np.where(edge, 0.5 * (1.0 + np.cos(np.pi * (k - fc))), w), k


def split_bands(img, fc):
    n = img.shape[0]
    w, _ = lowpass_weights(n, fc)
    low = np.fft.ifft2(np.fft.fft2(img) * w).real
    return low, img - low


def world_displacement(N, reps, k_warp, sigma_px, rng):
    """Continuous smooth warp over the whole plane. k_warp in cycles/tile."""
    w, _ = lowpass_weights(N, k_warp * reps)
    fields = []
    for _ in range(2):
        phase = rng.uniform(0, 2 * np.pi, size=(N, N))
        f = np.fft.ifft2(w * np.exp(1j * phase)).real
        fields.append(f / f.std() * sigma_px)
    return fields[0], fields[1]


def render_plane(low, high, dx, dy, n, reps):
    """Sample tileable bands with wrapped coords; low band world-warped."""
    N = n * reps
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    plane = np.tile(high, (reps, reps))
    if dx is not None:
        wy = np.mod(yy + dy, n)
        wx = np.mod(xx + dx, n)
        low_world = map_coordinates(low, [wy, wx], order=3,
                                    mode="wrap", prefilter=False)
        plane = plane + low_world
    else:
        plane = plane + np.tile(low, (reps, reps))
    return plane


# ----------------------------------------------------------- metric
def csf(k_tile):
    """Barten-like CSF on cycles/tile axis."""
    return (k_tile / (k_tile + 0.8)) * np.exp(-0.5 * (k_tile / 6.6) ** 2)


def radial_spectrum(plane, reps):
    """Radially averaged PSD on a cycles/tile axis."""
    N = plane.shape[0]
    spec = np.abs(np.fft.fft2(plane)) ** 2
    fx = np.fft.fftfreq(N, d=1.0 / N) / reps
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    kbin = np.round(k).astype(int)
    kmax = N // (2 * reps)
    p = np.bincount(kbin.ravel(), spec.ravel(), minlength=kmax + 1)
    c = np.bincount(kbin.ravel(), minlength=kmax + 1)
    return p / np.maximum(c, 1)


def repetition(plane, reps):
    """Line-excess metric: harmonics at integer m vs continuum between them."""
    p = radial_spectrum(plane, reps)
    kmax = len(p) - 1
    m = np.arange(1, min(kmax, 12) + 1)
    # continuum floor at half-integer radii via interpolation of neighbors
    pfloor = 0.5 * (p[np.maximum(m - 1, 0)] + p[np.minimum(m + 1, kmax)])
    excess = np.maximum(p[m] - pfloor, 0.0)
    return float((csf(m) * excess).sum())


def visible_high_fraction(img, fc):
    n = img.shape[0]
    w, k = lowpass_weights(n, fc)
    e = np.abs(np.fft.fft2(img)) ** 2 * csf(k) ** 2
    e[0, 0] = 0.0
    return float(e[w < 0.5].sum() / e.sum())


def foldover_rate(dx, dy):
    jxx = 1.0 + np.gradient(dx, axis=1)
    jyx = np.gradient(dx, axis=0)
    jxy = np.gradient(dy, axis=1)
    jyy = 1.0 + np.gradient(dy, axis=0)
    return float((jxx * jyy - jyx * jxy <= 0).mean())


def run(n, reps, seed, beta, low_boost, k_warp):
    rng = np.random.default_rng(seed)
    tex = tileable_noise(n, beta, rng, low_boost)
    N = n * reps

    # null reference: fully stochastic plane with the same spectral law
    null = tileable_noise(N, beta, np.random.default_rng(seed + 999), low_boost)
    R_null = repetition(null, reps)
    R0 = repetition(np.tile(tex, (reps, reps)), reps)
    print(f"seed={seed} beta={beta} boost={low_boost} kwarp={k_warp}: "
          f"R0={R0:.1f} R_null={R_null:.1f} ({100*R_null/R0:.1f}% of baseline)")

    fcs = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
    sigmas = [0.0, 0.04, 0.07, 0.10, 0.13, 0.16, 0.20]
    grid = np.zeros((len(sigmas), len(fcs)))
    folds = np.zeros(len(sigmas))
    ehi = np.zeros(len(fcs))
    for j, fc in enumerate(fcs):
        low, high = split_bands(tex, fc)
        ehi[j] = visible_high_fraction(tex, fc)
        for i, sf in enumerate(sigmas):
            if sf == 0.0:
                plane = render_plane(low, high, None, None, n, reps)
                grid[i, j] = repetition(plane, reps) / R0
                continue
            rng2 = np.random.default_rng(seed * 7919 + i * 101 + j)
            dx, dy = world_displacement(N, reps, k_warp, sf * n, rng2)
            plane = render_plane(low, high, dx, dy, n, reps)
            grid[i, j] = repetition(plane, reps) / R0
            if j == 0:
                folds[i] = foldover_rate(dx, dy)
    np.set_printoptions(precision=3, suppress=True, linewidth=170)
    print("sigmas:", sigmas)
    print("fcs:   ", fcs)
    print("R/R0:\n", grid)
    print("foldover:", folds)
    print("visible E_high:", ehi)
    return grid, fcs, sigmas, ehi, folds, R_null / R0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--low-boost", type=float, default=3.0)
    ap.add_argument("--k-warp", type=float, default=1.5)
    args = ap.parse_args()
    run(args.n, args.reps, args.seed, args.beta, args.low_boost, args.k_warp)


if __name__ == "__main__":
    sys.exit(main())

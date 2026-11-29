#!/usr/bin/env python3
"""
Tile repetition suppression experiment.

Pipeline per texture:
  1. synthesize a tileable stochastic texture (1/f^beta spectrum, controlled
     low-frequency structure)
  2. tile it N x N on a large plane
  3. measure repetition R from the *periodic peaks* of the CSF-weighted
     autocorrelation (peak at tile-lag vs. surrounding floor)
  4. split spectrum into low band (warped) / high band (kept fixed)
  5. sweep cutoff frequency fc and displacement amplitude sigma, re-measure R
All units of frequency are cycles/tile.
"""
import argparse
import sys
import numpy as np
from scipy.ndimage import map_coordinates


# ---------------------------------------------------------------- textures
def tileable_noise(n, beta, rng, low_boost=0.0):
    """Tileable periodic texture via FFT-filtered white noise.

    Power ~ k^(-beta), plus optional extra Gaussian bump of low-frequency
    power (low_boost: relative extra power concentrated around k~1-2).
    Returns a zero-mean, unit-std texture.
    """
    fx = np.fft.fftfreq(n, d=1.0 / n)  # integer cycles per tile
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    psd = k ** (-beta)
    if low_boost > 0.0:
        psd = psd + low_boost * np.exp(-0.5 * ((k - 1.5) / 0.7) ** 2)
    amp = np.sqrt(psd)
    amp[0, 0] = 0.0  # kill DC -> zero mean
    phase = rng.uniform(0, 2 * np.pi, size=(n, n))
    spec = amp * np.exp(1j * phase)
    img = np.fft.ifft2(spec).real
    img /= img.std()
    return img.astype(np.float64)


def smooth_displacement(n, k_cut, sigma_px, rng):
    """Tileable smooth random displacement field, std = sigma_px pixels.

    Band-limited to frequencies < k_cut (cycles/tile): the warp only carries
    low-frequency structure. Components are independent per axis.
    """
    fx = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    # soft low-pass with 1-cycle cosine rolloff
    lp = np.clip(1.5 - k / max(k_cut, 1e-6), 0.0, 1.0)
    lp = 0.5 * (1.0 + np.cos(np.pi * (lp - 1.0)))  # not needed; simpler:
    lp = np.where(k <= k_cut, 1.0, 0.0)
    # cosine rolloff over one bin
    edge = (k > k_cut) & (k <= k_cut + 1.0)
    lp = np.where(edge, 0.5 * (1.0 + np.cos(np.pi * (k - k_cut))), lp)
    out = []
    for _ in range(2):
        phase = rng.uniform(0, 2 * np.pi, size=(n, n))
        spec = lp * np.exp(1j * phase)
        f = np.fft.ifft2(spec).real
        f = f / f.std() * sigma_px
        out.append(f)
    return out[0], out[1]


def split_bands(img, fc):
    """Low band (<=fc) and high band (>fc), soft cosine transition of width 1."""
    n = img.shape[0]
    fx = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    low_w = np.where(k <= fc, 1.0, 0.0)
    edge = (k > fc) & (k <= fc + 1.0)
    low_w = np.where(edge, 0.5 * (1.0 + np.cos(np.pi * (k - fc))), low_w)
    spec = np.fft.fft2(img)
    low = np.fft.ifft2(spec * low_w).real
    high = img - low
    return low, high


def warp_tileable(img, dx, dy):
    n = img.shape[0]
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    coords = np.array([yy + dy, xx + dx])
    return map_coordinates(img, coords, order=3, mode="wrap", prefilter=False)


# ---------------------------------------------------------------- metric
def csf_weights(n):
    """Radial CSF weights on the FFT grid (cycles/tile).

    Barten-style band-pass: low frequency attenuation + high frequency
    falloff. Peak near 3 cycles/tile under our normalization; the shape is
    what matters for the ratio metric, not absolute units.
    """
    fx = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    kp = 3.0
    # low-frequency suppression ~ k/(k+0.8), high-f Gaussian falloff
    w = (k / (k + 0.8)) * np.exp(-0.5 * (k / (2.2 * kp)) ** 2)
    w[0, 0] = 0.0
    return w


def repetition_metric(tile, reps=4):
    """R: strength of tile-period peaks in CSF-weighted autocorrelation.

    Build a reps x reps tiling, compute the autocorrelation via FFT, weight
    by CSF in the Fourier domain (equivalent to CSF-filtering first), then
    compare correlation at tile-period lags against the local floor.
    """
    n = tile.shape[0]
    plane = np.tile(tile, (reps, reps))
    N = n * reps
    spec = np.fft.fft2(plane)
    w = csf_weights(N)
    power = np.abs(spec) ** 2 * w
    ac = np.fft.ifft2(power).real
    ac /= ac[0, 0]
    ac = np.fft.fftshift(ac)
    c = N // 2

    def ring_mean(radius, half_w=1):
        yy, xx = np.mgrid[0:N, 0:N]
        r = np.hypot(yy - c, xx - c)
        m = np.abs(r - radius) <= half_w
        return ac[m].mean()

    # periodic lags: n, 2n, ... in pixels; evaluate first ring
    peak = ring_mean(n, 1.5)
    # floor: annulus halfway between origin lag and first tile lag,
    # and between first and second
    floor1 = ring_mean(0.5 * n, max(1.5, 0.12 * n))
    floor2 = ring_mean(1.5 * n, max(1.5, 0.12 * n))
    floor = 0.5 * (floor1 + floor2)
    R = peak - floor
    return R


# ---------------------------------------------------------------- sweep
def run(n, seed, beta, low_boost, reps):
    rng = np.random.default_rng(seed)
    tex = tileable_noise(n, beta, rng, low_boost)
    R0 = repetition_metric(tex, reps)

    print(f"seed={seed} beta={beta} low_boost={low_boost} baseline R0={R0:.4f}")
    # sweep fc (cycles/tile) and sigma (fraction of tile)
    fcs = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    sigmas = [0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20]
    grid = np.zeros((len(sigmas), len(fcs)))
    for i, sf in enumerate(sigmas):
        for j, fc in enumerate(fcs):
            rng2 = np.random.default_rng(seed * 7919 + 17)
            low, high = split_bands(tex, fc)
            dx, dy = smooth_displacement(n, fc, sf * n, rng2)
            warped = warp_tileable(low, dx, dy) + high
            grid[i, j] = repetition_metric(warped, reps)
    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    print("rows=sigma:", sigmas)
    print("cols=fc:   ", fcs)
    print("R/R0 grid:")
    print(grid / R0)
    return tex, R0, fcs, sigmas, grid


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

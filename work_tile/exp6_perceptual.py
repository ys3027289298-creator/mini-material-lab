#!/usr/bin/env python3
"""
Calibration v6: perceptual tile-lag correlation + smoother warps + visuals.

Two complementary repetition metrics:
  R_lattice : fraction of CSF-weighted energy still on the tile harmonic
              lattice (objective periodicity; 1 tiled, ~0 random)
  C_tile    : CSF-filtered autocorrelation at the tile lag (do two adjacent
              cells still look alike?). 1 identical, ~0 independent.
Warp variants: k_warp in cycles/tile controls displacement smoothness.
"""
import sys
import numpy as np
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    return (L - null) / (1.0 - null)


def tile_corr(plane, n, reps):
    """CSF-filtered autocorrelation at the (n,0) tile lag, normalized."""
    N = plane.shape[0]
    spec = np.fft.fft2(plane) * csf2d(N, reps)
    ac = np.fft.ifft2(np.abs(spec) ** 2).real
    ac = np.fft.fftshift(ac)
    c = N // 2
    return float(ac[c + n, c] / ac[c, c])


def foldover(dx, dy):
    j = ((1 + np.gradient(dx, axis=1)) * (1 + np.gradient(dy, axis=0))
         - np.gradient(dx, axis=0) * np.gradient(dy, axis=1))
    return float((j <= 0).mean())


def main():
    n, reps = 96, 6
    seeds = range(10)
    fc0, s0 = 3.0, 0.10

    print("(1) k_warp comparison at sigma=0.10, fc=3 (beta=2)")
    print(f"{'k_warp':>6} {'R_lattice':>9} {'C_tile':>7} {'fold%':>6}")
    for kw in [0.75, 1.0, 1.5, 2.0]:
        rl, ct, ff = [], [], []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            tex = tileable_noise(n, 2.0, rng, 3.0)
            lo, hi = split_bands(tex, fc0)
            rng2 = np.random.default_rng(5000 + sd)
            dx, dy = world_disp(n * reps, reps, kw, s0 * n, rng2)
            plane = render(lo, hi, dx, dy, n, reps)
            rl.append(lattice_R(plane, reps))
            ct.append(tile_corr(plane, n, reps))
            ff.append(foldover(dx, dy))
        print(f"{kw:>6.2f} {np.mean(rl):>9.3f} {np.mean(ct):>7.3f} "
              f"{100*np.mean(ff):>6.2f}")

    print("\n(2) sigma sweep at k_warp=1.0, fc=3, all betas; both metrics")
    print(f"{'sigma':>5} " + " ".join(f"R*b{b:>5}" for b in (1.5, 2.0, 2.5))
          + "  " + " ".join(f"C b{b:>5}" for b in (1.5, 2.0, 2.5))
          + "   fold%")
    for s in [0.0, 0.06, 0.08, 0.10, 0.13, 0.16]:
        rls, cts, ffs = {b: [] for b in (1.5, 2.0, 2.5)}, \
                        {b: [] for b in (1.5, 2.0, 2.5)}, []
        for sd in seeds:
            rng2 = np.random.default_rng(6000 + sd)
            dx, dy = world_disp(n * reps, reps, 1.0, s * n, rng2)
            ffs.append(foldover(dx, dy))
            for beta in (1.5, 2.0, 2.5):
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc0)
                plane = render(lo, hi, dx, dy, n, reps) if s > 0 else \
                        render(lo, hi, None, None, n, reps)
                rls[beta].append(lattice_R(plane, reps))
                cts[beta].append(tile_corr(plane, n, reps))
        print(f"{s:>5.2f} "
              + " ".join(f"{np.mean(rls[b]):>6.3f}" for b in (1.5, 2.0, 2.5))
              + "  "
              + " ".join(f"{np.mean(cts[b]):>6.3f}" for b in (1.5, 2.0, 2.5))
              + f"  {100*np.mean(ffs):>5.2f}")

    print("\n(3) visual montage: plain / chosen / random (beta=2)")
    rng = np.random.default_rng(7)
    tex = tileable_noise(n, 2.0, rng, 3.0)
    lo, hi = split_bands(tex, fc0)
    rng2 = np.random.default_rng(11)
    dx, dy = world_disp(n * reps, reps, 1.0, s0 * n, rng2)
    chosen = render(lo, hi, dx, dy, n, reps)
    plain = np.tile(tex, (reps, reps))
    rnd = tileable_noise(n * reps, 2.0, np.random.default_rng(21), 3.0)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    for a, im, t in zip(
            ax, [plain, chosen, rnd],
            ["plain tiling (R*=1.00, C=1.00)",
             f"warped fc=3/T, sigma=0.10T (R*={lattice_R(chosen, reps):.2f}, "
             f"C={tile_corr(chosen, n, reps):.2f})",
             f"fully stochastic (R*~0, C={tile_corr(rnd, n, reps):.2f})"]):
        a.imshow(im, cmap="bone", vmin=-2.2, vmax=2.2)
        a.set_title(t, fontsize=10)
        a.set_xticks(np.arange(0, n * reps + 1, n))
        a.set_yticks(np.arange(0, n * reps + 1, n))
        a.grid(color="r", lw=0.4, alpha=0.5)
        a.tick_params(labelbottom=False, labelleft=False)
    fig.tight_layout()
    fig.savefig("montage.png", dpi=130)
    print("  saved montage.png")

    # PSD illustration: radial spectra plain vs warped
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, im, t in [(ax2[0], plain, "plain tiling PSD"),
                     (ax2[1], chosen, "warped PSD")]:
        P = np.abs(np.fft.fftshift(np.fft.fft2(im))) ** 2
        P = np.log1p(P / P.mean())
        a.imshow(P, cmap="magma")
        a.set_title(t)
        a.axis("off")
    fig2.tight_layout()
    fig2.savefig("psd.png", dpi=130)
    print("  saved psd.png")


if __name__ == "__main__":
    sys.exit(main())

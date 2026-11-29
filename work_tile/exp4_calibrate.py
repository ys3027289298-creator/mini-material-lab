#!/usr/bin/env python3
"""
Calibration v4: multi-seed averages, theory check, operating point.

Theory under test:
  A harmonic f_m = m/T of the LOW band, phase-modulated by a Gaussian random
  displacement with rms sigma, loses line amplitude as
      J_m(sigma) = exp(-2 pi^2 m^2 (sigma/T)^2)
  (ensemble average of exp(i k d) for Gaussian d). The high band is untouched
  so its harmonic lines remain: total residual = warped-low lines + high lines.

Operating point chosen so that:
  (a) CSF-weighted low-band lines fall below ~15% (near the contrast-JND
      floor for suprathreshold periodic structure);
  (b) visible high-band energy (un-warpable residual) is ~10%;
  (c) Jacobian foldover stays a few percent at most.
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
    phase = rng.uniform(0, 2 * np.pi, size=(n, n))
    img = np.fft.ifft2(amp * np.exp(1j * phase)).real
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


def csf(k):
    return (k / (k + 0.8)) * np.exp(-0.5 * (k / 6.6) ** 2)


def line_excess(plane, reps):
    """Per-harmonic line excess over local continuum, plus continuum floor."""
    N = plane.shape[0]
    spec = np.abs(np.fft.fft2(plane)) ** 2
    fx = np.fft.fftfreq(N, d=1.0 / N) / reps
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    kbin = np.round(np.hypot(kx, ky)).astype(int)
    kmax = N // (2 * reps)
    p = np.bincount(kbin.ravel(), spec.ravel(), minlength=kmax + 1)
    c = np.bincount(kbin.ravel(), minlength=kmax + 1)
    p = p / np.maximum(c, 1)
    m = np.arange(1, min(kmax, 10) + 1)
    pfloor = 0.5 * (p[m - 1] + p[np.minimum(m + 1, kmax)])
    excess = np.maximum(p[m] - pfloor, 0.0)
    return m, excess, pfloor


def rep_index(plane, reps):
    m, ex, _ = line_excess(plane, reps)
    return float((csf(m) * ex).sum())


def visible_high_frac(img, fc):
    n = img.shape[0]
    w, k = lowpass(n, fc)
    e = np.abs(np.fft.fft2(img)) ** 2 * csf(k) ** 2
    e[0, 0] = 0.0
    return float(e[w < 0.5].sum() / e.sum())


def foldover(dx, dy):
    j = (1 + np.gradient(dx, axis=1)) * (1 + np.gradient(dy, axis=0)) \
        - np.gradient(dx, axis=0) * np.gradient(dy, axis=1)
    return float((j <= 0).mean())


def theory(m, s):
    return np.exp(-2 * np.pi ** 2 * m ** 2 * s ** 2)


def main():
    n, reps = 128, 6
    seeds = range(8)
    betas = [1.5, 2.0, 2.5]

    print("=== (1) low-band line attenuation vs theory (beta=2, boost=3) ===")
    sigmas = [0.04, 0.06, 0.08, 0.10, 0.13]
    fc = 3.0
    rows = []
    for s in sigmas:
        meas = np.zeros(6)
        for sd in seeds:
            rng = np.random.default_rng(sd)
            tex = tileable_noise(n, 2.0, rng, 3.0)
            lo, _ = split_bands(tex, fc)
            base = render(lo, None, None, None, n, reps)
            rng2 = np.random.default_rng(1000 + sd)
            dx, dy = world_disp(n * reps, reps, 1.5, s * n, rng2)
            warped = render(lo, None, dx, dy, n, reps)
            m0, e0, _ = line_excess(base, reps)
            m1, e1, _ = line_excess(warped, reps)
            idx = m0 <= 6
            meas += np.where(e0[idx] > 1e-12, e1[idx] / np.maximum(e0[idx], 1e-12), np.nan)
        meas /= len(seeds)
        rows.append(meas)
    m = np.arange(1, 7)
    print("m:        ", m)
    for s, r in zip(sigmas, rows):
        print(f"s={s:.2f} meas={np.round(r, 3)}")
    print("theory rows:")
    for s in sigmas:
        print(f"s={s:.2f} pred=", np.round(theory(m, s), 3))

    print("\n=== (2) full pipeline, multi-seed, multi-beta, fc=3, kwarp=1.5 ===")
    print(f"{'beta':>4} {'sigma':>5} {'R/R0':>7} {'fold%':>6} {'Ehi%':>6}")
    for beta in betas:
        for s in [0.0, 0.06, 0.08, 0.10, 0.13]:
            rr, ff, eh = [], [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc)
                R0 = rep_index(render(lo, hi, None, None, n, reps), reps)
                eh.append(visible_high_frac(tex, fc))
                if s == 0.0:
                    rr.append(1.0)
                    ff.append(0.0)
                    continue
                rng2 = np.random.default_rng(2000 + sd)
                dx, dy = world_disp(n * reps, reps, 1.5, s * n, rng2)
                plane = render(lo, hi, dx, dy, n, reps)
                rr.append(rep_index(plane, reps) / R0)
                ff.append(foldover(dx, dy))
            print(f"{beta:>4.1f} {s:>5.2f} {np.mean(rr):>7.3f} "
                  f"{100*np.mean(ff):>6.2f} {100*np.mean(eh):>6.1f}")

    print("\n=== (3) cutoff sweep at sigma=0.08 (mean over seeds/betas) ===")
    print(f"{'fc':>4} {'R/R0':>7} {'Ehi%':>6}")
    for fc2 in [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        rr, eh = [], []
        for beta in betas:
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc2)
                R0 = rep_index(render(lo, hi, None, None, n, reps), reps)
                rng2 = np.random.default_rng(3000 + sd)
                dx, dy = world_disp(n * reps, reps, min(1.5, fc2), 0.08 * n, rng2)
                plane = render(lo, hi, dx, dy, n, reps)
                rr.append(rep_index(plane, reps) / R0)
                eh.append(visible_high_frac(tex, fc2))
        print(f"{fc2:>4.1f} {np.mean(rr):>7.3f} {100*np.mean(eh):>6.1f}")

    print("\n=== (4) operating-point tolerance: +-20% on fc=3 and s=0.08 ===")
    for fc2, s in [(2.4, 0.08), (3.0, 0.08), (3.6, 0.08),
                   (3.0, 0.064), (3.0, 0.096)]:
        rr, ff = [], []
        for beta in betas:
            for sd in seeds:
                rng = np.random.default_rng(sd)
                tex = tileable_noise(n, beta, rng, 3.0)
                lo, hi = split_bands(tex, fc2)
                R0 = rep_index(render(lo, hi, None, None, n, reps), reps)
                rng2 = np.random.default_rng(4000 + sd)
                dx, dy = world_disp(n * reps, reps, min(1.5, fc2), s * n, rng2)
                plane = render(lo, hi, dx, dy, n, reps)
                rr.append(rep_index(plane, reps) / R0)
                ff.append(foldover(dx, dy))
        print(f"fc={fc2:>3.1f} s={s:.3f}  R/R0={np.mean(rr):.3f} "
              f"(+/-{np.std(rr):.3f})  fold={100*np.mean(ff):.2f}%")


if __name__ == "__main__":
    sys.exit(main())

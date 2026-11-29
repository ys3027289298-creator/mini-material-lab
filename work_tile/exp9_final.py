#!/usr/bin/env python3
"""Final held-out confirmation around the two prescribed constants."""
import numpy as np
from scipy.ndimage import map_coordinates

def tileable_noise(n, beta, rng, low_boost=3.0):
    fx = np.fft.fftfreq(n, d=1.0/n)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky); k[0, 0] = 1.0
    psd = k**(-beta) + low_boost*np.exp(-0.5*((k-1.5)/0.7)**2)
    amp = np.sqrt(psd); amp[0, 0] = 0.0
    img = np.fft.ifft2(amp*np.exp(1j*rng.uniform(0, 2*np.pi, (n, n)))).real
    return img/img.std()

def lowpass(size, fc):
    fx = np.fft.fftfreq(size, d=1.0/size)
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    k = np.hypot(kx, ky)
    w = np.where(k <= fc, 1.0, 0.0)
    edge = (k > fc) & (k <= fc+1.0)
    return np.where(edge, 0.5*(1+np.cos(np.pi*(k-fc))), w), k

def split_bands(img, fc):
    w, _ = lowpass(img.shape[0], fc)
    lo = np.fft.ifft2(np.fft.fft2(img)*w).real
    return lo, img-lo

def world_disp(N, reps, k_warp, sig_px, rng):
    w, _ = lowpass(N, k_warp*reps)
    out = []
    for _ in range(2):
        f = np.fft.ifft2(w*np.exp(1j*rng.uniform(0, 2*np.pi, (N, N)))).real
        out.append(f/f.std()*sig_px)
    return out

def render(lo, hi, dx, dy, n, reps):
    N = n*reps
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    plane = np.tile(hi, (reps, reps))
    if dx is None:
        return plane + np.tile(lo, (reps, reps))
    return plane + map_coordinates(lo, [np.mod(yy+dy, n), np.mod(xx+dx, n)],
                                   order=3, mode="wrap", prefilter=False)

def csf(k):
    return (k/(k+0.8))*np.exp(-0.5*(k/6.6)**2)

def lattice_R(plane, reps):
    N = plane.shape[0]
    fx = np.fft.fftfreq(N, d=1.0/N)/reps
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    w = csf(np.hypot(kx, ky)); w[0, 0] = 0.0
    e = np.abs(np.fft.fft2(plane))**2 * w
    a, b = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    lat = (a % reps == 0) & (b % reps == 0)
    L = e[lat].sum()/e.sum()
    null = 1.0/reps**2
    return (L-null)/(1-null)

def tile_corr(plane, n, reps):
    N = plane.shape[0]
    fx = np.fft.fftfreq(N, d=1.0/N)/reps
    kx, ky = np.meshgrid(fx, fx, indexing="ij")
    w = csf(np.hypot(kx, ky)); w[0, 0] = 0.0
    spec = np.fft.fft2(plane)*w
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(spec)**2).real)
    c = N//2
    return ac[c+n, c]/ac[c, c]

def foldover(dx, dy):
    j = ((1+np.gradient(dx, axis=1))*(1+np.gradient(dy, axis=0))
         - np.gradient(dx, axis=0)*np.gradient(dy, axis=1))
    return (j <= 0).mean()

n, reps = 96, 6
val = list(range(200, 220))   # 20 fresh seeds, never used in fitting
print(f"{'config':>22} {'R*':>6} {'C_tile':>7} {'fold%':>6}")
def evaluate(fc, s, kw, label):
    rl, ct, ff = [], [], []
    for sd in val:
        rng = np.random.default_rng(sd)
        tex = tileable_noise(n, 2.0, rng)
        lo, hi = split_bands(tex, fc)
        if s == 0:
            plane = render(lo, hi, None, None, n, reps); f = 0.0
        else:
            rng2 = np.random.default_rng(5000+sd)
            dx, dy = world_disp(n*reps, reps, kw, s*n, rng2)
            plane = render(lo, hi, dx, dy, n, reps)
            f = foldover(dx, dy)
        rl.append(lattice_R(plane, reps)); ct.append(tile_corr(plane, n, reps)); ff.append(f)
    print(f"{label:>22} {np.mean(rl):>6.3f} {np.mean(ct):>7.3f} {100*np.mean(ff):>6.2f}")

evaluate(3.0, 0.0,  1.0, "plain tiling")
for s in (0.08, 0.10, 0.12):
    evaluate(3.0, s, 1.0, f"fc=3 s={s:.2f} (-20%/nom/+20%)")
for fc in (2.4, 3.6):
    evaluate(fc, 0.10, 1.0, f"fc={fc:.1f} s=0.10")
# aggressive end of the error box
evaluate(3.6, 0.12, 1.0, "fc=3.6 s=0.12 (corner)")
evaluate(2.4, 0.08, 1.0, "fc=2.4 s=0.08 (corner)")
# random null
rn = [lattice_R(tileable_noise(n*reps, 2.0, np.random.default_rng(sd)), reps)
      for sd in range(300, 320)]
print(f"{'random null':>22} {np.mean(rn):>6.3f}")

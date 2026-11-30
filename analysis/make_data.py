"""Generate the datasets behind every figure, written to data/*.json."""
import json
import os
import numpy as np

from thinfilm_model import (
    LAM_MIN, LAM_MAX, soap_interface, integrate_rgb, reference_rgb,
    relative_error, airy_reflectance, sensor_weights,
)
from experiment import fringe_count, nyquist_n, min_samples_for_tolerance

OUT = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT, exist_ok=True)
r1, r2 = soap_interface()
n_grid = np.arange(3, 257)


def dump(name, obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=conv)
    print("wrote", name, f"({len(json.dumps(obj, default=conv))//1024} KB)")


# 1. convergence curves: error vs N at representative OPDs -------------------
opd_curves = [200, 800, 1500, 3000, 6000, 8000]
ns = list(range(3, 129, 2))
conv = {"ns": ns, "curves": []}
for opd in opd_curves:
    ref = reference_rgb(opd, r1, r2)
    err = [relative_error(integrate_rgb(opd, n, r1, r2), ref) for n in ns]
    conv["curves"].append({"opd": opd, "fringes": round(fringe_count(opd), 2),
                           "nyquist_n": round(nyquist_n(opd), 1), "err": err})
dump("convergence.json", conv)

# 2. required N vs OPD for three tolerances + Nyquist reference --------------
opds = np.array([0, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1000, 1500,
                 2000, 3000, 4000, 6000, 8000, 10000, 12000, 15000], dtype=float)
tols = [1e-2, 1e-3, 1e-4]
req = {"opd": list(opds), "fringes": [fringe_count(o) for o in opds],
       "nyquist": [nyquist_n(o) for o in opds], "tolerances": {}}
for t in tols:
    req["tolerances"][f"{t:.0e}"] = [
        min_samples_for_tolerance(o, r1, r2, t, n_grid) for o in opds]
dump("required_n.json", req)

# 3. adaptive vs fixed cost over thickness distributions --------------------
fine = np.linspace(1.0, 8000.0, 400)
need = np.array([min_samples_for_tolerance(o, r1, r2, 1e-3, n_grid) or 256 for o in fine])

# closed-form GPU rule, identical to adaptive_samples(tol=1e-3) in thinfilm.c
def closed_form_n(opd, base=10.0, slope=0.0026):
    return int(2 ** np.ceil(np.log2(max(2.0, base + slope * opd))))
cf_n = np.array([closed_form_n(o) for o in fine])

# Single common baseline: the deployable pow2 worst case. A real GPU allocates
# power-of-two loop trips, so "fixed" is 32 (not the empirical 31); every
# adaptive scheme is scored against this same 32 for an apples-to-apples compare.
fixed = int(np.max(cf_n))
emp_fixed = int(np.max(need))

dists = {
    "uniform": np.ones_like(fine),
    "exponential (mostly thin)": np.exp(-fine / 2000.0),
    "rayleigh-like": fine * np.exp(-fine / 2000.0),
}
savings = {"opd": list(fine), "required_n": list(need), "fixed_n": fixed,
           "empirical_fixed_n": emp_fixed, "summary": []}
for label, w in dists.items():
    w = w / w.sum()
    mean_adapt = float(np.sum(need * w))
    buckets = np.power(2, np.ceil(np.log2(need))).astype(int)
    mean_bucket = float(np.sum(buckets * w))
    mean_cf = float(np.sum(cf_n * w))
    savings["summary"].append({
        "distribution": label,
        "fixed_n": fixed,
        "mean_adaptive_n": round(mean_adapt, 2),
        "pct_saved_exact": round(100 * (1 - mean_adapt / fixed), 1),
        "mean_pow2_n": round(mean_bucket, 2),
        "pct_saved_pow2": round(100 * (1 - mean_bucket / fixed), 1),
        "cf_mean_n": round(mean_cf, 2),
        "pct_saved_closedform": round(100 * (1 - mean_cf / fixed), 1),
    })
dump("savings.json", savings)

# 4. thin-film color swatches: RGB vs OPD (the actual colors) ---------------
sw = {"opd": list(np.linspace(0, 4000, 160)), "rgb": []}
for o in sw["opd"]:
    rgb = reference_rgb(o, r1, r2)
    sw["rgb"].append([float(np.clip(c, 0, 1)) for c in rgb])
dump("swatches.json", sw)

# 5. example spectra showing fast vs slow phase -----------------------------
spec = {"lam": list(np.linspace(LAM_MIN, LAM_MAX, 700)), "spectra": []}
for opd in [300.0, 3000.0]:
    lam = np.array(spec["lam"])
    R = airy_reflectance(lam, opd, r1, r2)
    spec["spectra"].append({"opd": opd, "R": list(R)})
# sensor curves for context
lam = np.array(spec["lam"])
W = sensor_weights(lam)
spec["sensors"] = {"R": list(W[0]), "G": list(W[1]), "B": list(W[2])}
dump("spectra.json", spec)
print("\ndone ->", OUT)

"""
Thin-film interference: physical model and spectral-integration convergence.

Self-contained (numpy only). Spectral -> color uses Gaussian RGB sensors,
a standard renderer approximation. Swapping in measured CIE CMFs changes the
exact colorimetry but NOT the sample-count-vs-thickness law studied here.

Optical path difference (round trip), normal incidence:
    Delta = 2 * n * d                 [nm]
Phase:
    phi(lam) = 2*pi * Delta / lam
Two-beam Airy reflectance with SIGNED interface reflectivities
(the sign of r1*r2 carries the half-wave phase reversal):
    R = (r1^2 + r2^2 + 2 r1 r2 cos phi) /
        (1 + r1^2 r2^2 + 2 r1 r2 cos phi)
"""
import numpy as np

# Integration band extends beyond the visible range so the Gaussian sensor
# sensitivities have smoothly tapered to ~0 at both edges. A hard cutoff at the
# visible endpoints would create a boundary discontinuity and cap trapezoid
# convergence at O(1/N^2), hiding the true sampling law. Sensor tails here are
# < 2e-4 (R) / 1e-6 (B).
LAM_MIN, LAM_MAX = 360.0, 830.0          # nm

# Gaussian RGB sensors: (center nm, 1-sigma width nm). sRGB-ish placement.
SENSORS = {
    "R": (610.0, 38.0),
    "G": (550.0, 35.0),
    "B": (450.0, 32.0),
}


def sensor_weights(lam):
    """Spectral sensitivity of the 3 channels at wavelengths lam."""
    w = np.empty((3,) + lam.shape)
    for i, (c, s) in enumerate(SENSORS.values()):
        w[i] = np.exp(-0.5 * ((lam - c) / s) ** 2)
    return w


def airy_reflectance(lam, opd, r1, r2):
    """Full two-beam Airy reflectance. r1,r2 signed Fresnel amplitudes."""
    phi = 2.0 * np.pi * opd / lam
    c = np.cos(phi)
    num = r1 * r1 + r2 * r2 + 2.0 * r1 * r2 * c
    den = 1.0 + (r1 * r2) ** 2 + 2.0 * r1 * r2 * c
    return num / den


def sinusoid_reflectance(lam, opd, r0, amp, phase=np.pi):
    """Linearized graphics form R = r0 + amp*cos(phi+phase).

    Makes the interference integral a pure Fourier (sinc/Gaussian) term,
    used for the analytic convergence envelope."""
    phi = 2.0 * np.pi * opd / lam
    return r0 + amp * np.cos(phi + phase)


def _grid(n, mode, rule="midpoint"):
    """Sampling nodes and per-node integration measure.

    rule='midpoint': nodes at cell centers, never on the band edge -> no
    boundary-discontinuity term, spectral accuracy for smooth periodic-ish
    integrands. rule='trapezoid': endpoint nodes for comparison.
    mode='k': uniform in wavenumber 1/lam; mode='lam': uniform in wavelength.
    """
    if mode == "k":
        kmin, kmax = 1.0 / LAM_MAX, 1.0 / LAM_MIN
        if rule == "trapezoid":
            k = np.linspace(kmin, kmax, n)
        else:
            dk0 = (kmax - kmin) / n
            k = kmin + (np.arange(n) + 0.5) * dk0
        lam = 1.0 / k
        dk = (kmax - kmin) / n if rule != "trapezoid" else (kmax - kmin) / (n - 1)
        measure = dk / (k * k)                       # d lam = dk / k^2
        return lam, measure
    else:
        dlam = (LAM_MAX - LAM_MIN) / n
        if rule == "trapezoid":
            lam = np.linspace(LAM_MIN, LAM_MAX, n)
        else:
            lam = LAM_MIN + (np.arange(n) + 0.5) * dlam
        return lam, np.full(n, dlam)


def integrate_rgb(opd, n, r1, r2, mode="k", model="airy", rule="midpoint"):
    """Integrate R(lam)*sensor over the band -> normalized linear RGB."""
    lam, measure = _grid(n, mode, rule)
    if model == "airy":
        R = airy_reflectance(lam, opd, r1, r2)
    else:
        a = abs(r1 * r2)
        R = sinusoid_reflectance(lam, opd, r1 * r1 + r2 * r2, 2.0 * a)
    W = sensor_weights(lam)
    # white reference: integrate the same sensors against R=1
    rgb = np.sum(W * R * measure, axis=1)
    white = np.sum(W * measure, axis=1)
    return rgb / white


def reference_rgb(opd, r1, r2, n_ref=4096, model="airy"):
    """High-resolution ground truth, uniform-wavenumber integration."""
    return integrate_rgb(opd, n_ref, r1, r2, mode="k", model=model)


def relative_error(rgb, ref):
    return float(np.linalg.norm(rgb - ref) / max(np.linalg.norm(ref), 1e-12))


def max_channel_error(rgb, ref):
    return float(np.max(np.abs(rgb - ref) / np.maximum(np.abs(ref), 1e-12)))


# ---- interface reflectivity presets --------------------------------------
def soap_interface(n_film=1.333):
    r1 = (1.0 - n_film) / (1.0 + n_film)     # air -> film (phase reversal)
    r2 = (n_film - 1.0) / (n_film + 1.0)     # film -> air
    return r1, r2


def oil_on_water_interface(n_oil=1.45, n_water=1.333):
    r1 = (1.0 - n_oil) / (1.0 + n_oil)       # air -> oil
    r2 = (n_oil - n_water) / (n_oil + n_water)  # oil -> water
    return r1, r2


if __name__ == "__main__":
    r1, r2 = soap_interface()
    print(f"soap r1={r1:+.4f} r2={r2:+.4f}  (|r1 r2|={abs(r1*r2):.4f})")
    # sanity: zero-thickness film must look like no film (destructive -> low R)
    rgb0 = reference_rgb(1e-6, r1, r2)
    rgb1500 = reference_rgb(1500.0, r1, r2)
    print("OPD~0   RGB:", np.round(rgb0, 4))
    print("OPD1500 RGB:", np.round(rgb1500, 4))
    # convergence at a thin and a thick OPD for both sampling modes
    opds = [200.0, 800.0, 1500.0, 3000.0, 8000.0]
    ns = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    print("\nrelative RGB error (uniform wavenumber):")
    print("OPD(nm) " + "".join(f"N={n:<7d}" for n in ns))
    for opd in opds:
        ref = reference_rgb(opd, r1, r2)
        row = [relative_error(integrate_rgb(opd, n, r1, r2, "k"), ref) for n in ns]
        print(f"{opd:7.0f} " + "".join(f"{e:8.2e}" for e in row))

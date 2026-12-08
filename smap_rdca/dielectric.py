"""Mironov et al. (2009) soil dielectric model, vectorized.

Direct port of the developers' ``soil_fun_mironov.m`` (same constants, same
branch rule ``mv <= mvt``), working on arrays. It also returns the derivative
of the permittivity with respect to soil moisture, used by the retrieval.

Inputs follow the reference code: clay as a fraction (0-1), frequency in GHz.
"""
import numpy as np

FREQ_GHZ = 1.41          # SMAP L-band frequency used by the retrieval (ATBD p.11)

_EPS_VACUUM = 8.854e-12  # F/m
_EPS_INF = 4.9


def _debye(eps_static, tau, sigma, w):
    """Real and imaginary permittivity of water from a Debye relaxation plus conductivity (Eqn 16)."""
    d = 1.0 + (w * tau) ** 2
    real = _EPS_INF + (eps_static - _EPS_INF) / d
    imag = (eps_static - _EPS_INF) / d * (w * tau) + sigma / (w * _EPS_VACUUM)
    return real, imag


def _refractive(real, imag):
    """Refractive index n and normalized attenuation k from a complex permittivity (Eqn 14)."""
    a = np.sqrt(real ** 2 + imag ** 2)
    return np.sqrt(a + real) / np.sqrt(2.0), np.sqrt(a - real) / np.sqrt(2.0)


def mironov(sm, clay_fraction, freq_ghz=FREQ_GHZ, derivative=False):
    """Complex relative permittivity of moist soil (Mironov et al. 2009).

    Parameters
    ----------
    sm : array_like
        Volumetric soil moisture (m3/m3).
    clay_fraction : array_like
        Clay fraction (0-1), as in the SMAP field ``clay_fraction``.
    freq_ghz : float
        Frequency (GHz).
    derivative : bool
        Also return d(eps)/d(sm).

    Returns
    -------
    eps : ndarray of complex128
        Relative permittivity, imaginary part positive. NaN where an input is NaN.
    deps : ndarray of complex128, only if ``derivative``
        d(eps)/d(sm). At ``sm == mvt`` this is the derivative of the lower branch.
    """
    sm, clay_fraction = np.broadcast_arrays(np.asarray(sm, dtype=np.float64),
                                            np.asarray(clay_fraction, dtype=np.float64))
    C = clay_fraction * 100.0                                    # clay (%), as in the reference
    w = 2.0 * np.pi * freq_ghz * 1e9

    nd = 1.634 - 0.539e-2 * C + 0.2748e-4 * C ** 2               # Eqn 17
    kd = 0.03952 - 0.04038e-2 * C                                # Eqn 18
    mvt = 0.02863 + 0.30673e-2 * C                               # Eqn 19
    eps0b = 79.8 - 85.4e-2 * C + 32.7e-4 * C ** 2                # Eqn 20
    taub = 1.062e-11 + 3.450e-12 * 1e-2 * C                      # Eqn 21
    sigb = 0.3112 + 0.467e-2 * C                                 # Eqn 22
    sigu = 0.3631 + 1.217e-2 * C                                 # Eqn 23
    eps0u = 100.0                                                # Eqn 24
    tauu = 8.5e-12                                               # Eqn 25

    nb, kb = _refractive(*_debye(eps0b, taub, sigb, w))          # bound water
    nu, ku = _refractive(*_debye(eps0u, tauu, sigu, w))          # free water

    low = sm <= mvt                                              # NaN sm goes to the upper branch and stays NaN
    nm = np.where(low, nd + (nb - 1.0) * sm, nd + (nb - 1.0) * mvt + (nu - 1.0) * (sm - mvt))   # Eqn 12
    km = np.where(low, kd + kb * sm, kd + kb * mvt + ku * (sm - mvt))                          # Eqn 13
    root = nm + 1j * km
    eps = root * root                                            # = nm^2 - km^2 + 2i nm km (Eqn 11)
    if not derivative:
        return eps
    dnm = np.where(low, nb - 1.0, nu - 1.0)
    dkm = np.where(low, kb, ku)
    deps = 2.0 * root * (dnm + 1j * dkm)
    return eps, deps

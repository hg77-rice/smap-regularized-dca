"""Mironov et al. (2009) mineralogy-based soil dielectric mixing model (Step 1 of the RTM).

Computes complex relative soil permittivity ``eps = eps' + i*eps''`` from volumetric soil
moisture, clay fraction, and microwave frequency. Direct, vectorized port of the
developers' ``_matlab/soil_fun_mironov.m`` (same empirical constants and ``sm <= mvt``
branch rule), extended with ``d(eps)/d(sm)`` for the inverse retrieval and DA Jacobians.

Four computation stages:
    1. Clay-% regressions: compute dry soil optical parameters, transition moisture ``mvt``,
       and bound/free soil-water Debye parameters from ``C = clay_fraction * 100``.
    2. Debye relaxation:   evaluate bound and free soil-water permittivity at ``w = 2*pi*f``.
    3. Refractive index:   convert water permittivities to complex ``(n, k)``.
    4. Two-regime mixing:  mix dry soil and water linearly in ``(n, k)`` across ``sm <= mvt``
       (bound water) and ``sm > mvt`` (free water), then square ``(nm + i*km)^2`` to get ``eps``.

Unit convention: ``clay_fraction`` must be a fraction in **[0, 1]** (NOT percent; divide
HydroBlocks ``clay`` % by 100.0).
"""
import numpy as np

FREQ_GHZ = 1.41          # SMAP L-band center frequency in GHz (ATBD p.11)

_EPS_VACUUM = 8.854e-12  # vacuum permittivity in F/m (matches MATLAB soil_fun_mironov.m)
_EPS_INF = 4.9           # high-frequency dielectric limit of water (dimensionless; Section IV)


def _debye(eps_static, tau, sigma, w):
    """Complex permittivity of bound or free soil water via Debye relaxation + conductivity (Eqn 16).

    Note that both bound and free soil water here represent soil pore solutions with
    dissolved ions (via conductivity ``sigma``), not distilled pure water.

    Parameters
    ----------
    eps_static : float or ndarray
        Static (low-frequency) relative permittivity of the water phase.
    tau : float or ndarray
        Relaxation time constant (s).
    sigma : float or ndarray
        Effective ionic conductivity (S/m).
    w : float
        Angular microwave frequency ``2 * pi * f`` (rad/s).

    Returns
    -------
    real, imag : float or ndarray
        Real and positive-imaginary parts of the water relative permittivity.
    """
    d = 1.0 + (w * tau) ** 2                                              # d is Debye dispersion denominator 1 + (w*tau)^2
    real = _EPS_INF + (eps_static - _EPS_INF) / d                         # real is in-phase water permittivity eps'
    imag = (eps_static - _EPS_INF) / d * (w * tau) + sigma / (w * _EPS_VACUUM)  # imag is lossy permittivity eps''
    return real, imag


def _refractive(real, imag):
    """Refractive index ``n`` and normalized attenuation ``k`` from complex permittivity (Eqn 14).

    Equivalent to the real and imaginary parts of the complex square root
    ``sqrt(real + i * imag) = n + i * k``.

    Parameters
    ----------
    real, imag : float or ndarray
        Real and imaginary parts of relative permittivity.

    Returns
    -------
    n, k : float or ndarray
        Refractive index ``n`` and normalized attenuation coefficient ``k`` (dimensionless).
    """
    a = np.sqrt(real ** 2 + imag ** 2)                                    # a is complex magnitude |eps|
    return np.sqrt(a + real) / np.sqrt(2.0), np.sqrt(a - real) / np.sqrt(2.0)


def mironov(sm, clay_fraction, freq_ghz=FREQ_GHZ, derivative=False):
    """Complex relative permittivity of moist mineral soil (Mironov et al. 2009).

    Parameters
    ----------
    sm : array_like
        Volumetric soil moisture (m3/m3).
    clay_fraction : array_like
        Soil clay fraction in **[0, 1]** (as in SMAP ``clay_fraction``; NOT percent).
        Raises ``ValueError`` if any finite value is outside ``[0, 1]``.
    freq_ghz : float, optional
        Microwave frequency in GHz; default ``1.41`` (SMAP L-band).
    derivative : bool, optional
        If True, also return exact analytical ``d(eps)/d(sm)`` for ``model.tb_hv(..., jacobian=True)``.

    Returns
    -------
    eps : ndarray of complex128
        Relative soil permittivity (positive imaginary part). ``NaN`` where an input is ``NaN``.
    deps : ndarray of complex128, only if ``derivative=True``
        Exact partial derivative ``d(eps)/d(sm)`` [per (m3/m3)]. At ``sm == mvt`` this returns
        the lower-branch (bound-water) derivative.

    Notes
    -----
    Mironov et al. (2009) separates soil water into two physical regimes at the transition
    moisture ``mvt = 0.02863 + 0.30673e-2 * C`` (where ``C = 100 * clay_fraction`` in %):

    - **Bound water (``sm <= mvt``):** initial water molecules cling tightly to clay particle
      surfaces and cannot rotate freely in an electric field -> lower permittivity (``nb, kb``).
    - **Free / unbound water (``sm > mvt``):** once clay surfaces are coated, additional water
      sits freely in soil pores and rotates easily -> steeper permittivity slope (``nu, ku``).

    Higher clay content provides more mineral surface area and therefore a higher ``mvt``.
    Because the mixing slope switches from ``(nb - 1, kb)`` to ``(nu - 1, ku)`` at
    ``sm == mvt``, ``eps(sm)`` is continuous everywhere with a slope kink at ``mvt``
    (handled cleanly by ``retrieval._kink_minimum``). Mironov (2009) omits soil temperature
    dependence.
    """
    sm, clay_fraction = np.broadcast_arrays(np.asarray(sm, dtype=np.float64),
                                            np.asarray(clay_fraction, dtype=np.float64))
    with np.errstate(invalid="ignore"):
        bad_clay = (clay_fraction < 0.0) | (clay_fraction > 1.0)
    if np.any(bad_clay):
        raise ValueError("clay_fraction must be in [0, 1] (not percent; divide by 100.0)")
    C = clay_fraction * 100.0                                    # C is clay content in percent (0-100)
    w = 2.0 * np.pi * freq_ghz * 1e9                             # w is angular frequency in rad/s

    # Empirical mineral-soil regressions from Curtis, Dobson, and Hallikainen datasets (Eqns 17-25):
    nd = 1.634 - 0.539e-2 * C + 0.2748e-4 * C ** 2               # nd is dry-soil refractive index (Eqn 17)
    kd = 0.03952 - 0.04038e-2 * C                                # kd is dry-soil normalized attenuation (Eqn 18)
    mvt = 0.02863 + 0.30673e-2 * C                               # mvt is bound-to-free transition moisture (Eqn 19)
    eps0b = 79.8 - 85.4e-2 * C + 32.7e-4 * C ** 2                # eps0b is bound soil water static permittivity (Eqn 20)
    taub = 1.062e-11 + 3.450e-12 * 1e-2 * C                      # taub is bound soil water relaxation time in s (Eqn 21)
    sigb = 0.3112 + 0.467e-2 * C                                 # sigb is bound soil water conductivity in S/m (Eqn 22)
    sigu = 0.3631 + 1.217e-2 * C                                 # sigu is free soil water conductivity in S/m (Eqn 23)
    eps0u = 100.0                                                # eps0u is free soil water static permittivity (Eqn 24)
    tauu = 8.5e-12                                               # tauu is free soil water relaxation time in s (Eqn 25)

    nb, kb = _refractive(*_debye(eps0b, taub, sigb, w))          # nb, kb are refractive index & attenuation of bound water
    nu, ku = _refractive(*_debye(eps0u, tauu, sigu, w))          # nu, ku are refractive index & attenuation of free water

    # Two-regime linear refractive-index mixing (bound water for sm <= mvt, free water above mvt).
    low = sm <= mvt                                              # low masks bound-water regime; NaN sm stays NaN in upper branch
    nm = np.where(low, nd + (nb - 1.0) * sm, nd + (nb - 1.0) * mvt + (nu - 1.0) * (sm - mvt))   # nm is moist soil refractive index (Eqn 12)
    km = np.where(low, kd + kb * sm, kd + kb * mvt + ku * (sm - mvt))                          # km is moist soil attenuation (Eqn 13)
    root = nm + 1j * km                                          # root is complex refractive index nm + i*km
    eps = root * root                                            # eps is relative permittivity nm^2 - km^2 + 2i*nm*km (Eqn 11)
    if not derivative:
        return eps
    dnm = np.where(low, nb - 1.0, nu - 1.0)                      # dnm is d(nm)/d(sm) on the active branch
    dkm = np.where(low, kb, ku)                                  # dkm is d(km)/d(sm) on the active branch
    deps = 2.0 * root * (dnm + 1j * dkm)                         # deps is d(eps)/d(sm) = 2 * root * d(root)/d(sm)
    return eps, deps

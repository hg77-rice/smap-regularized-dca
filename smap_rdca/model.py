"""Zero-order L-band (1.41 GHz) tau-omega microwave radiative transfer model (RTM).

Computes SMAP horizontal (H) and vertical (V) surface brightness temperatures (TB_H, TB_V)
from soil moisture and canopy opacity. Direct, vectorized port of the developers'
MATLAB forward RTM (``soil_fun_mironov.m``, ``reflcoeff.m``, and ``model_function.m``):

    1. Soil permittivity:   eps = mironov(sm, clay_fraction, freq_ghz)
    2. Smooth Fresnel:      rv, rh = fresnel(eps, theta);  r*_p = |r_p|^2
    3. H-Q roughness:       rs_p = [(1 - Q) r*_p + Q r*_q] * exp(-h cos^N(theta)),  N = 2
    4. Slant tau-omega:     g = exp(-tau)   (tau is SLANT opacity: tau_theta = tau_nadir * sec(theta))
                            TB_p = T (1 - rs_p) g                 [attenuated soil emission]
                                 + T (1 - omega) (1 - g)          [direct canopy upward emission]
                                 + T (1 - omega) (1 - g) rs_p g   [canopy emission reflected by soil]

with a single effective temperature ``T`` for soil and canopy, and the same slant ``tau``
and single-scattering albedo ``omega`` for H and V (Chaubell et al. 2022, eqs. 2-3;
SMAP L2/L3 Passive ATBD Rev. G p.18).

Conventions:
- For SMAP R-DCA, ``Q = 0.1771 * h`` (ATBD p.39); for legacy SCA, ``Q = 0``.
  Note that ATBD Rev. G p.18 text accidentally swaps ``Q`` and ``(1 - Q)``; Chaubell's
  ``model_function.m`` and this module place ``(1 - Q)`` on co-pol ``r*_p``.
- SMAP product fields ``vegetation_opacity_dca`` and ``vegetation_opacity_scav`` already
  include ``sec(theta)``, so ``g = exp(-tau)`` has NO ``sec(theta)`` factor.
"""
import numpy as np

from .dielectric import FREQ_GHZ, mironov

Q_PER_H = 0.1771          # polarization mixing per unit roughness, DCA (ATBD p.39; P p.103)
NR = (2, 2)               # roughness exponent N for (H, V) in exp(-h cos^N theta) (model_function.m; ATBD p.18)


def _check_angle_deg(angle_deg):
    """Validate that all finite incidence angles (degrees) lie in [0, 90)."""
    ang = np.asarray(angle_deg, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        bad = (ang < 0.0) | (ang >= 90.0)
    if np.any(bad):
        raise ValueError("angle_deg must be in [0, 90) degrees")
    return ang


def nadir_to_slant_tau(tau_nadir, angle_deg):
    """Convert nadir vegetation optical depth ``tau_nadir`` to slant VOD ``tau_nadir / cos(theta)``."""
    ang = _check_angle_deg(angle_deg)
    return np.asarray(tau_nadir, dtype=np.float64) / np.cos(np.deg2rad(ang))


def slant_to_nadir_tau(tau_slant, angle_deg):
    """Convert slant vegetation optical depth ``tau_slant`` to nadir VOD ``tau_slant * cos(theta)``."""
    ang = _check_angle_deg(angle_deg)
    return np.asarray(tau_slant, dtype=np.float64) * np.cos(np.deg2rad(ang))


def fresnel(eps, theta, derivative=False):
    """Complex Fresnel wave-amplitude reflection coefficients (rv, rh) of a smooth surface.

    Vectorized port of ``_matlab/reflcoeff.m``. Computes complex reflection amplitudes
    for air-to-soil incidence angle ``theta`` (in **radians**) and complex relative soil
    permittivity ``eps``. Power reflectivities (``R*_V = |rv|^2``, ``R*_H = |rh|^2``) are
    formed inside ``tb_hv()``.

    Parameters
    ----------
    eps : array_like of complex128
        Complex relative permittivity of the soil (from ``dielectric.mironov``).
    theta : array_like of float64
        Incidence angle in **radians** (note: ``tb_hv`` converts degrees to radians).
    derivative : bool, optional
        If True, also return quotient-rule derivatives ``d(rv)/d(eps)`` and ``d(rh)/d(eps)``.

    Returns
    -------
    rv, rh : ndarray of complex128
        Smooth-surface V-pol and H-pol complex amplitude reflection coefficients.
    drv, drh : ndarray of complex128, only if ``derivative=True``
        Exact partial derivatives ``d(rv)/d(eps)`` and ``d(rh)/d(eps)`` used by the
        chain rule in ``tb_hv(..., jacobian=True)``.

    Notes
    -----
    For all oblique incidence angles below the soil pseudo-Brewster angle (~63-79 deg,
    including SMAP's ~40 deg), ``|rh|^2 > |rv|^2`` so bare H-pol soil emission is cooler
    than V-pol soil emission.
    """
    c = np.cos(theta)                            # c is cos(incidence angle)
    sq = np.sqrt(eps - np.sin(theta) ** 2)       # sq is vertical wavenumber term sqrt(eps - sin^2 theta)
    a = eps * c                                  # a is eps * cos(theta), numerator term for V-pol
    rv = (a - sq) / (a + sq)                     # rv is V-pol smooth Fresnel amplitude reflection
    rh = (c - sq) / (c + sq)                     # rh is H-pol smooth Fresnel amplitude reflection
    if not derivative:
        return rv, rh
    # Quotient rule using d(sq)/d(eps) = 0.5 / sq and d(a)/d(eps) = c:
    dsq = 0.5 / sq                               # dsq is d(sq)/d(eps)
    drv = 2.0 * (c * sq - a * dsq) / (a + sq) ** 2  # drv is d(rv)/d(eps)
    drh = -2.0 * c * dsq / (c + sq) ** 2         # drh is d(rh)/d(eps)
    return rv, rh, drv, drh


def tb_hv(sm, tau, temp, omega, h, clay_fraction, angle_deg, q=None, nr=NR, freq_ghz=FREQ_GHZ,
          jacobian=False):
    """Forward tau-omega radiative transfer model (RTM) for SMAP H and V brightness temperatures.

    Vectorized port of ``_matlab/model_function.m`` with SMAP R-DCA defaults and optional
    exact analytical sensitivities (Jacobian) with respect to ``sm`` and ``tau``.

    Parameters
    ----------
    sm : array_like
        Volumetric soil moisture (m3/m3).
    tau : array_like
        Slant vegetation optical depth / opacity (dimensionless nepers; already includes
        ``sec(theta)``, as in SMAP ``vegetation_opacity_scav`` and ``_dca``).
    temp : array_like
        Effective radiating temperature for both soil and canopy (K).
    omega : array_like
        Canopy single-scattering albedo (dimensionless; e.g., SMAP ``albedo_dca``).
    h : array_like
        Surface roughness parameter (dimensionless; e.g., SMAP ``roughness_coefficient_dca``).
    clay_fraction : array_like
        Soil clay fraction in **[0, 1]** (NOT percent; divide HydroBlocks ``clay`` by 100.0).
        Raises ``ValueError`` (via ``mironov``) if any finite value is outside ``[0, 1]``.
    angle_deg : array_like
        Sensor incidence angle in **degrees** (converted internally to radians).
    q : array_like, optional
        H/V polarization mixing factor. Defaults to ``Q_PER_H * h`` (``0.1771 * h`` for DCA);
        pass ``q=0.0`` for legacy SCA behavior.
    nr : tuple of (int, int), optional
        Cosine roughness exponents ``(N_h, N_v)`` for H and V; default ``(2, 2)``.
    freq_ghz : float, optional
        Microwave frequency in GHz; default ``1.41`` (SMAP L-band).
    jacobian : bool, optional
        If True, also return the 4 exact partial derivatives of ``(TB_H, TB_V)`` with
        respect to ``(sm, tau)``. Leave ``False`` for pure forward RTM calls.

    Returns
    -------
    tbh, tbv : ndarray of float64
        Simulated H-pol and V-pol brightness temperatures (K).
    dtbh_dsm, dtbv_dsm, dtbh_dtau, dtbv_dtau : ndarray of float64, only if ``jacobian=True``
        Exact analytical partial derivatives ``d(TB_H)/d(sm)``, ``d(TB_V)/d(sm)`` [K/(m3/m3)],
        and ``d(TB_H)/d(tau)``, ``d(TB_V)/d(tau)`` [K/neper].

    Notes
    -----
    - ``retrieval.retrieve()`` toggles ``jacobian=True`` internally during Levenberg-Marquardt
      steps and leaves it ``False`` for the initial grid scan and trial checks.
    - For a forward-only HydroBlocks HRU operator (``calc_tb.py`` or EnKF), keep ``jacobian=False``;
      for variational DA / EKF or autodiff gradient verification, set ``jacobian=True``.
    """
    # Broadcast all inputs to one shape; q takes part so a scalar state with an array q also works.
    q = Q_PER_H * np.asarray(h, dtype=np.float64) if q is None else q   # q is H/V polarization mixing factor
    sm, tau, temp, omega, h, clay_fraction, angle_deg, q = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (sm, tau, temp, omega, h, clay_fraction, angle_deg, q)))
    # old (q not broadcast; scalar inputs with an array q failed):
    # sm, tau, temp, omega, h, clay_fraction, angle_deg = np.broadcast_arrays(
    #     *(np.asarray(v, dtype=np.float64) for v in (sm, tau, temp, omega, h, clay_fraction, angle_deg)))
    # q = Q_PER_H * h if q is None else np.broadcast_to(np.asarray(q, dtype=np.float64), sm.shape)
    theta = np.deg2rad(angle_deg)                # theta is incidence angle in radians
    c = np.cos(theta)                            # c is cos(theta)

    # Step 1 (Mironov soil permittivity) & Step 2 (smooth-surface Fresnel reflection).
    if jacobian:
        eps, deps = mironov(sm, clay_fraction, freq_ghz, derivative=True)  # eps is soil permittivity; deps is d(eps)/d(sm)
        rv, rh, drv, drh = fresnel(eps, theta, derivative=True)            # drv, drh are d(rv, rh)/d(eps)
    else:
        eps = mironov(sm, clay_fraction, freq_ghz)   # eps is complex soil relative permittivity
        rv, rh = fresnel(eps, theta)                 # rv, rh are complex Fresnel amplitude reflectivities
    Rv = np.abs(rv) ** 2                             # Rv is smooth V-pol power reflectivity |rv|^2
    Rh = np.abs(rh) ** 2                             # Rh is smooth H-pol power reflectivity |rh|^2

    # Step 3: H-Q surface roughness damping exp(-h cos^N theta) and H/V polarization mixing.
    att_h = np.exp(-h * c ** nr[0])                  # att_h is H-pol roughness damping factor
    att_v = np.exp(-h * c ** nr[1])                  # att_v is V-pol roughness damping factor
    rsh = ((1.0 - q) * Rh + q * Rv) * att_h          # rsh is rough H-pol soil reflectivity
    rsv = ((1.0 - q) * Rv + q * Rh) * att_v          # rsv is rough V-pol soil reflectivity

    # Step 4: Zeroth-order slant-path tau-omega radiative transfer emission equation.
    #   TB_p = [soil emission * g] + [direct upward canopy] + [soil-reflected canopy * g]
    #        = T (1 - rs_p) g      + T (1 - omega) (1 - g) * (1 + rs_p g)
    g = np.exp(-tau)                                 # g is canopy one-way transmissivity exp(-tau)
    canopy = temp * (1.0 - omega) * (1.0 - g)        # canopy is direct upward canopy brightness temperature (K)
    tbh = temp * (1.0 - rsh) * g + canopy * (1.0 + rsh * g)   # tbh is simulated H-pol brightness temperature (K)
    tbv = temp * (1.0 - rsv) * g + canopy * (1.0 + rsv * g)   # tbv is simulated V-pol brightness temperature (K)
    if not jacobian:
        return tbh, tbv

    # Step 5 (jacobian=True): Exact analytical derivatives via the chain rule.
    # d|r|^2/dsm = 2 Re(conj(r) * (dr/deps) * (deps/dsm)), propagated through roughness and TB_p.
    dRv = 2.0 * np.real(np.conj(rv) * drv * deps)    # dRv is d(Rv)/d(sm)
    dRh = 2.0 * np.real(np.conj(rh) * drh * deps)    # dRh is d(Rh)/d(sm)
    drsh = ((1.0 - q) * dRh + q * dRv) * att_h       # drsh is d(rsh)/d(sm)
    drsv = ((1.0 - q) * dRv + q * dRh) * att_v       # drsv is d(rsv)/d(sm)
    dtb_drs = temp * g * ((1.0 - omega) * (1.0 - g) - 1.0)  # dtb_drs is d(TB_p)/d(rs_p), same for H and V
    # Since g = exp(-tau) has dg/dtau = -g, apply dTB/dtau = -g * dTB/dg:
    dtbh_dtau = -g * (temp * (1.0 - rsh) + temp * (1.0 - omega) * (rsh - 1.0 - 2.0 * rsh * g))  # d(TB_H)/d(tau)
    dtbv_dtau = -g * (temp * (1.0 - rsv) + temp * (1.0 - omega) * (rsv - 1.0 - 2.0 * rsv * g))  # d(TB_V)/d(tau)
    return tbh, tbv, dtb_drs * drsh, dtb_drs * drsv, dtbh_dtau, dtbv_dtau

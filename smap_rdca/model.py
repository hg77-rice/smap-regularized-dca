"""Tau-omega forward model for SMAP H and V brightness temperature.

Direct, vectorized port of the developers' ``model_function.m`` and
``reflcoeff.m``:

    r*_p   smooth Fresnel power reflectivity (complex permittivity)
    rs_p = [(1 - Q) r*_p + Q r*_q] exp(-h cos^N(theta)),  N = 2 for H and V
    g    = exp(-tau)                       tau is the SLANT opacity (tau_theta = tau sec theta)
    TB_p = T (1 - rs_p) g + T (1 - omega) (1 - g) (1 + rs_p g)

with one temperature T for soil and canopy, and the same tau and omega for H
and V (Chaubell et al. 2022, eqs. 2-3; ATBD Rev G p.18). For the SMAP DCA,
Q = 0.1771 h (ATBD p.39); for SCA, Q = 0.

The SMAP product field ``vegetation_opacity`` (``_dca`` and ``_scav``) is
already the slant opacity: used with ``exp(-tau)`` it reproduces SMAP's own
retrievals.
"""
import numpy as np

from .dielectric import FREQ_GHZ, mironov

Q_PER_H = 0.1771          # polarization mixing per unit roughness, DCA (ATBD p.39; P p.103)
NR = (2, 2)               # roughness exponent N for (H, V) (model_function.m; ATBD p.18)


def fresnel(eps, theta, derivative=False):
    """Complex Fresnel amplitude coefficients (rv, rh) of a smooth surface (``reflcoeff.m``).

    ``theta`` in radians. 
    With ``derivative``, also returns d(rv)/d(eps) and d(rh)/d(eps).
    """
    c = np.cos(theta)
    sq = np.sqrt(eps - np.sin(theta) ** 2)
    a = eps * c
    rv = (a - sq) / (a + sq)
    rh = (c - sq) / (c + sq)
    if not derivative:
        return rv, rh
    dsq = 0.5 / sq
    drv = 2.0 * (c * sq - a * dsq) / (a + sq) ** 2
    drh = -2.0 * c * dsq / (c + sq) ** 2
    return rv, rh, drv, drh


def tb_hv(sm, tau, temp, omega, h, clay_fraction, angle_deg, q=None, nr=NR, freq_ghz=FREQ_GHZ,
          jacobian=False):
    """H and V brightness temperature (K).

    Parameters
    ----------
    sm : array_like        soil moisture (m3/m3)
    tau : array_like       slant vegetation opacity (as in the SMAP product)
    temp : array_like      effective temperature for soil and canopy (K)
    omega : array_like     single scattering albedo
    h : array_like         roughness parameter
    clay_fraction : array_like  clay fraction (0-1)
    angle_deg : array_like incidence angle (degrees)
    q : array_like, optional  polarization mixing; default ``Q_PER_H * h`` (DCA)
    nr : (int, int)        roughness exponent for (H, V)
    jacobian : bool        also return derivatives with respect to sm and tau

    Returns
    -------
    tbh, tbv : ndarray
    If ``jacobian``: (tbh, tbv, dtbh_dsm, dtbv_dsm, dtbh_dtau, dtbv_dtau).
    """
    # q takes part in the broadcast, so a scalar state with an array q also works.
    q = Q_PER_H * np.asarray(h, dtype=np.float64) if q is None else q
    sm, tau, temp, omega, h, clay_fraction, angle_deg, q = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (sm, tau, temp, omega, h, clay_fraction, angle_deg, q)))
    # old (q not broadcast; scalar inputs with an array q failed):
    # sm, tau, temp, omega, h, clay_fraction, angle_deg = np.broadcast_arrays(
    #     *(np.asarray(v, dtype=np.float64) for v in (sm, tau, temp, omega, h, clay_fraction, angle_deg)))
    # q = Q_PER_H * h if q is None else np.broadcast_to(np.asarray(q, dtype=np.float64), sm.shape)
    theta = np.deg2rad(angle_deg)
    c = np.cos(theta)

    if jacobian:
        eps, deps = mironov(sm, clay_fraction, freq_ghz, derivative=True)
        rv, rh, drv, drh = fresnel(eps, theta, derivative=True)
    else:
        eps = mironov(sm, clay_fraction, freq_ghz)
        rv, rh = fresnel(eps, theta)
    Rv = np.abs(rv) ** 2
    Rh = np.abs(rh) ** 2
    att_h = np.exp(-h * c ** nr[0])
    att_v = np.exp(-h * c ** nr[1])
    rsh = ((1.0 - q) * Rh + q * Rv) * att_h
    rsv = ((1.0 - q) * Rv + q * Rh) * att_v

    g = np.exp(-tau)
    canopy = temp * (1.0 - omega) * (1.0 - g)
    tbh = temp * (1.0 - rsh) * g + canopy * (1.0 + rsh * g)
    tbv = temp * (1.0 - rsv) * g + canopy * (1.0 + rsv * g)
    if not jacobian:
        return tbh, tbv

    # d|r|^2/dsm = 2 Re(conj(r) dr/deps deps/dsm)
    dRv = 2.0 * np.real(np.conj(rv) * drv * deps)
    dRh = 2.0 * np.real(np.conj(rh) * drh * deps)
    drsh = ((1.0 - q) * dRh + q * dRv) * att_h
    drsv = ((1.0 - q) * dRv + q * dRh) * att_v
    dtb_drs = temp * g * ((1.0 - omega) * (1.0 - g) - 1.0)        # same for H and V
    # dTB/dtau = -g dTB/dg
    dtbh_dtau = -g * (temp * (1.0 - rsh) + temp * (1.0 - omega) * (rsh - 1.0 - 2.0 * rsh * g))
    dtbv_dtau = -g * (temp * (1.0 - rsv) + temp * (1.0 - omega) * (rsv - 1.0 - 2.0 * rsv * g))
    return tbh, tbv, dtb_drs * drsh, dtb_drs * drsv, dtbh_dtau, dtbv_dtau

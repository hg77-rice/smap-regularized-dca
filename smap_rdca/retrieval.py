"""Regularized Dual Channel Algorithm (R-DCA) retrieval of soil moisture and slant VOD.

Minimizes, for each value (Chaubell et al. 2022, eq. 1; ATBD Rev G p.39):

    F(sm, tau) = (TBv_sim - TBv_obs)^2 + (TBh_sim - TBh_obs)^2 + lam^2 (tau - tau_star)^2

with lam = 20 and tau_star the NDVI-climatology VOD (SMAP field
``vegetation_opacity_scav``). sm is kept in [sm_min, sm_max], tau in [0, tau_max].

``retrieve`` solves all values at once (vectorized Levenberg-Marquardt with
the exact Jacobian and an active set for the bounds). ``retrieve_scipy``
solves one value at a time with ``scipy.optimize.least_squares``; it is slow
and used only to check ``retrieve`` in the tests.

The reference documents do not give SMAP's solver, start point, stopping rule
or tau bounds; those below are our choices (marked [C]).

Flag bits of ``retrieve``:
    1   sm at the lower bound        2   sm at the upper bound
    4   tau at 0                     8   tau at tau_max
    32  not converged: max_iter reached, or the solver stalled while the
        undamped Gauss-Newton step was still larger than STALL_TOL
    64  invalid input (output NaN): not finite, sm_min < 0, sm_max > 1, sm_min > sm_max, temp <= 0,
        omega outside [0, 1), h < 0, q < 0, clay outside [0, 1], angle outside [0, 90),
        TB <= 0

Inputs can have any shape (they are broadcast together); outputs have the broadcast shape.
"""
import numpy as np

from .dielectric import FREQ_GHZ
from .model import NR, tb_hv

LAMBDA = 20.0             # regularization weight (P p.104; ATBD p.39)
SM_BOUNDS = (0.02, 0.5)   # SMAP product valid range (valid_min, valid_max attributes)
TAU_MAX = 5.0             # [C] upper bound on slant tau

FLAG_SM_LOW, FLAG_SM_HIGH, FLAG_TAU_ZERO, FLAG_TAU_MAX = 1, 2, 4, 8
FLAG_NOT_CONVERGED, FLAG_INVALID = 32, 64
STALL_TOL = 1e-6          # [C] a stalled solve counts as converged only if the Gauss-Newton step is below this


def _cost(tbh, tbv, obs_h, obs_v, tau, tau_star, lam):
    return (tbv - obs_v) ** 2 + (tbh - obs_h) ** 2 + lam ** 2 * (tau - tau_star) ** 2


def retrieve(tbh, tbv, temp, omega, h, clay_fraction, angle_deg, tau_star, lam=LAMBDA,
             sm_min=SM_BOUNDS[0], sm_max=SM_BOUNDS[1], tau_max=TAU_MAX, q=None, nr=NR, freq_ghz=FREQ_GHZ,
             max_iter=150, step_tol=1e-9, n_scan=41, chunk=100000):
    # old: max_iter=60 (large-noise cases sometimes needed more steps although already at the minimum)
    """R-DCA retrieval for many values at once (any array shape).

    Parameters
    ----------
    tbh, tbv : array_like     observed H and V brightness temperature (K)
    temp, omega, h, clay_fraction, angle_deg : array_like
        as in ``model.tb_hv`` (temp in K, clay as a fraction, angle in degrees)
    tau_star : array_like     prior slant VOD
    lam : float               regularization weight
    sm_min, sm_max : array_like  soil moisture bounds (sm_max can be per value, e.g. porosity)
    tau_max : float           upper bound on slant tau [C]
    q : array_like, optional  polarization mixing; default 0.1771 h
    nr, freq_ghz              as in ``model.tb_hv`` (roughness exponents, frequency)
    max_iter : int            [C] iteration limit
    step_tol : float          [C] stop when both projected steps are below this
    n_scan : int              [C] soil moisture values scanned at tau = tau_star for the start point
    chunk : int               values solved together (memory only; results do not depend on it)

    Returns
    -------
    dict of arrays with the broadcast shape of the inputs (1-D if all inputs are scalars):
    sm, tau, cost, tbh_fit, tbv_fit, flag, n_iter
    """
    if not (np.isfinite(lam) and lam >= 0):
        raise ValueError(f"lam must be >= 0, got {lam}")
    if not (np.isfinite(tau_max) and tau_max > 0):
        raise ValueError(f"tau_max must be > 0, got {tau_max}")
    if not (np.isfinite(freq_ghz) and freq_ghz > 0):
        raise ValueError(f"freq_ghz must be > 0, got {freq_ghz}")
    if int(n_scan) < 1 or int(max_iter) < 1:
        raise ValueError(f"n_scan and max_iter must be >= 1, got {n_scan}, {max_iter}")
    args = [np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in
            (tbh, tbv, temp, omega, h, clay_fraction, angle_deg, tau_star, sm_min, sm_max)]
    if q is not None:
        args.append(np.atleast_1d(np.asarray(q, dtype=np.float64)))
    shape = np.broadcast_shapes(*(a.shape for a in args))
    n = int(np.prod(shape))
    args = [np.broadcast_to(a, shape).ravel() for a in args]
    names = ["tbh", "tbv", "temp", "omega", "h", "clay", "angle", "tau_star", "sm_min", "sm_max"] + (["q"] if q is not None else [])
    a = dict(zip(names, args))
    # old (1-D only; 2-D inputs failed):
    # n = np.broadcast_shapes(*(a.shape for a in args))[0]
    # args = [np.broadcast_to(a, (n,)) for a in args]

    out = {k: np.full(n, np.nan) for k in ("sm", "tau", "cost", "tbh_fit", "tbv_fit")}
    out["flag"] = np.zeros(n, dtype=np.int32)
    out["n_iter"] = np.zeros(n, dtype=np.int32)
    valid = np.all([np.isfinite(v) for v in args], axis=0)
    with np.errstate(invalid="ignore"):
        valid &= (a["sm_min"] >= 0) & (a["sm_max"] <= 1) & (a["sm_min"] <= a["sm_max"]) & (a["temp"] > 0) & (a["omega"] >= 0) & (a["omega"] < 1) & \
            (a["h"] >= 0) & (a["clay"] >= 0) & (a["clay"] <= 1) & (a["angle"] >= 0) & (a["angle"] < 90) & \
            (a["tbh"] > 0) & (a["tbv"] > 0)
        if q is not None:
            valid &= a["q"] >= 0
    # old: valid = np.all([np.isfinite(v) for v in args], axis=0)   (finite only; sm_min > sm_max gave flag 3)
    out["flag"][~valid] = FLAG_INVALID
    idx = np.flatnonzero(valid)
    for start in range(0, idx.size, chunk):
        i = idx[start:start + chunk]
        res = _solve({k: v[i] for k, v in a.items()}, lam, tau_max, max_iter, step_tol, n_scan, nr, freq_ghz)
        for k, v in res.items():
            out[k][i] = v
    return {k: v.reshape(shape) for k, v in out.items()}


def _solve(a, lam, tau_max, max_iter, step_tol, n_scan, nr=NR, freq_ghz=FREQ_GHZ):
    m = a["tbh"].size
    q = a.get("q")
    lo = np.stack([a["sm_min"], np.zeros(m)], axis=1)
    hi = np.stack([a["sm_max"], np.full(m, tau_max)], axis=1)

    def fwd(x, rows, jac=False):
        return tb_hv(x[:, 0], x[:, 1], a["temp"][rows], a["omega"][rows], a["h"][rows], a["clay"][rows],
                     a["angle"][rows], q=None if q is None else q[rows], nr=nr, freq_ghz=freq_ghz, jacobian=jac)

    # Start: best of n_scan soil moisture values at tau = tau_star (robust against the Mironov kink).
    tau0 = np.clip(a["tau_star"], 0.0, tau_max)
    frac = np.linspace(0.0, 1.0, n_scan)
    sm_grid = a["sm_min"][:, None] + (a["sm_max"] - a["sm_min"])[:, None] * frac[None, :]
    rep = lambda v: np.repeat(v, n_scan)
    th, tv = tb_hv(sm_grid.ravel(), rep(tau0), rep(a["temp"]), rep(a["omega"]), rep(a["h"]), rep(a["clay"]),
                   rep(a["angle"]), q=None if q is None else rep(q), nr=nr, freq_ghz=freq_ghz)
    c = _cost(th, tv, rep(a["tbh"]), rep(a["tbv"]), rep(tau0), rep(a["tau_star"]), lam).reshape(m, n_scan)
    x = np.stack([sm_grid[np.arange(m), np.argmin(c, axis=1)], tau0], axis=1)

    mu = np.full(m, 1e-3)
    n_iter = np.zeros(m, dtype=np.int32)
    done = np.zeros(m, dtype=bool)
    stalled = np.zeros(m, dtype=bool)    # ended because the damping grew too large
    all_rows = np.arange(m)
    for it in range(max_iter):
        rows = all_rows[~done]
        if rows.size == 0:
            break
        xr = x[rows]
        th, tv, dh_s, dv_s, dh_t, dv_t = fwd(xr, rows, jac=True)
        rv_, rh_ = tv - a["tbv"][rows], th - a["tbh"][rows]
        rt = lam * (xr[:, 1] - a["tau_star"][rows])
        cost = rv_ ** 2 + rh_ ** 2 + rt ** 2
        # J rows: [dv_s, dv_t], [dh_s, dh_t], [0, lam]
        g = np.stack([dv_s * rv_ + dh_s * rh_, dv_t * rv_ + dh_t * rh_ + lam * rt], axis=1)
        A11 = dv_s ** 2 + dh_s ** 2
        A12 = dv_s * dv_t + dh_s * dh_t
        A22 = dv_t ** 2 + dh_t ** 2 + lam ** 2
        # Active set: a variable at a bound whose descent direction points outward is frozen.
        lo_r, hi_r = lo[rows], hi[rows]
        free = ~(((xr <= lo_r) & (g > 0)) | ((xr >= hi_r) & (g < 0)))
        mr = mu[rows]
        B11 = A11 * (1.0 + mr)
        B22 = A22 * (1.0 + mr)
        det = B11 * B22 - A12 ** 2
        both = free[:, 0] & free[:, 1]
        step = np.zeros_like(xr)
        with np.errstate(divide="ignore", invalid="ignore"):
            step[:, 0] = np.where(both, (-g[:, 0] * B22 + g[:, 1] * A12) / det,
                                  np.where(free[:, 0], -g[:, 0] / B11, 0.0))
            step[:, 1] = np.where(both, (-g[:, 1] * B11 + g[:, 0] * A12) / det,
                                  np.where(free[:, 1], -g[:, 1] / B22, 0.0))
        step = np.nan_to_num(step)
        xn = np.clip(xr + step, lo_r, hi_r)
        th_n, tv_n = fwd(xn, rows)
        cost_n = _cost(th_n, tv_n, a["tbh"][rows], a["tbv"][rows], xn[:, 1], a["tau_star"][rows], lam)
        accept = cost_n < cost
        moved = np.abs(xn - xr)
        x[rows[accept]] = xn[accept]
        mu[rows] = np.where(accept, np.maximum(mr * 0.3, 1e-12), mr * 10.0)
        n_iter[rows] += 1
        # Converged: an accepted step that is tiny, no free direction left, or damping so large
        # that no step can lower the cost any more (minimum to machine precision).
        tiny = accept & (moved[:, 0] < step_tol) & (moved[:, 1] < step_tol)
        stuck = ~free.any(axis=1) | (mu[rows] > 1e12)
        done[rows[tiny | stuck]] = True
        stalled[rows[~tiny & free.any(axis=1) & (mu[rows] > 1e12)]] = True

    th, tv = fwd(x, all_rows)
    cost = _cost(th, tv, a["tbh"], a["tbv"], x[:, 1], a["tau_star"], lam)
    flag = np.zeros(m, dtype=np.int32)
    flag[x[:, 0] <= lo[:, 0]] |= FLAG_SM_LOW
    flag[x[:, 0] >= hi[:, 0]] |= FLAG_SM_HIGH
    flag[x[:, 1] <= 0.0] |= FLAG_TAU_ZERO
    flag[x[:, 1] >= tau_max] |= FLAG_TAU_MAX
    flag[~done] |= FLAG_NOT_CONVERGED
    # A stall is a minimum only if the undamped, projected Gauss-Newton step there is ~0.
    # (old: a stall always counted as converged)
    if stalled.any():
        rows = np.flatnonzero(stalled)
        bad = _gn_step(x[rows], a, rows, lam, lo[rows], hi[rows], fwd) > STALL_TOL
        # The Mironov permittivity has a kink at sm = mvt, so TB has different slopes on its two sides.
        # A minimum can sit exactly on the kink; there the one-sided (lower-branch) Gauss-Newton step is
        # not 0, but the point is a true minimum. Accept it when the two one-sided slopes bracket 0.
        if bad.any():
            kr = rows[bad]
            bad[bad] = ~_kink_minimum(x[kr], a, kr, lam, lo[kr], hi[kr], fwd)
        flag[rows[bad]] |= FLAG_NOT_CONVERGED
        # old: flag[rows[_gn_step(x[rows], a, rows, lam, lo[rows], hi[rows], fwd) > STALL_TOL]] |= FLAG_NOT_CONVERGED
    return {"sm": x[:, 0], "tau": x[:, 1], "cost": cost, "tbh_fit": th, "tbv_fit": tv, "flag": flag,
            "n_iter": n_iter}


def _gn_step(xr, a, rows, lam, lo_r, hi_r, fwd):
    """Largest component of the undamped Gauss-Newton step over the free variables."""
    th, tv, dh_s, dv_s, dh_t, dv_t = fwd(xr, rows, jac=True)
    rv_, rh_ = tv - a["tbv"][rows], th - a["tbh"][rows]
    rt = lam * (xr[:, 1] - a["tau_star"][rows])
    g = np.stack([dv_s * rv_ + dh_s * rh_, dv_t * rv_ + dh_t * rh_ + lam * rt], axis=1)
    A11, A12, A22 = dv_s ** 2 + dh_s ** 2, dv_s * dv_t + dh_s * dh_t, dv_t ** 2 + dh_t ** 2 + lam ** 2
    free = ~(((xr <= lo_r) & (g > 0)) | ((xr >= hi_r) & (g < 0)))
    both = free[:, 0] & free[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        det = A11 * A22 - A12 ** 2
        s0 = np.where(both, (-g[:, 0] * A22 + g[:, 1] * A12) / det, np.where(free[:, 0], -g[:, 0] / A11, 0.0))
        s1 = np.where(both, (-g[:, 1] * A11 + g[:, 0] * A12) / det, np.where(free[:, 1], -g[:, 1] / A22, 0.0))
    s0 = np.clip(xr[:, 0] + np.nan_to_num(s0, nan=np.inf), lo_r[:, 0], hi_r[:, 0]) - xr[:, 0]
    s1 = np.clip(xr[:, 1] + np.nan_to_num(s1, nan=np.inf), lo_r[:, 1], hi_r[:, 1]) - xr[:, 1]
    return np.maximum(np.abs(s0), np.abs(s1))


def _kink_minimum(xr, a, rows, lam, lo_r, hi_r, fwd, tol=1e-9):
    """True where sm sits on the Mironov transition mvt and the point is a minimum there:
    dF/dsm from the left <= 0 <= dF/dsm from the right, and the tau step (sm held) is below STALL_TOL."""
    mvt = 0.02863 + 0.30673e-2 * a["clay"][rows] * 100.0            # dielectric.mironov, Eqn 19
    on = np.abs(xr[:, 0] - mvt) < tol
    if not on.any():
        return on

    def grad(x):
        th, tv, dh_s, dv_s, dh_t, dv_t = fwd(x, rows, jac=True)
        rv_, rh_ = tv - a["tbv"][rows], th - a["tbh"][rows]
        g_s = dv_s * rv_ + dh_s * rh_
        g_t = dv_t * rv_ + dh_t * rh_ + lam * lam * (x[:, 1] - a["tau_star"][rows])
        return g_s, g_t, dv_t ** 2 + dh_t ** 2 + lam ** 2

    xl = xr.copy()
    xl[:, 0] = np.where(on, mvt, xr[:, 0])                            # lower branch (sm <= mvt)
    xu = xl.copy()
    xu[:, 0] = np.where(on, np.nextafter(mvt, np.inf), xr[:, 0])     # upper branch
    gl, gt, a22 = grad(xl)
    gu, _, _ = grad(xu)
    tau_free = ~(((xr[:, 1] <= lo_r[:, 1]) & (gt > 0)) | ((xr[:, 1] >= hi_r[:, 1]) & (gt < 0)))
    tau_step = np.where(tau_free, np.abs(gt / a22), 0.0)
    return on & (gl <= 0) & (gu >= 0) & (tau_step <= STALL_TOL)


def retrieve_scipy(tbh, tbv, temp, omega, h, clay_fraction, angle_deg, tau_star, lam=LAMBDA,
                   sm_min=SM_BOUNDS[0], sm_max=SM_BOUNDS[1], tau_max=TAU_MAX, q=None, x0=None, nr=NR,
                   freq_ghz=FREQ_GHZ):
    """Reference R-DCA retrieval, one value at a time, with ``scipy.optimize.least_squares`` (TRF).

    Slow; for tests only. Arguments are scalars. Returns (sm, tau, cost).
    """
    from scipy.optimize import least_squares

    def res(x):
        th, tv = tb_hv(x[0], x[1], temp, omega, h, clay_fraction, angle_deg, q=q, nr=nr, freq_ghz=freq_ghz)
        return np.array([tv - tbv, th - tbh, lam * (x[1] - tau_star)]).ravel()

    def jac(x):
        _, _, dh_s, dv_s, dh_t, dv_t = tb_hv(x[0], x[1], temp, omega, h, clay_fraction, angle_deg, q=q, nr=nr,
                                             freq_ghz=freq_ghz, jacobian=True)
        return np.array([[float(dv_s), float(dv_t)], [float(dh_s), float(dh_t)], [0.0, lam]])

    if x0 is None:
        x0 = [0.5 * (sm_min + sm_max), float(np.clip(tau_star, 0.0, tau_max))]
    x0 = np.clip(x0, [sm_min, 0.0], [sm_max, tau_max])
    r = least_squares(res, x0, jac=jac, bounds=([sm_min, 0.0], [sm_max, tau_max]), method="trf",
                      xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=500)
    return float(r.x[0]), float(r.x[1]), float(2.0 * r.cost)

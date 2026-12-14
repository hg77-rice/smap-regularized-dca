"""Regularized Dual Channel Algorithm (R-DCA) retrieval of soil moisture and slant VOD.

Minimizes, for each value (Chaubell et al. 2022, eq. 1; ATBD Rev G p.39):
    F(sm, tau) = (TBv_sim - TBv_obs)^2 + (TBh_sim - TBh_obs)^2 + lam^2 (tau - tau_star)^2

Written as a nonlinear least-squares sum F = r^T r over the 3-component residual vector:
    r = [TBv_sim - TBv_obs,  TBh_sim - TBh_obs,  lam * (tau - tau_star)]

with lam = 20 (K/neper) and tau_star the NDVI-climatology slant VOD (SMAP field
``vegetation_opacity_scav``). Soil moisture ``sm`` is kept in [sm_min, sm_max]
and slant ``tau`` in [0, tau_max].

Solver pipeline inside ``retrieve``:
    1. Validate scalar hyperparameters, broadcast inputs, and flag invalid pixels (64).
    2. Initialize each valid pixel with an ``n_scan``-point ``sm`` grid search at ``tau0``.
    3. Run vectorized active-set Levenberg-Marquardt using exact Jacobians from ``tb_hv``.
    4. Verify stalled pixels with undamped Gauss-Newton and Mironov-kink checks, then emit flags.

``retrieve`` solves all values at once (vectorized Levenberg-Marquardt with
the exact Jacobian and an active set for the bounds). ``retrieve_scipy``
solves one value at a time with ``scipy.optimize.least_squares``; it is slow
and used only to check ``retrieve`` in the tests.

The reference documents do not give SMAP's solver, start point, stopping rule
or tau bounds; those below are our choices (marked [C]).

Flag bits of ``retrieve`` (combined as a bitmask via ``|=``; check convergence with
``(flag & FLAG_NOT_CONVERGED) == 0``):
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

LAMBDA = 20.0             # regularization weight in K/neper (P p.104; ATBD p.39)
SM_BOUNDS = (0.02, 0.5)   # SMAP product valid range in m3/m3 (valid_min, valid_max attributes)
TAU_MAX = 5.0             # [C] upper bound on slant tau (nepers; well above vegetated SMAP range)

# Bitmask flags: bits 1, 2, 4, 8 record bound hits; bit 32 non-convergence; bit 64 invalid input.
FLAG_SM_LOW, FLAG_SM_HIGH, FLAG_TAU_ZERO, FLAG_TAU_MAX = 1, 2, 4, 8
FLAG_NOT_CONVERGED, FLAG_INVALID = 32, 64
STALL_TOL = 1e-6          # [C] a stalled solve counts as converged only if the Gauss-Newton step is below this


def _cost(tbh, tbv, obs_h, obs_v, tau, tau_star, lam):
    """Evaluate the scalar or vectorized R-DCA objective F(sm, tau) in K^2."""
    return (tbv - obs_v) ** 2 + (tbh - obs_h) ** 2 + lam ** 2 * (tau - tau_star) ** 2


def retrieve(tbh, tbv, temp, omega, h, clay_fraction, angle_deg, tau_star, lam=LAMBDA,
             sm_min=SM_BOUNDS[0], sm_max=SM_BOUNDS[1], tau_max=TAU_MAX, q=None, nr=NR, freq_ghz=FREQ_GHZ,
             max_iter=150, step_tol=1e-9, n_scan=41, chunk=100000):
    """R-DCA retrieval for many values at once (any array shape).

    Parameters
    ----------
    tbh, tbv : array_like     observed H and V brightness temperature (K)
    temp, omega, h, clay_fraction, angle_deg : array_like
        as in ``model.tb_hv`` (temp in K, clay as a fraction 0-1, angle in degrees)
    tau_star : array_like     prior slant VOD (dimensionless nepers; SMAP ``vegetation_opacity_scav``)
    lam : float               regularization weight (K/neper)
    sm_min, sm_max : array_like  soil moisture bounds in m3/m3 (sm_max can be per value, e.g. porosity)
    tau_max : float           upper bound on slant tau in nepers [C]
    q : array_like, optional  polarization mixing; default 0.1771 h
    nr, freq_ghz              as in ``model.tb_hv`` (roughness exponents, frequency in GHz)
    max_iter : int            [C] iteration limit
    step_tol : float          [C] stop when both projected steps are below this
    n_scan : int              [C] soil moisture values scanned at tau = tau_star for the start point
    chunk : int               values solved together (memory only; results do not depend on it)

    Returns
    -------
    dict
        Arrays matching the broadcast shape of the inputs (shape ``(1,)`` if all inputs are scalars):

        - ``sm`` (float64): retrieved soil moisture (m3/m3), NaN if invalid
        - ``tau`` (float64): retrieved slant vegetation opacity (nepers), NaN if invalid
        - ``cost`` (float64): final objective value F(sm, tau) (K^2), NaN if invalid
        - ``tbh_fit``, ``tbv_fit`` (float64): forward ``tb_hv`` predictions at (sm, tau) (K)
        - ``flag`` (int32): bitmask of bound hits and error/convergence status (see module docstring)
        - ``n_iter`` (int32): Levenberg-Marquardt iterations executed per pixel

    Notes
    -----
    - ``clay_fraction`` must be in ``[0, 1]``, not percent (divide HydroBlocks clay % by 100).
    - Pass per-pixel ``sm_max = porosity`` (``1 - bulk_density / 2.65``) when matching SMAP L3 DCA.
    - Check ``(flag & FLAG_NOT_CONVERGED) == 0`` rather than ``flag == 0``, since valid retrievals
      that clamp cleanly on a bound (e.g., ``tau = 0`` -> bit 4) have nonzero ``flag``.
    """
    # Validate scalar configuration parameters before touching input arrays.
    if not (np.isfinite(lam) and lam >= 0):
        raise ValueError(f"lam must be >= 0, got {lam}")
    if not (np.isfinite(tau_max) and tau_max > 0):
        raise ValueError(f"tau_max must be > 0, got {tau_max}")
    if not (np.isfinite(freq_ghz) and freq_ghz > 0):
        raise ValueError(f"freq_ghz must be > 0, got {freq_ghz}")
    if int(n_scan) < 1 or int(max_iter) < 1:
        raise ValueError(f"n_scan and max_iter must be >= 1, got {n_scan}, {max_iter}")

    # Broadcast all inputs to one common shape and flatten to 1-D for vectorized solving.
    args = [np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in
            (tbh, tbv, temp, omega, h, clay_fraction, angle_deg, tau_star, sm_min, sm_max)]  # args is list of 1D+ float64 arrays
    if q is not None:
        args.append(np.atleast_1d(np.asarray(q, dtype=np.float64)))
    shape = np.broadcast_shapes(*(a.shape for a in args))  # shape is common broadcast shape of all inputs
    n = int(np.prod(shape))                                # n is total number of elements (pixels/HRUs)
    args = [np.broadcast_to(a, shape).ravel() for a in args]
    names = ["tbh", "tbv", "temp", "omega", "h", "clay", "angle", "tau_star", "sm_min", "sm_max"] + (["q"] if q is not None else [])  # names are dict keys for _solve
    a = dict(zip(names, args))                             # a is dict of flattened length-n arrays
    # old (1-D only; 2-D inputs failed):
    # n = np.broadcast_shapes(*(a.shape for a in args))[0]
    # args = [np.broadcast_to(a, (n,)) for a in args]

    # Allocate NaN-filled outputs; mask NaN/Inf or physically invalid inputs with FLAG_INVALID (64).
    out = {k: np.full(n, np.nan) for k in ("sm", "tau", "cost", "tbh_fit", "tbv_fit")}  # out collects NaN-initialized result arrays
    out["flag"] = np.zeros(n, dtype=np.int32)
    out["n_iter"] = np.zeros(n, dtype=np.int32)
    valid = np.all([np.isfinite(v) for v in args], axis=0)  # valid masks finite & physically valid elements
    with np.errstate(invalid="ignore"):
        valid &= (a["sm_min"] >= 0) & (a["sm_max"] <= 1) & (a["sm_min"] <= a["sm_max"]) & (a["temp"] > 0) & (a["omega"] >= 0) & (a["omega"] < 1) & \
            (a["h"] >= 0) & (a["clay"] >= 0) & (a["clay"] <= 1) & (a["angle"] >= 0) & (a["angle"] < 90) & \
            (a["tbh"] > 0) & (a["tbv"] > 0)
        if q is not None:
            valid &= a["q"] >= 0
    # old: valid = np.all([np.isfinite(v) for v in args], axis=0)   (finite only; sm_min > sm_max gave flag 3)
    out["flag"][~valid] = FLAG_INVALID

    # Solve only valid pixels in memory-bounded chunks, then restore original broadcast shape.
    idx = np.flatnonzero(valid)                            # idx is indices of valid elements to solve
    for start in range(0, idx.size, chunk):
        i = idx[start:start + chunk]                       # i is current chunk of valid indices (<= chunk)
        res = _solve({k: v[i] for k, v in a.items()}, lam, tau_max, max_iter, step_tol, n_scan, nr, freq_ghz)  # res is dict of solved chunk outputs
        for k, v in res.items():
            out[k][i] = v
    return {k: v.reshape(shape) for k, v in out.items()}


def _solve(a, lam, tau_max, max_iter, step_tol, n_scan, nr=NR, freq_ghz=FREQ_GHZ):
    """Run vectorized active-set Levenberg-Marquardt on a chunk of ``m`` valid pixels.

    Parameters
    ----------
    a : dict
        Mapping of flattened 1-D ``float64`` input arrays of length ``m``
        (``tbh``, ``tbv``, ``temp``, ``omega``, ``h``, ``clay``, ``angle``,
        ``tau_star``, ``sm_min``, ``sm_max``, and optional ``q``).

    Returns
    -------
    dict
        1-D arrays of length ``m`` matching the keys of ``retrieve`` for valid pixels.
    """
    m = a["tbh"].size                                      # m is count of valid elements in this chunk
    q = a.get("q")                                         # q is optional H/V mixing array (None -> 0.1771*h in tb_hv)
    # State vector x has shape (m, 2) with column 0 = sm, column 1 = tau, clipped to [lo, hi].
    lo = np.stack([a["sm_min"], np.zeros(m)], axis=1)      # lo is lower box bounds [sm_min, 0], shape (m, 2)
    hi = np.stack([a["sm_max"], np.full(m, tau_max)], axis=1)  # hi is upper box bounds [sm_max, tau_max], shape (m, 2)

    def fwd(x, rows, jac=False):
        return tb_hv(x[:, 0], x[:, 1], a["temp"][rows], a["omega"][rows], a["h"][rows], a["clay"][rows],
                     a["angle"][rows], q=None if q is None else q[rows], nr=nr, freq_ghz=freq_ghz, jacobian=jac)

    # Start: best of n_scan soil moisture values at tau = tau_star (robust against the Mironov kink).
    # Evaluating all m * n_scan candidates in one vectorized call lands near the global valley
    # and on the right side of the bound/free-water transition mvt before LM starts.
    tau0 = np.clip(a["tau_star"], 0.0, tau_max)            # tau0 is initial slant tau clipped to [0, tau_max]
    frac = np.linspace(0.0, 1.0, n_scan)                   # frac is uniform [0, 1] grid weights across sm range
    sm_grid = a["sm_min"][:, None] + (a["sm_max"] - a["sm_min"])[:, None] * frac[None, :]  # sm_grid is (m, n_scan) candidate sm matrix
    rep = lambda v: np.repeat(v, n_scan)                   # rep repeats each pixel's ancillary values n_scan times
    th, tv = tb_hv(sm_grid.ravel(), rep(tau0), rep(a["temp"]), rep(a["omega"]), rep(a["h"]), rep(a["clay"]),
                   rep(a["angle"]), q=None if q is None else rep(q), nr=nr, freq_ghz=freq_ghz)  # th, tv are candidate (TB_H, TB_V) in K
    c = _cost(th, tv, rep(a["tbh"]), rep(a["tbv"]), rep(tau0), rep(a["tau_star"]), lam).reshape(m, n_scan)  # c is start-grid cost (m, n_scan) in K^2
    x = np.stack([sm_grid[np.arange(m), np.argmin(c, axis=1)], tau0], axis=1)  # x is current iterate [sm, tau], shape (m, 2)

    mu = np.full(m, 1e-3)                  # initial Marquardt damping (small -> near Gauss-Newton)
    n_iter = np.zeros(m, dtype=np.int32)   # n_iter tracks LM iterations attempted per element
    done = np.zeros(m, dtype=bool)         # done marks elements finished iterating (converged or stalled)
    stalled = np.zeros(m, dtype=bool)    # ended because the damping grew too large
    all_rows = np.arange(m)                # all_rows is [0..m-1] index array for slicing active rows
    for it in range(max_iter):
        # Shrink active working set to unsolved rows so converged pixels incur zero forward calls.
        rows = all_rows[~done]             # rows is subset of active (not-yet-done) element indices
        if rows.size == 0:
            break
        xr = x[rows]                       # xr is active state slice [sm, tau], shape (k, 2)
        th, tv, dh_s, dv_s, dh_t, dv_t = fwd(xr, rows, jac=True)  # dh_s/dv_s=dTB/dsm, dh_t/dv_t=dTB/dtau
        rv_, rh_ = tv - a["tbv"][rows], th - a["tbh"][rows]       # rv_, rh_ are V/H TB residuals (sim - obs, K)
        rt = lam * (xr[:, 1] - a["tau_star"][rows])               # rt is weighted prior residual lam*(tau - tau_star) (K)
        cost = rv_ ** 2 + rh_ ** 2 + rt ** 2                      # cost is current objective F = r^T r (K^2)
        # Residual vector r = [rv_, rh_, rt] has Jacobian J rows: [dv_s, dv_t], [dh_s, dh_t], [0, lam].
        # Half-gradient g = J^T r = 0.5 * dF/d[sm, tau]; factor of 2 in grad(F) = 2 J^T r cancels in step.
        # Note sm has no prior term in F, so lam appears only in A22 and g[:, 1].
        g = np.stack([dv_s * rv_ + dh_s * rh_, dv_t * rv_ + dh_t * rh_ + lam * rt], axis=1)  # g is J^T r (shape k, 2)
        A11 = dv_s ** 2 + dh_s ** 2                               # A11 is (J^T J)[0,0] curvature wrt sm
        A12 = dv_s * dv_t + dh_s * dh_t                           # A12 is (J^T J)[0,1] sm-tau cross-curvature
        A22 = dv_t ** 2 + dh_t ** 2 + lam ** 2                    # A22 is (J^T J)[1,1] curvature wrt tau (includes lam^2)
        # Active set: a variable at a bound whose descent direction (-g) points outward is frozen
        # (at lower bound, g > 0 means -g < 0 pushes below lo; at upper bound, g < 0 pushes above hi).
        lo_r, hi_r = lo[rows], hi[rows]                           # lo_r, hi_r are bounds for active rows
        free = ~(((xr <= lo_r) & (g > 0)) | ((xr >= hi_r) & (g < 0)))  # free masks coordinates allowed to move

        # Multiplicative diagonal damping (A + mr * diag(A)) step = -g is scale-invariant between
        # sm (m3/m3) and tau (nepers). Solve closed-form 2x2 Cramer's rule when both are free,
        # 1-D damped Newton step when one is frozen, or 0 if both are blocked against bounds.
        mr = mu[rows]                                             # mr is active-row Marquardt damping factor mu
        B11 = A11 * (1.0 + mr)                                    # B11 is diagonally damped A11
        B22 = A22 * (1.0 + mr)                                    # B22 is diagonally damped A22
        det = B11 * B22 - A12 ** 2                                # det is determinant of damped 2x2 matrix B
        both = free[:, 0] & free[:, 1]                            # both is True where both sm and tau are free
        step = np.zeros_like(xr)                                  # step is proposed LM update [d_sm, d_tau]
        with np.errstate(divide="ignore", invalid="ignore"):
            step[:, 0] = np.where(both, (-g[:, 0] * B22 + g[:, 1] * A12) / det,
                                  np.where(free[:, 0], -g[:, 0] / B11, 0.0))
            step[:, 1] = np.where(both, (-g[:, 1] * B11 + g[:, 0] * A12) / det,
                                  np.where(free[:, 1], -g[:, 1] / B22, 0.0))
        step = np.nan_to_num(step)
        xn = np.clip(xr + step, lo_r, hi_r)                       # xn is candidate iterate clipped to box [lo_r, hi_r]

        # Evaluate trial point: accept strictly lower cost and relax mu; otherwise reject and grow mu.
        th_n, tv_n = fwd(xn, rows)                                # th_n, tv_n are forward TB at trial point xn
        cost_n = _cost(th_n, tv_n, a["tbh"][rows], a["tbv"][rows], xn[:, 1], a["tau_star"][rows], lam)  # cost_n is trial cost at xn (K^2)
        accept = cost_n < cost                                    # accept marks strictly improving trials
        moved = np.abs(xn - xr)                                   # moved is actual clipped coordinate displacement
        x[rows[accept]] = xn[accept]
        mu[rows] = np.where(accept, np.maximum(mr * 0.3, 1e-12), mr * 10.0)
        n_iter[rows] += 1
        # Converged: an accepted step that is tiny, no free direction left, or damping so large
        # that no step can lower the cost any more (minimum to machine precision).
        tiny = accept & (moved[:, 0] < step_tol) & (moved[:, 1] < step_tol)  # tiny marks converged tiny accepted steps
        stuck = ~free.any(axis=1) | (mu[rows] > 1e12)                        # stuck marks corner-locked or max-damped rows
        done[rows[tiny | stuck]] = True
        stalled[rows[~tiny & free.any(axis=1) & (mu[rows] > 1e12)]] = True

    # Final forward evaluation at converged/stopped x and assign bound/non-convergence flags.
    th, tv = fwd(x, all_rows)
    cost = _cost(th, tv, a["tbh"], a["tbv"], x[:, 1], a["tau_star"], lam)
    flag = np.zeros(m, dtype=np.int32)                            # flag is per-element bitmask (0 = interior converged)
    flag[x[:, 0] <= lo[:, 0]] |= FLAG_SM_LOW
    flag[x[:, 0] >= hi[:, 0]] |= FLAG_SM_HIGH
    flag[x[:, 1] <= 0.0] |= FLAG_TAU_ZERO
    flag[x[:, 1] >= tau_max] |= FLAG_TAU_MAX
    flag[~done] |= FLAG_NOT_CONVERGED
    # A stall is a minimum only if the undamped, projected Gauss-Newton step there is ~0.
    # (old: a stall always counted as converged)
    if stalled.any():
        rows = np.flatnonzero(stalled)
        bad = _gn_step(x[rows], a, rows, lam, lo[rows], hi[rows], fwd) > STALL_TOL  # bad marks stalled rows failing GN optimality
        # The Mironov permittivity has a kink at sm = mvt, so TB has different slopes on its two sides.
        # A minimum can sit exactly on the kink; there the one-sided (lower-branch) Gauss-Newton step is
        # not 0, but the point is a true minimum. Accept it when the two one-sided slopes bracket 0.
        if bad.any():
            kr = rows[bad]                                        # kr is subset of stalled rows tested for kink minimum
            bad[bad] = ~_kink_minimum(x[kr], a, kr, lam, lo[kr], hi[kr], fwd)
        flag[rows[bad]] |= FLAG_NOT_CONVERGED
        # old: flag[rows[_gn_step(x[rows], a, rows, lam, lo[rows], hi[rows], fwd) > STALL_TOL]] |= FLAG_NOT_CONVERGED
    return {"sm": x[:, 0], "tau": x[:, 1], "cost": cost, "tbh_fit": th, "tbv_fit": tv, "flag": flag,
            "n_iter": n_iter}


def _gn_step(xr, a, rows, lam, lo_r, hi_r, fwd):
    """Largest component of the undamped projected Gauss-Newton step over free variables.

    Used only to check whether a stalled pixel (``mu > 1e12``) is already at a smooth
    constrained minimum. Solves the undamped normal equations ``A s = -g`` over the active set,
    clips ``xr + s`` to ``[lo_r, hi_r]``, and returns ``max(|s0|, |s1|)``. Singular systems
    yield NaN -> ``inf`` so stalled degenerate solves are flagged non-converged.
    """
    th, tv, dh_s, dv_s, dh_t, dv_t = fwd(xr, rows, jac=True)
    rv_, rh_ = tv - a["tbv"][rows], th - a["tbh"][rows]           # rv_, rh_ are V/H TB residuals (K)
    rt = lam * (xr[:, 1] - a["tau_star"][rows])                   # rt is weighted prior residual (K)
    g = np.stack([dv_s * rv_ + dh_s * rh_, dv_t * rv_ + dh_t * rh_ + lam * rt], axis=1)  # g is J^T r = 0.5 * grad(F)
    A11, A12, A22 = dv_s ** 2 + dh_s ** 2, dv_s * dv_t + dh_s * dh_t, dv_t ** 2 + dh_t ** 2 + lam ** 2  # A_ij are J^T J entries
    free = ~(((xr <= lo_r) & (g > 0)) | ((xr >= hi_r) & (g < 0)))  # free masks coordinates whose -g points inside [lo_r, hi_r]
    both = free[:, 0] & free[:, 1]                                 # both is True where both sm and tau are free
    with np.errstate(divide="ignore", invalid="ignore"):
        det = A11 * A22 - A12 ** 2                                 # det is determinant of undamped normal matrix A
        s0 = np.where(both, (-g[:, 0] * A22 + g[:, 1] * A12) / det, np.where(free[:, 0], -g[:, 0] / A11, 0.0))  # s0 is raw GN step in sm
        s1 = np.where(both, (-g[:, 1] * A11 + g[:, 0] * A12) / det, np.where(free[:, 1], -g[:, 1] / A22, 0.0))  # s1 is raw GN step in tau
    s0 = np.clip(xr[:, 0] + np.nan_to_num(s0, nan=np.inf), lo_r[:, 0], hi_r[:, 0]) - xr[:, 0]  # s0 becomes projected step in sm
    s1 = np.clip(xr[:, 1] + np.nan_to_num(s1, nan=np.inf), lo_r[:, 1], hi_r[:, 1]) - xr[:, 1]  # s1 becomes projected step in tau
    return np.maximum(np.abs(s0), np.abs(s1))


def _kink_minimum(xr, a, rows, lam, lo_r, hi_r, fwd, tol=1e-9):
    """True where ``sm`` sits on the Mironov transition ``mvt`` and is a valid minimum there.

    Because ``dielectric.mironov`` switches slope at ``sm = mvt``, LM can stall with a
    non-zero one-sided gradient when the true minimum sits on the kink. Optimality requires:
    1) ``dF/dsm`` from the lower branch (``sm == mvt``) is ``<= 0`` and from the upper
       branch (one float64 ULP above ``mvt``) is ``>= 0`` (subgradient brackets 0), and
    2) the 1-D Gauss-Newton step in ``tau`` (with ``sm`` fixed) is at most ``STALL_TOL``.
    """
    mvt = 0.02863 + 0.30673e-2 * a["clay"][rows] * 100.0            # mvt is Mironov transition moisture (dielectric.mironov Eqn 19)
    on = np.abs(xr[:, 0] - mvt) < tol                               # on masks rows sitting within tol of sm == mvt
    if not on.any():
        return on

    def grad(x):
        th, tv, dh_s, dv_s, dh_t, dv_t = fwd(x, rows, jac=True)
        rv_, rh_ = tv - a["tbv"][rows], th - a["tbh"][rows]
        g_s = dv_s * rv_ + dh_s * rh_                               # g_s is 0.5 * dF/dsm
        g_t = dv_t * rv_ + dh_t * rh_ + lam * lam * (x[:, 1] - a["tau_star"][rows])  # g_t is 0.5 * dF/dtau
        return g_s, g_t, dv_t ** 2 + dh_t ** 2 + lam ** 2

    xl = xr.copy()                                                  # xl shifts sm onto lower branch (sm <= mvt)
    xl[:, 0] = np.where(on, mvt, xr[:, 0])                            # lower branch (sm <= mvt)
    xu = xl.copy()                                                  # xu shifts sm one ULP onto upper branch (sm > mvt)
    xu[:, 0] = np.where(on, np.nextafter(mvt, np.inf), xr[:, 0])     # upper branch (sm > mvt)
    gl, gt, a22 = grad(xl)                                          # gl is left dF/dsm (x0.5); gt is tau gradient; a22 is tau curvature
    gu, _, _ = grad(xu)                                             # gu is right dF/dsm (x0.5)
    # Check active set for tau separately since sm is held on the kink.
    tau_free = ~(((xr[:, 1] <= lo_r[:, 1]) & (gt > 0)) | ((xr[:, 1] >= hi_r[:, 1]) & (gt < 0)))  # tau_free masks free tau directions
    tau_step = np.where(tau_free, np.abs(gt / a22), 0.0)            # tau_step is |1-D GN step in tau| with sm fixed
    return on & (gl <= 0) & (gu >= 0) & (tau_step <= STALL_TOL)


def retrieve_scipy(tbh, tbv, temp, omega, h, clay_fraction, angle_deg, tau_star, lam=LAMBDA,
                   sm_min=SM_BOUNDS[0], sm_max=SM_BOUNDS[1], tau_max=TAU_MAX, q=None, x0=None, nr=NR,
                   freq_ghz=FREQ_GHZ):
    """Reference R-DCA retrieval, one value at a time, with ``scipy.optimize.least_squares`` (TRF).

    Slow; for tests only. Arguments are scalars. Returns ``(sm, tau, cost)`` where
    ``cost = F(sm, tau) = sum(r^2)``.
    """
    from scipy.optimize import least_squares

    # 3-component residual r = [TBv_sim - TBv_obs, TBh_sim - TBh_obs, lam * (tau - tau_star)].
    def res(x):
        th, tv = tb_hv(x[0], x[1], temp, omega, h, clay_fraction, angle_deg, q=q, nr=nr, freq_ghz=freq_ghz)
        return np.array([tv - tbv, th - tbh, lam * (x[1] - tau_star)]).ravel()

    # Exact 3x2 analytic Jacobian dr / d[sm, tau].
    def jac(x):
        _, _, dh_s, dv_s, dh_t, dv_t = tb_hv(x[0], x[1], temp, omega, h, clay_fraction, angle_deg, q=q, nr=nr,
                                             freq_ghz=freq_ghz, jacobian=True)
        return np.array([[float(dv_s), float(dv_t)], [float(dh_s), float(dh_t)], [0.0, lam]])

    if x0 is None:
        x0 = [0.5 * (sm_min + sm_max), float(np.clip(tau_star, 0.0, tau_max))]  # x0 is default midpoint sm + clipped tau_star
    x0 = np.clip(x0, [sm_min, 0.0], [sm_max, tau_max])
    r = least_squares(res, x0, jac=jac, bounds=([sm_min, 0.0], [sm_max, tau_max]), method="trf",
                      xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=500)  # r is SciPy OptimizeResult (r.cost = 0.5 * sum r^2)
    # SciPy's least_squares reports 0.5 * sum(r^2); double it to match F(sm, tau).
    return float(r.x[0]), float(r.x[1]), float(2.0 * r.cost)

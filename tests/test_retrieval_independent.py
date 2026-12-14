"""Independent validation suite for Levenberg-Marquardt and Gauss-Newton in ``smap_rdca.retrieval``.

Covers all 6 independent verification layers without relying on external SMAP files by default:
  1. ``test_01_jacobian_finite_difference``: exact forward Jacobian vs central finite differences.
  2. ``test_02_lm_and_gn_2x2_algebra_vs_numpy_linalg``: 2x2 Cramer LM/GN & ``_gn_step`` vs ``np.linalg.solve``.
  3. ``test_03_round_trip_and_monotonic_decrease``: noiseless recovery (lam=0, lam=20) & cost monotonicity.
  4. ``test_04_independent_kkt_and_neighborhood_optimality``: solver-free finite-diff KKT & 8-neighbor nudge checks.
  5. ``test_05_mironov_kink_minima``: exact subgradient minima constructed at ``sm = mvt``.
  6. ``test_06_global_grid_and_independent_scipy_solvers``: 2-D grid search, SciPy TRF, and SciPy L-BFGS-B.
  7. ``test_07_flags_shapes_chunk_and_invalid_inputs``: bound flags, bitmasks, N-D shapes, chunks, invalid guards.
  8. ``test_08_optional_smap_v6_real_data_and_mutations``: optional ``SPL3SMP_E`` v6 + physics mutation checks.

Run standalone:
    python tests/test_retrieval_independent.py
    python tests/test_retrieval_independent.py --smap-file /path/to/SMAP_L3_SM_P_E_*.h5
Or with pytest:
    pytest tests/test_retrieval_independent.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "smap_rdca").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smap_rdca import retrieve, retrieve_scipy, tb_hv  # noqa: E402
from smap_rdca.smap_io import porosity, read_pass  # noqa: E402
from smap_rdca.retrieval import (  # noqa: E402
    FLAG_INVALID,
    FLAG_NOT_CONVERGED,
    FLAG_SM_HIGH,
    FLAG_SM_LOW,
    FLAG_TAU_MAX,
    FLAG_TAU_ZERO,
    LAMBDA,
    TAU_MAX,
    _cost,
    _gn_step,
)


def _sample_params(n, seed, h_range=(0.05, 0.9)):
    """Sample realistic physical ancillary inputs across dry-to-wet soil and clay ranges."""
    rng = np.random.default_rng(seed)
    return dict(
        temp=rng.uniform(270.0, 315.0, n),
        omega=rng.uniform(0.0, 0.12, n),
        h=rng.uniform(h_range[0], h_range[1], n),
        clay_fraction=rng.uniform(0.02, 0.55, n),
        angle_deg=rng.uniform(35.0, 45.0, n),
    ), rng


def _pure_cost(sm, tau, obs_h, obs_v, temp, omega, h, clay, angle, tau_star, lam):
    """Evaluate R-DCA cost using only the forward model (jacobian=False)."""
    th, tv = tb_hv(sm, tau, temp, omega, h, clay, angle)
    return _cost(th, tv, obs_h, obs_v, tau, tau_star, lam)


def test_01_jacobian_finite_difference():
    """Verify tb_hv(..., jacobian=True) against central finite differences away from Mironov kink."""
    p, rng = _sample_params(700, seed=101)
    sm = rng.uniform(0.02, 0.50, 700)
    tau = rng.uniform(0.01, 2.5, 700)
    mvt = 0.02863 + 0.30673 * p["clay_fraction"]
    keep = np.abs(sm - mvt) >= 1e-3
    sm, tau = sm[keep][:500], tau[keep][:500]
    p = {k: v[keep][:500] for k, v in p.items()}
    assert (sm < mvt[keep][:500]).sum() > 20 and (sm > mvt[keep][:500]).sum() > 20

    delta = 1e-6
    for q_label, q in (("DCA", None), ("SCA", np.zeros(500))):
        _, _, dh_s, dv_s, dh_t, dv_t = tb_hv(sm, tau, q=q, jacobian=True, **p)
        th_sp, tv_sp = tb_hv(sm + delta, tau, q=q, **p)
        th_sm, tv_sm = tb_hv(sm - delta, tau, q=q, **p)
        th_tp, tv_tp = tb_hv(sm, tau + delta, q=q, **p)
        th_tm, tv_tm = tb_hv(sm, tau - delta, q=q, **p)

        fd_hs = (th_sp - th_sm) / (2.0 * delta)
        fd_vs = (tv_sp - tv_sm) / (2.0 * delta)
        fd_ht = (th_tp - th_tm) / (2.0 * delta)
        fd_vt = (tv_tp - tv_tm) / (2.0 * delta)

        # 1.0 denominator floor prevents float64 cancellation where dTBv/dtau crosses 0 (r_sV == omega).
        rel_err = max(
            np.max(np.abs(dh_s - fd_hs) / np.maximum(np.abs(fd_hs), 1.0)),
            np.max(np.abs(dv_s - fd_vs) / np.maximum(np.abs(fd_vs), 1.0)),
            np.max(np.abs(dh_t - fd_ht) / np.maximum(np.abs(fd_ht), 1.0)),
            np.max(np.abs(dv_t - fd_vt) / np.maximum(np.abs(fd_vt), 1.0)),
        )
        print(f"[01] Jacobian FD ({q_label}): n={sm.size}, max rel err = {rel_err:.2e}")
        assert rel_err < 1e-6, f"{q_label} Jacobian mismatch: {rel_err}"


def test_02_lm_and_gn_2x2_algebra_vs_numpy_linalg():
    """Verify closed-form 2x2 Cramer LM/GN algebra and retrieval._gn_step against np.linalg.solve."""
    n = 200
    p, rng = _sample_params(n, seed=202)
    sm_min = np.full(n, 0.02)
    sm_max = rng.uniform(0.38, 0.55, n)
    tau_max = 5.0
    lo = np.stack([sm_min, np.zeros(n)], axis=1)
    hi = np.stack([sm_max, np.full(n, tau_max)], axis=1)

    # Craft 50 points in each of the 4 active-set combinations (interior / sm-pinned / tau-pinned / corner).
    xr = np.stack([rng.uniform(0.05, 0.35, n), rng.uniform(0.1, 2.0, n)], axis=1)
    xr[50:75, 0] = lo[50:75, 0]
    xr[75:100, 0] = hi[75:100, 0]
    xr[100:125, 1] = 0.0
    xr[125:150, 1] = tau_max
    xr[150:175, 0] = lo[150:175, 0]
    xr[150:175, 1] = 0.0
    xr[175:200, 0] = hi[175:200, 0]
    xr[175:200, 1] = tau_max

    th0, tv0 = tb_hv(xr[:, 0], xr[:, 1], **p)
    obs_h = th0 + rng.normal(0.0, 8.0, n)
    obs_v = tv0 + rng.normal(0.0, 8.0, n)
    # Push pinned coordinates outward in -g direction on part of the pinned subsets.
    obs_h[50:75] += 25.0
    obs_v[50:75] += 25.0
    obs_h[75:100] -= 25.0
    obs_v[75:100] -= 25.0
    tau_star = np.clip(xr[:, 1] + rng.normal(0.0, 0.3, n), 0.0, tau_max)
    tau_star[100:125] = -0.5
    tau_star[125:150] = 6.0
    tau_star[150:175] = -0.5
    tau_star[175:200] = 6.0
    lam = LAMBDA

    th, tv, dh_s, dv_s, dh_t, dv_t = tb_hv(xr[:, 0], xr[:, 1], jacobian=True, **p)
    rv_, rh_, rt = tv - obs_v, th - obs_h, lam * (xr[:, 1] - tau_star)
    g = np.stack([dv_s * rv_ + dh_s * rh_, dv_t * rv_ + dh_t * rh_ + lam * rt], axis=1)
    A11 = dv_s ** 2 + dh_s ** 2
    A12 = dv_s * dv_t + dh_s * dh_t
    A22 = dv_t ** 2 + dh_t ** 2 + lam ** 2
    free = ~(((xr <= lo) & (g > 0)) | ((xr >= hi) & (g < 0)))
    both = free[:, 0] & free[:, 1]
    assert np.any(~both & free.any(axis=1)) and np.any(~free.any(axis=1))

    max_step_err = 0.0
    for mu in (0.0, 1e-3, 1.0, 1e4):
        B11 = A11 * (1.0 + mu)
        B22 = A22 * (1.0 + mu)
        det = B11 * B22 - A12 ** 2
        cramer = np.zeros_like(xr)
        cramer[:, 0] = np.where(both, (-g[:, 0] * B22 + g[:, 1] * A12) / det,
                                np.where(free[:, 0], -g[:, 0] / B11, 0.0))
        cramer[:, 1] = np.where(both, (-g[:, 1] * B11 + g[:, 0] * A12) / det,
                                np.where(free[:, 1], -g[:, 1] / B22, 0.0))

        # Reference step built directly via 3x2 Jacobian J and np.linalg.solve.
        ref = np.zeros_like(xr)
        for i in range(n):
            J = np.array([[dv_s[i], dv_t[i]], [dh_s[i], dh_t[i]], [0.0, lam]])
            r = np.array([rv_[i], rh_[i], rt[i]])
            A_mat = J.T @ J
            g_vec = J.T @ r
            if both[i]:
                B_mat = A_mat + mu * np.diag(np.diag(A_mat))
                ref[i] = np.linalg.solve(B_mat, -g_vec)
            elif free[i, 0]:
                ref[i, 0] = -g_vec[0] / (A_mat[0, 0] * (1.0 + mu))
            elif free[i, 1]:
                ref[i, 1] = -g_vec[1] / (A_mat[1, 1] * (1.0 + mu))
        max_step_err = max(max_step_err, float(np.max(np.abs(cramer - ref))))

    # Directly verify retrieval._gn_step against projected undamped (mu=0) np.linalg.solve.
    a_dict = dict(
        tbh=obs_h, tbv=obs_v, temp=p["temp"], omega=p["omega"], h=p["h"],
        clay=p["clay_fraction"], angle=p["angle_deg"], tau_star=tau_star,
    )
    rows = np.arange(n)

    def fwd(x, idx, jac=False):
        return tb_hv(x[:, 0], x[:, 1], p["temp"][idx], p["omega"][idx], p["h"][idx],
                     p["clay_fraction"][idx], p["angle_deg"][idx], jacobian=jac)

    gn_actual = _gn_step(xr, a_dict, rows, lam, lo, hi, fwd)
    gn_ref = np.zeros(n)
    for i in range(n):
        J = np.array([[dv_s[i], dv_t[i]], [dh_s[i], dh_t[i]], [0.0, lam]])
        r = np.array([rv_[i], rh_[i], rt[i]])
        A_mat = J.T @ J
        g_vec = J.T @ r
        raw = np.zeros(2)
        if both[i]:
            raw = np.linalg.solve(A_mat, -g_vec)
        elif free[i, 0]:
            raw[0] = -g_vec[0] / A_mat[0, 0]
        elif free[i, 1]:
            raw[1] = -g_vec[1] / A_mat[1, 1]
        proj = np.clip(xr[i] + raw, lo[i], hi[i]) - xr[i]
        gn_ref[i] = np.max(np.abs(proj))
    gn_err = float(np.max(np.abs(gn_actual - gn_ref)))

    print(f"[02] LM 2x2 vs linalg.solve: max |dstep| = {max_step_err:.2e}; _gn_step max |d| = {gn_err:.2e}")
    assert max_step_err < 1e-13 and gn_err < 1e-13


def test_03_round_trip_and_monotonic_decrease():
    """Verify exact synthetic recovery and strict non-increasing cost across LM iterations."""
    n = 2000
    p, rng = _sample_params(n, seed=303)
    sm0 = rng.uniform(0.04, 0.45, n)
    tau0 = rng.uniform(0.03, 1.5, n)
    tbh, tbv = tb_hv(sm0, tau0, **p)

    r0 = retrieve(tbh, tbv, tau_star=tau0 + rng.uniform(-0.3, 0.3, n), lam=0.0, **p)
    assert np.all((r0["flag"] & FLAG_NOT_CONVERGED) == 0)
    assert np.max(np.abs(r0["sm"] - sm0)) < 1e-8 and np.max(np.abs(r0["tau"] - tau0)) < 1e-8

    r20 = retrieve(tbh, tbv, tau_star=tau0, lam=LAMBDA, **p)
    assert np.all((r20["flag"] & FLAG_NOT_CONVERGED) == 0)
    assert np.max(np.abs(r20["sm"] - sm0)) < 1e-8 and np.max(np.abs(r20["tau"] - tau0)) < 1e-8

    # Check monotonic cost decrease on noisy pixels step by step.
    m = 100
    pn, rng_n = _sample_params(m, seed=304)
    thn, tvn = tb_hv(rng_n.uniform(0.04, 0.45, m), rng_n.uniform(0.03, 1.5, m), **pn)
    th_obs = thn + rng_n.normal(0.0, 5.0, m)
    tv_obs = tvn + rng_n.normal(0.0, 5.0, m)
    tau_s = rng_n.uniform(0.05, 1.0, m)
    prev_cost = np.full(m, np.inf)
    max_uphill = -np.inf
    for k in range(1, 11):
        rk = retrieve(th_obs, tv_obs, tau_star=tau_s, max_iter=k, **pn)
        diff = rk["cost"] - prev_cost
        max_uphill = max(max_uphill, float(np.max(diff)))
        assert np.all(diff <= 1e-12), f"Cost increased at iter {k}: max {np.max(diff)}"
        prev_cost = rk["cost"]

    print(f"[03] Round-trip max |dsm| = {np.max(np.abs(r20['sm'] - sm0)):.2e}; "
          f"monotonic max dCost = {max_uphill:.2e}")


def test_04_independent_kkt_and_neighborhood_optimality():
    """Check finite-diff KKT conditions and 8-neighbor perturbations using only _cost() and tb_hv()."""
    n = 400
    p, rng = _sample_params(n, seed=404)
    sm_min = np.full(n, 0.02)
    sm_max = rng.uniform(0.35, 0.55, n)
    tau_star = rng.uniform(0.05, 1.0, n)
    # Generate physical noisy observations (kept below max possible physical TB ~ temp - 1 K).
    th0, tv0 = tb_hv(rng.uniform(0.04, 0.45, n), tau_star, **p)
    obs_h = np.clip(th0 + rng.normal(0.0, 6.0, n), 50.0, p["temp"] - 1.0)
    obs_v = np.clip(tv0 + rng.normal(0.0, 6.0, n), 50.0, p["temp"] - 1.0)
    # Push subsets onto all 4 box bounds cleanly while keeping physical TB <= temp.
    th_dry, tv_dry = tb_hv(sm_min[:30], tau_star[:30], **{k: v[:30] for k, v in p.items()})
    obs_h[:30] = np.minimum(p["temp"][:30] - 0.5, th_dry + 8.0)
    obs_v[:30] = np.minimum(p["temp"][:30] - 0.5, tv_dry + 8.0)
    obs_h[30:60] = np.maximum(50.0, obs_h[30:60] - 45.0)
    obs_v[30:60] = np.maximum(50.0, obs_v[30:60] - 45.0)
    tau_star[60:90] = -0.3
    obs_v[60:90] = np.minimum(p["temp"][60:90] - 0.5, obs_v[60:90] + 15.0)
    tau_star[90:120] = 5.4

    res = retrieve(obs_h, obs_v, tau_star=tau_star, sm_min=sm_min, sm_max=sm_max, **p)
    assert np.all((res["flag"] & FLAG_NOT_CONVERGED) == 0), (
        f"Unexpected non-convergence on indices {np.flatnonzero(res['flag'] & FLAG_NOT_CONVERGED)}"
    )

    sm, tau, c0 = res["sm"], res["tau"], res["cost"]
    assert np.any((res["flag"] & FLAG_SM_LOW) != 0) and np.any((res["flag"] & FLAG_SM_HIGH) != 0)
    assert np.any((res["flag"] & FLAG_TAU_ZERO) != 0) and np.any((res["flag"] & FLAG_TAU_MAX) != 0)

    mvt = 0.02863 + 0.30673 * p["clay_fraction"]
    d = 1e-7
    tol = 2e-2
    for i in range(n):
        kwargs = dict(obs_h=obs_h[i], obs_v=obs_v[i], temp=p["temp"][i], omega=p["omega"][i],
                      h=p["h"][i], clay=p["clay_fraction"][i], angle=p["angle_deg"][i],
                      tau_star=tau_star[i], lam=LAMBDA)
        # Soil moisture KKT via pure finite differences.
        at_lo_sm = sm[i] <= sm_min[i] + 1e-11
        at_hi_sm = sm[i] >= sm_max[i] - 1e-11
        near_kink = abs(sm[i] - mvt[i]) < 1e-5
        if at_lo_sm:
            slope_r = (_pure_cost(sm[i] + d, tau[i], **kwargs) - c0[i]) / d
            assert slope_r >= -tol, f"Pixel {i} at sm_min has downhill inward slope {slope_r}"
        elif at_hi_sm:
            slope_l = (c0[i] - _pure_cost(sm[i] - d, tau[i], **kwargs)) / d
            assert slope_l <= tol, f"Pixel {i} at sm_max has downhill inward slope {slope_l}"
        elif near_kink:
            slope_l = (c0[i] - _pure_cost(sm[i] - d, tau[i], **kwargs)) / d
            slope_r = (_pure_cost(sm[i] + d, tau[i], **kwargs) - c0[i]) / d
            assert slope_l <= tol and slope_r >= -tol
        else:
            grad_sm = (_pure_cost(sm[i] + d, tau[i], **kwargs) - _pure_cost(sm[i] - d, tau[i], **kwargs)) / (2.0 * d)
            assert abs(grad_sm) < tol * max(1.0, abs(c0[i])), f"Pixel {i} non-zero grad_sm {grad_sm}"

        # Tau KKT via pure finite differences.
        at_lo_tau = tau[i] <= 1e-11
        at_hi_tau = tau[i] >= TAU_MAX - 1e-11
        if at_lo_tau:
            slope_r = (_pure_cost(sm[i], tau[i] + d, **kwargs) - c0[i]) / d
            assert slope_r >= -tol, f"Pixel {i} at tau=0 has downhill inward slope {slope_r}"
        elif at_hi_tau:
            slope_l = (c0[i] - _pure_cost(sm[i], tau[i] - d, **kwargs)) / d
            assert slope_l <= tol, f"Pixel {i} at tau_max has downhill inward slope {slope_l}"
        else:
            grad_tau = (_pure_cost(sm[i], tau[i] + d, **kwargs) - _pure_cost(sm[i], tau[i] - d, **kwargs)) / (2.0 * d)
            assert abs(grad_tau) < tol * max(1.0, abs(c0[i])), f"Pixel {i} non-zero grad_tau {grad_tau}"

    # Vectorized 8-neighbor perturbation check across two scales.
    worst_drop = 0.0
    for eps in (1e-5, 1e-7):
        for ds in (-eps, 0.0, eps):
            for dt in (-eps, 0.0, eps):
                if ds == 0.0 and dt == 0.0:
                    continue
                sm_p = np.clip(sm + ds, sm_min, sm_max)
                tau_p = np.clip(tau + dt, 0.0, TAU_MAX)
                cp = _pure_cost(sm_p, tau_p, obs_h, obs_v, p["temp"], p["omega"], p["h"],
                                p["clay_fraction"], p["angle_deg"], tau_star, LAMBDA)
                drop = float(np.max(c0 - cp))
                worst_drop = max(worst_drop, drop)
                assert drop < 1e-8, f"Found neighbor lower by {drop} at eps={eps}"

    print(f"[04] Independent KKT + 8-neighbor check: n={n}, max neighbor cost improvement = {worst_drop:.2e}")


def test_05_mironov_kink_minima():
    """Verify exact kink minima constructed at sm = mvt pass without FLAG_NOT_CONVERGED."""
    n_cand = 400
    p, rng = _sample_params(n_cand, seed=505)
    mvt = 0.02863 + 0.30673 * p["clay_fraction"]
    tau0 = rng.uniform(0.05, 0.8, n_cand)

    # Evaluate TB and left/right slopes straddling the Mironov transition sm = mvt.
    th0, tv0, dh_l, dv_l, dh_t, dv_t = tb_hv(mvt, tau0, jacobian=True, **p)
    _, _, dh_r, dv_r, _, _ = tb_hv(np.nextafter(mvt, np.inf), tau0, jacobian=True, **p)

    # Construct unit-bisector residual r = j_r/||j_r|| - j_l/||j_l|| (size 0.5-3 K),
    # guaranteeing j_l . r < 0 < j_r . r without blowing up ||r|| on nearly collinear slopes.
    jl = np.stack([dh_l, dv_l], axis=1)
    jr = np.stack([dh_r, dv_r], axis=1)
    r_dir = jr / np.linalg.norm(jr, axis=1, keepdims=True) - jl / np.linalg.norm(jl, axis=1, keepdims=True)
    r_norm = np.linalg.norm(r_dir, axis=1)
    r_tb = r_dir * (rng.uniform(0.5, 3.0, n_cand) / np.maximum(r_norm, 1e-12))[:, None]
    tau_s_all = tau0 + (dh_t * r_tb[:, 0] + dv_t * r_tb[:, 1]) / (LAMBDA ** 2)
    gl_chk = dh_l * r_tb[:, 0] + dv_l * r_tb[:, 1]
    gr_chk = dh_r * r_tb[:, 0] + dv_r * r_tb[:, 1]
    valid_cand = (r_norm > 1e-9) & (gl_chk < -1e-5) & (gr_chk > 1e-5) & (tau_s_all > 0.02) & (tau_s_all < TAU_MAX) & (mvt > 0.03) & (mvt < 0.45)
    idx = np.flatnonzero(valid_cand)[:100]
    assert idx.size == 100, f"Only built {idx.size} kink cases"

    pk = {k: v[idx] for k, v in p.items()}
    oh = th0[idx] - r_tb[idx, 0]
    ov = tv0[idx] - r_tb[idx, 1]
    ts = tau_s_all[idx]
    mvt_k = mvt[idx]

    r = retrieve(oh, ov, tau_star=ts, **pk)
    assert np.all((r["flag"] & FLAG_NOT_CONVERGED) == 0), "Kink minimum incorrectly flagged"
    max_dist = float(np.max(np.abs(r["sm"] - mvt_k)))
    assert max_dist < 1e-6, f"Missed kink minimum: {max_dist}"

    # Independent 8-neighbor check around the recovered kink minima.
    for eps in (1e-5, 1e-7):
        for ds in (-eps, 0.0, eps):
            for dt in (-eps, 0.0, eps):
                if ds == 0.0 and dt == 0.0:
                    continue
                cp = _pure_cost(np.clip(r["sm"] + ds, 0.02, 0.5), np.clip(r["tau"] + dt, 0.0, TAU_MAX),
                                oh, ov, pk["temp"], pk["omega"], pk["h"], pk["clay_fraction"],
                                pk["angle_deg"], ts, LAMBDA)
                assert np.all(r["cost"] - cp < 1e-8)

    print(f"[05] Mironov kink minima: {len(idx)} built & converged cleanly, max |sm - mvt| = {max_dist:.2e}")


def test_06_global_grid_and_independent_scipy_solvers():
    """Cross-check against dense 2-D grid search, SciPy TRF (retrieve_scipy), and SciPy L-BFGS-B."""
    n = 150
    p, rng = _sample_params(n, seed=606, h_range=(0.05, 1.5))
    sm_max = rng.uniform(0.36, 0.52, n)
    sm_true = rng.uniform(0.03, sm_max - 0.01)
    tau_true = rng.uniform(0.02, 1.5, n)
    th0, tv0 = tb_hv(sm_true, tau_true, **p)
    obs_h = th0 + rng.normal(0.0, 6.0, n)
    obs_v = tv0 + rng.normal(0.0, 6.0, n)
    # Include unphysical/noisy TBh >= TBv cases like noisy SMAP pixels.
    obs_h[:15] = obs_v[:15] + rng.uniform(0.5, 4.0, 15)
    tau_star = np.clip(tau_true + rng.normal(0.0, 0.25, n), 0.0, 2.0)

    r = retrieve(obs_h, obs_v, tau_star=tau_star, sm_max=sm_max, **p)
    assert np.all((r["flag"] & FLAG_NOT_CONVERGED) == 0)

    # 1. Exhaustive 150x150 brute-force grid check per pixel.
    g_sm_frac = np.linspace(0.0, 1.0, 150)
    worst_vs_grid = -np.inf
    for i in range(n):
        sm_g = 0.02 + (sm_max[i] - 0.02) * g_sm_frac
        tau_hi = min(TAU_MAX, max(2.5, tau_star[i] + 1.5))
        tau_g = np.linspace(0.0, tau_hi, 150)
        SM, TAU = np.meshgrid(sm_g, tau_g, indexing="ij")
        c_grid = _pure_cost(SM, TAU, obs_h[i], obs_v[i], p["temp"][i], p["omega"][i],
                            p["h"][i], p["clay_fraction"][i], p["angle_deg"][i], tau_star[i], LAMBDA)
        worst_vs_grid = max(worst_vs_grid, float(r["cost"][i] - np.min(c_grid)))
    assert worst_vs_grid <= 1e-10, f"Grid found lower cost by {worst_vs_grid}"

    # 2. SciPy Trust-Region Reflective (retrieve_scipy) and independent L-BFGS-B (no Jacobian passed).
    max_dsm_trf, max_dtau_trf, worst_trf = 0.0, 0.0, -np.inf
    worst_lbfgsb = -np.inf
    sm_scan5 = np.linspace(0.0, 1.0, 5)
    for i in range(n):
        kw = {k: p[k][i] for k in p}
        s_trf, t_trf, c_trf = retrieve_scipy(obs_h[i], obs_v[i], tau_star=tau_star[i],
                                             sm_max=sm_max[i], **kw)
        max_dsm_trf = max(max_dsm_trf, abs(r["sm"][i] - s_trf))
        max_dtau_trf = max(max_dtau_trf, abs(r["tau"][i] - t_trf))
        worst_trf = max(worst_trf, r["cost"][i] - c_trf)

        def obj(x):
            th, tv = tb_hv(x[0], x[1], kw["temp"], kw["omega"], kw["h"], kw["clay_fraction"], kw["angle_deg"])
            return float(_cost(th, tv, obs_h[i], obs_v[i], x[1], tau_star[i], LAMBDA))

        sm_cand = 0.02 + (sm_max[i] - 0.02) * sm_scan5
        best_s = sm_cand[int(np.argmin([obj([s, tau_star[i]]) for s in sm_cand]))]
        res_lb = minimize(obj, [best_s, tau_star[i]], method="L-BFGS-B",
                          bounds=[(0.02, sm_max[i]), (0.0, TAU_MAX)],
                          options={"ftol": 1e-15, "gtol": 1e-12})
        worst_lbfgsb = max(worst_lbfgsb, float(r["cost"][i] - res_lb.fun))

    print(f"[06] Global & SciPy checks (n={n}): max(cost-grid)={worst_vs_grid:.2e}, "
          f"TRF max|dsm|={max_dsm_trf:.2e}, max(cost-LBFGSB)={worst_lbfgsb:.2e}")
    assert max_dsm_trf < 1e-6 and max_dtau_trf < 1e-6 and worst_trf <= 1e-10
    assert worst_lbfgsb <= 1e-7


def test_07_flags_shapes_chunk_and_invalid_inputs():
    """Verify bitmask combinations, arbitrary shapes, chunk invariance, and invalid-input guards."""
    kw = dict(temp=300.0, omega=0.06, h=0.4, clay_fraction=0.2, angle_deg=40.0)
    th_lo, tv_lo = tb_hv(0.02, 0.2, **kw)
    th_bare, tv_bare = tb_hv(0.02, 0.0, **kw)
    th_hi, tv_hi = tb_hv(0.42, 0.2, **kw)

    # Construct 4 bound-clamped cases + 1 corner case (sm_low | tau_zero = 5).
    r_lo = retrieve(th_lo + 40.0, tv_lo + 40.0, tau_star=0.2, sm_max=0.42, **kw)
    r_hi = retrieve(th_hi - 50.0, tv_hi - 50.0, tau_star=0.2, sm_max=0.42, **kw)
    r_t0 = retrieve(th_bare, tv_bare, tau_star=-0.5, sm_max=0.42, **kw)
    r_tm = retrieve(th_hi, tv_hi, tau_star=6.0, sm_max=0.42, **kw)
    assert (r_lo["flag"][0] & FLAG_SM_LOW) == FLAG_SM_LOW
    assert (r_hi["flag"][0] & FLAG_SM_HIGH) == FLAG_SM_HIGH
    assert (r_t0["flag"][0] & FLAG_TAU_ZERO) == FLAG_TAU_ZERO
    assert (r_tm["flag"][0] & FLAG_TAU_MAX) == FLAG_TAU_MAX
    assert (r_t0["flag"][0] & (FLAG_SM_LOW | FLAG_TAU_ZERO)) == (FLAG_SM_LOW | FLAG_TAU_ZERO)

    # Shape (5, 7) and chunk invariance.
    p, rng = _sample_params(35, seed=707)
    sm_t = rng.uniform(0.04, 0.45, 35).reshape(5, 7)
    tau_t = rng.uniform(0.05, 1.0, 35).reshape(5, 7)
    p2 = {k: v.reshape(5, 7) for k, v in p.items()}
    th2, tv2 = tb_hv(sm_t, tau_t, **p2)
    ra = retrieve(th2, tv2, tau_star=tau_t + 0.1, chunk=11, **p2)
    rb = retrieve(th2, tv2, tau_star=tau_t + 0.1, chunk=100, **p2)
    assert ra["sm"].shape == (5, 7) and np.array_equal(ra["sm"], rb["sm"]) and np.array_equal(ra["flag"], rb["flag"])

    # Invalid inputs (including HydroBlocks clay % > 1 mistake) -> FLAG_INVALID (64) & NaN.
    bad = [
        dict(tbh=np.nan, tbv=285.0, tau_star=0.2, sm_min=0.02, sm_max=0.5, **kw),
        dict(tbh=270.0, tbv=np.inf, tau_star=0.2, sm_min=0.02, sm_max=0.5, **kw),
        dict(tbh=270.0, tbv=285.0, tau_star=0.2, sm_min=0.4, sm_max=0.3, **kw),
        dict(tbh=270.0, tbv=285.0, tau_star=0.2, sm_min=0.02, sm_max=0.5,
             **{**kw, "clay_fraction": 20.0}),
        dict(tbh=270.0, tbv=285.0, tau_star=0.2, sm_min=0.02, sm_max=0.5, **{**kw, "temp": 0.0}),
        dict(tbh=270.0, tbv=285.0, tau_star=0.2, sm_min=0.02, sm_max=0.5, **{**kw, "omega": 1.0}),
        dict(tbh=0.0, tbv=285.0, tau_star=0.2, sm_min=0.02, sm_max=0.5, **kw),
        dict(tbh=270.0, tbv=285.0, tau_star=0.2, sm_min=0.02, sm_max=0.5, q=-0.01, **kw),
    ]
    for case in bad:
        out = retrieve(**case)
        assert out["flag"][0] == FLAG_INVALID and np.isnan(out["sm"][0])

    # Scalar configuration errors raise ValueError.
    for bad_arg in (dict(lam=-1.0), dict(tau_max=0.0), dict(freq_ghz=0.0), dict(n_scan=0), dict(max_iter=0)):
        raised = False
        try:
            retrieve(th_lo, tv_lo, tau_star=0.2, **kw, **bad_arg)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad_arg}"

    print("[07] Flags, shapes, chunks, and invalid-input guards: PASS")


def test_08_optional_smap_v6_real_data_and_mutations(smap_file=None):
    """Optional Layer 6 check against a real SPL3SMP_E v6 HDF5 file when --smap-file is given."""
    if smap_file is None:
        print("[08] Optional SMAP v6 check: SKIPPED (pass --smap-file PATH to run)")
        return
    d = read_pass(smap_file, "AM")
    qf = d["retrieval_qual_flag_dca"]
    sm_max = porosity(d["bulk_density"])
    rec = np.isin(qf, [0, 8]) & np.isfinite(d["soil_moisture_dca"]) & np.isfinite(sm_max)
    r = retrieve(
        d["tb_h_corrected"][rec], d["tb_v_corrected"][rec], d["surface_temperature"][rec],
        d["albedo_dca"][rec], d["roughness_coefficient_dca"][rec], d["clay_fraction"][rec],
        d["boresight_incidence"][rec], d["vegetation_opacity_scav"][rec], sm_max=sm_max[rec],
    )
    ok = (r["flag"] & (FLAG_NOT_CONVERGED | FLAG_INVALID | 1 | 2 | 4 | 8)) == 0
    rmse = float(np.sqrt(np.mean((r["sm"][ok] - d["soil_moisture_dca"][rec][ok]) ** 2)))
    assert rmse < 1e-3, f"SMAP v6 SM RMSE too large: {rmse}"

    # Verify mutations blow up error by > 10x.
    for label, mut in (("q=0", dict(q=0.0)), ("nr=(0,0)", dict(nr=(0, 0))), ("lam=10", dict(lam=10.0))):
        rm = retrieve(
            d["tb_h_corrected"][rec], d["tb_v_corrected"][rec], d["surface_temperature"][rec],
            d["albedo_dca"][rec], d["roughness_coefficient_dca"][rec], d["clay_fraction"][rec],
            d["boresight_incidence"][rec], d["vegetation_opacity_scav"][rec], sm_max=sm_max[rec], **mut,
        )
        m_rmse = float(np.sqrt(np.mean((rm["sm"][ok] - d["soil_moisture_dca"][rec][ok]) ** 2)))
        assert m_rmse > 10.0 * rmse, f"Mutation {label} did not degrade enough: {m_rmse}"
    print(f"[08] SMAP v6 real-data check ({ok.sum()} interior cells): SM RMSE = {rmse:.2e} m3/m3")


def main():
    parser = argparse.ArgumentParser(description="Independent validation for smap_rdca.retrieval")
    parser.add_argument("--smap-file", default=None, help="Optional SPL3SMP_E v6 HDF5 file for Layer 6 check")
    args = parser.parse_args()

    test_01_jacobian_finite_difference()
    test_02_lm_and_gn_2x2_algebra_vs_numpy_linalg()
    test_03_round_trip_and_monotonic_decrease()
    test_04_independent_kkt_and_neighborhood_optimality()
    test_05_mironov_kink_minima()
    test_06_global_grid_and_independent_scipy_solvers()
    test_07_flags_shapes_chunk_and_invalid_inputs()
    test_08_optional_smap_v6_real_data_and_mutations(args.smap_file)
    print("ALL INDEPENDENT TESTS PASSED")


if __name__ == "__main__":
    main()

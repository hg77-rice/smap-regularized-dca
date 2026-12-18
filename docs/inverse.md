# Inverse Retrieval (`retrieve`)

Given observed horizontal and vertical brightness temperatures `(TB_H, TB_V)` together with soil and vegetation ancillary inputs, `retrieve()` simultaneously recovers volumetric soil moisture `sm` and slant vegetation optical depth `tau` (`smap_rdca/retrieval.py`).

![Inverse R-DCA retrieval pipeline](img/inverse_pipeline.jpg)

## Objective Function and Prior Regularization

For every pixel or HRU, the solver minimizes the regularized nonlinear least-squares cost $F = \mathbf{r}^T \mathbf{r}$ (Chaubell et al., 2022, Eq. 1; O'Neill et al., 2021, p. 39):

$$
F(m_v, \tau) = \left(T_{B,V}^{\mathrm{sim}} - T_{B,V}^{\mathrm{obs}}\right)^2 + \left(T_{B,H}^{\mathrm{sim}} - T_{B,H}^{\mathrm{obs}}\right)^2 + \lambda^2 \left(\tau - \tau^{\ast}\right)^2
$$

$$
\mathbf{r} = \begin{bmatrix} T_{B,V}^{\mathrm{sim}} - T_{B,V}^{\mathrm{obs}} \\ T_{B,H}^{\mathrm{sim}} - T_{B,H}^{\mathrm{obs}} \\ \lambda\,(\tau - \tau^{\ast}) \end{bmatrix}, \qquad \mathbf{J} = \begin{bmatrix} \partial T_{B,V}/\partial m_v & \partial T_{B,V}/\partial \tau \\ \partial T_{B,H}/\partial m_v & \partial T_{B,H}/\partial \tau \\ 0 & \lambda \end{bmatrix}
$$

Because $T_{B,H}$ and $T_{B,V}$ respond similarly to soil moisture and vegetation, solving an unregularized two-channel system ($\lambda = 0$) tends to amplify instrument noise into large, opposing errors in `sm` and `tau`. Adding the prior term anchored to $\tau^{\ast}$ stabilizes the inversion. With the SMAP default $\lambda = 20\;\mathrm{K/neper}$, drifting `0.05` nepers from $\tau^{\ast}$ adds $1\;\mathrm{K}^2$ to $F$—the same penalty as a `1 K` brightness-temperature misfit—so the converged solution intentionally balances a small TB residual against prior consistency.

Retrievals stay within the box bounds $m_{v,\min} \le m_v \le m_{v,\max}$ (default `[0.02, 0.5]`, or per-cell porosity `1 - bulk_density / 2.65` to match SMAP) and $0 \le \tau \le \tau_{\max}$ (default `[0, 5]`).

## Solver Pipeline (`retrieval.py`)

`retrieve()` broadcasts all input arrays to a common shape, isolates valid elements, and processes them in memory-bounded batches (`chunk = 100000`):

- **Input validation.** Any non-finite value or physical violation (`temp <= 0`, `clay_fraction` outside `[0, 1]`, invalid `omega`, `h`, `angle_deg`, bounds, or non-positive TB) immediately receives `FLAG_INVALID` (`64`) and `NaN` outputs without entering the solver.
- **Initial scan.** Before starting gradient steps, `retrieve()` evaluates `tb_hv(..., jacobian=False)` at `n_scan = 41` soil moisture candidates spanning `[sm_min, sm_max]` at `tau0 = clip(tau_star, 0, tau_max)`. Starting from the lowest-cost point places the iterate on the right side of the Mironov slope kink $m_{vt}$.
- **Active-set Levenberg–Marquardt (`_solve`).** On each iteration, only unfinished elements (`~done`) are evaluated using `tb_hv(..., jacobian=True)` to assemble $\mathbf{g} = \mathbf{J}^T \mathbf{r}$ and $\mathbf{A} = \mathbf{J}^T \mathbf{J}$. Any coordinate sitting on a bound whose descent direction points outward is frozen, and the scale-invariant damped system $(\mathbf{A} + \mu\,\mathrm{diag}(\mathbf{A}))\Delta\mathbf{x} = -\mathbf{g}$ is solved analytically via $2 \times 2$ Cramer's rule and clipped to bounds. Steps that strictly lower $F$ are accepted ($\mu \leftarrow \max(0.3\mu, 10^{-12})$); rejected steps increase damping ($\mu \leftarrow 10\mu$). Iteration stops once an accepted step moves both variables by less than `step_tol = 1e-9`, all directions lock, or $\mu > 10^{12}$.
- **Stall and Mironov-kink verification (`_gn_step`, `_kink_minimum`).** If damping reaches $\mu > 10^{12}$, `_gn_step()` checks the undamped projected Gauss–Newton step and marks the solve converged when it is at most `STALL_TOL = 1e-6`. When a true minimum sits directly on the Mironov kink ($|m_v - m_{vt}| < 10^{-9}$), `_kink_minimum()` verifies that the left and right one-sided derivatives bracket zero ($(\partial F/\partial m_v)^{-} \le 0 \le (\partial F/\partial m_v)^{+}$) and the $\tau$ step is at most `1e-6`.
- **SciPy reference (`retrieve_scipy`).** A scalar `scipy.optimize.least_squares(..., method="trf")` implementation using the same residual and analytical Jacobian is included strictly for independent unit-test verification.

## Status Flags (`out["flag"]`)

Flag bits are combined with bitwise OR (`|=`). Because valid solutions often clamp cleanly onto a physical bound such as $\tau = 0$, test convergence with `(out["flag"] & FLAG_NOT_CONVERGED) == 0` rather than `out["flag"] == 0`.

| Constant | Bit Value | Meaning |
| --- | --- | --- |
| — | `0` | Converged strictly inside all bounds |
| `FLAG_SM_LOW` | `1` | Soil moisture clamped at lower bound `sm_min` |
| `FLAG_SM_HIGH` | `2` | Soil moisture clamped at upper bound `sm_max` |
| `FLAG_TAU_ZERO` | `4` | Slant VOD clamped at `0` |
| `FLAG_TAU_MAX` | `8` | Slant VOD clamped at upper bound `tau_max` |
| `FLAG_NOT_CONVERGED` | `32` | Hit `max_iter` or failed stall and kink optimality checks |
| `FLAG_INVALID` | `64` | Non-finite or out-of-range input (`NaN` outputs) |

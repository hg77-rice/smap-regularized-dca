# Inverse Retrieval (`retrieve`)

Recovers soil moisture `sm` and slant VOD `tau` from `(TB_H, TB_V)` via regularized nonlinear least squares (`smap_rdca/retrieval.py`).

![Inverse R-DCA retrieval pipeline](img/inverse_pipeline.jpg)

## Cost Function and Regularization

Minimizes $F = \mathbf{r}^T \mathbf{r}$ per pixel (Chaubell et al., 2022, Eq. 1; O'Neill et al., 2021, p. 39):

$$
F(m_v, \tau) = \left(T_{B,V}^{\mathrm{sim}} - T_{B,V}^{\mathrm{obs}}\right)^2 + \left(T_{B,H}^{\mathrm{sim}} - T_{B,H}^{\mathrm{obs}}\right)^2 + \lambda^2 \left(\tau - \tau^{\ast}\right)^2
$$

$$
\mathbf{r} = \begin{bmatrix} T_{B,V}^{\mathrm{sim}} - T_{B,V}^{\mathrm{obs}} \\ T_{B,H}^{\mathrm{sim}} - T_{B,H}^{\mathrm{obs}} \\ \lambda\,(\tau - \tau^{\ast}) \end{bmatrix}, \qquad \mathbf{J} = \begin{bmatrix} \partial T_{B,V}/\partial m_v & \partial T_{B,V}/\partial \tau \\ \partial T_{B,H}/\partial m_v & \partial T_{B,H}/\partial \tau \\ 0 & \lambda \end{bmatrix}
$$

- **Why regularize VOD:** $T_{B,H}$ and $T_{B,V}$ are strongly correlated; $\lambda > 0$ prevents noise from causing large, opposing swings in `sm` and `tau`.
- **Penalty scale** ($\lambda = 20\;\mathrm{K/neper}$): A `0.05` neper shift from prior $\tau^{\ast}$ adds $1\;\mathrm{K}^2$ (equivalent to a `1 K` TB residual), leaving a small forward TB residual at the optimum.
- **Box bounds:** $m_{v,\min} \le m_v \le m_{v,\max}$ (default `[0.02, 0.5]`, or per-cell porosity `1 - bulk_density / 2.65`) and $0 \le \tau \le \tau_{\max}$ (default `[0, 5]`).

## Solver Pipeline (`retrieval.py`)

`retrieve()` broadcasts inputs, masks invalid pixels, and solves valid pixels in `chunk = 100000` batches:

1. **Validate & mask:** Non-finite or out-of-range inputs (`sm_min`/`sm_max`, `temp <= 0`, `omega`, `h < 0`, `clay_fraction`, `angle_deg`, `tbh`/`tbv <= 0`, `q < 0`) exit immediately with `flag = 64` and `NaN` outputs.
2. **Start scan:** Evaluates `tb_hv(..., jacobian=False)` at `n_scan = 41` `sm` points across `[sm_min, sm_max]` at `tau0 = clip(tau_star, 0, tau_max)` to land on the right side of the Mironov kink `m_vt`.
3. **Active-set Levenberg–Marquardt (`_solve`):** Iterates only on unfinished pixels (`~done`), builds $\mathbf{g} = \mathbf{J}^T \mathbf{r}$ and $\mathbf{A} = \mathbf{J}^T \mathbf{J}$ using `tb_hv(..., jacobian=True)`, freezes bound-active outward variables, solves $(\mathbf{A} + \mu\,\mathrm{diag}(\mathbf{A}))\Delta\mathbf{x} = -\mathbf{g}$ via $2 \times 2$ Cramer's rule, and clips to `[lo, hi]`. Accepts strictly decreasing cost ($\mu \leftarrow \max(0.3\mu, 10^{-12})$) or rejects ($\mu \leftarrow 10\mu$) until $|\Delta\mathbf{x}| < 10^{-9}$ (`step_tol`), all bounds lock, or $\mu > 10^{12}$.
4. **Stall & kink checks (`_gn_step`, `_kink_minimum`):** Stalled pixels ($\mu > 10^{12}$) pass if the undamped projected Gauss–Newton step is $\le 10^{-6}$ (`STALL_TOL`), or if they sit on the Mironov kink ($|m_v - m_{vt}| < 10^{-9}$) with bracketing one-sided slopes ($(\partial F/\partial m_v)^{-} \le 0 \le (\partial F/\partial m_v)^{+}$) and $\tau$ step $\le 10^{-6}$.
5. **Reference solver (`retrieve_scipy`):** Scalar `scipy.optimize.least_squares(..., method="trf")` used only for independent tests.

## Status Bitmask Flags (`out["flag"]`)

Check convergence with `(out["flag"] & FLAG_NOT_CONVERGED) == 0` (bound-clamped pixels are valid but nonzero):

| Constant | Bit | Meaning |
| --- | --- | --- |
| — | `0` | Interior converged |
| `FLAG_SM_LOW` / `FLAG_SM_HIGH` | `1` / `2` | `sm` at `sm_min` / `sm_max` |
| `FLAG_TAU_ZERO` / `FLAG_TAU_MAX` | `4` / `8` | `tau` at `0` / `tau_max` |
| `FLAG_NOT_CONVERGED` | `32` | `max_iter` hit or failed stall/kink optimality check |
| `FLAG_INVALID` | `64` | Invalid or non-finite input (`NaN` outputs) |

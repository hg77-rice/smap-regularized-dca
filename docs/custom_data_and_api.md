# Custom Inputs & API Reference

## Passing Custom / Non-SMAP Data (30-m, HRU, or Field Grids)

`tb_hv()` and `retrieve()` are decoupled from SMAP files and grid resolution (`smap_io.py` is optional). All inputs broadcast via NumPy and can be replaced with custom arrays or scalars:

```python
import numpy as np
from smap_rdca import FLAG_NOT_CONVERGED, nadir_to_slant_tau, retrieve, tb_hv

n = 5000  # e.g., 30-m HRUs or custom 2-D grid
tbh_obs, tbv_obs = np.full(n, 232.0), np.full(n, 254.0)
temp_k, porosity = np.full(n, 294.5), np.full(n, 0.46)
angle_deg = 40.0

clay_fraction = np.full(n, 22.0) / 100.0                   # % -> [0, 1]
tau_star = nadir_to_slant_tau(np.full(n, 0.14), angle_deg)  # nadir -> slant

out = retrieve(
    tbh=tbh_obs, tbv=tbv_obs, temp=temp_k, omega=0.05, h=0.13,
    clay_fraction=clay_fraction, angle_deg=angle_deg, tau_star=tau_star,
    sm_min=0.02, sm_max=porosity, lam=20.0,
)
ok = (out["flag"] & FLAG_NOT_CONVERGED) == 0

tbh_sim, tbv_sim = tb_hv(
    sm=out["sm"], tau=out["tau"], temp=temp_k,
    omega=0.05, h=0.13, clay_fraction=clay_fraction, angle_deg=angle_deg,
)
```

### Custom Data Checklist

- `clay_fraction` in `[0, 1]` (divide `%` by `100.0`; `mironov`/`tb_hv` raise `ValueError` outside `[0, 1]`, `retrieve` sets `flag = 64`).
- `tau` / `tau_star` must be **slant** (convert via `nadir_to_slant_tau(tau_nadir, angle_deg)`).
- `temp` must be in **Kelvin** (`<= 0` raises `flag = 64` in `retrieve`).
- Override `sm_min`/`sm_max` (e.g., porosity), `tau_max`, `lam` (`0.0` removes prior), or `q` (`0.0` for SCA).

## Public API Summary

### Core (`import smap_rdca`)

| Symbol | Role |
| --- | --- |
| `mironov(sm, clay_fraction, freq_ghz=1.41, derivative=False)` | Complex soil permittivity (and `d(eps)/d(sm)`). |
| `fresnel(eps, theta, derivative=False)` | Smooth `(rv, rh)` at `theta` in **radians** (and `d(r)/d(eps)`). |
| `tb_hv(sm, tau, temp, omega, h, clay_fraction, angle_deg, ..., jacobian=False)` | Forward `(tbh, tbv)`, plus 4 partials if `jacobian=True`. |
| `nadir_to_slant_tau(tau_nadir, angle_deg)` / `slant_to_nadir_tau(tau_slant, angle_deg)` | Convert between nadir VOD and slant VOD (`sec(theta)` scaling). |
| `retrieve(tbh, tbv, ..., tau_star, lam=20.0, sm_min=0.02, sm_max=0.5, ...)` | Vectorized R-DCA solver returning `dict(sm, tau, cost, tbh_fit, tbv_fit, flag, n_iter)`. |
| `retrieve_scipy(...)` | Scalar SciPy TRF reference solver (tests only). |
| `FREQ_GHZ`, `Q_PER_H`, `NR`, `LAMBDA`, `SM_BOUNDS`, `TAU_MAX`, `STALL_TOL` | Default physics and solver constants. |
| `FLAG_SM_LOW`, `FLAG_SM_HIGH`, `FLAG_TAU_ZERO`, `FLAG_TAU_MAX`, `FLAG_NOT_CONVERGED`, `FLAG_INVALID` | Bitmask flags (`1, 2, 4, 8, 32, 64`). |

### Optional SMAP I/O (`from smap_rdca import smap_io`)

- `smap_io.read_pass(path, pass_, fields)` — Reads `AM`/`PM` fields from `SPL3SMP_E` HDF5 files (`netCDF4` required; `-9999` -> `NaN`).
- `smap_io.porosity(bulk_density)` — Computes `1.0 - bulk_density / 2.65` (NumPy only).
- `smap_io.sample_cells(...)`, `smap_io.concat(...)`, `smap_io.file_date(path)` — Validation sampling helpers.

## Verification

```bash
python tests/test_smap_real.py                  # real SMAP v6 fixture (NumPy only)
python tests/test_retrieval_independent.py      # solver, Jacobian, and kink suite
python examples/validate_smap_l3.py /path/to/SMAP_L3_SM_P_E_*.h5 --pass both
```

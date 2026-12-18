# Custom Inputs & API Reference

## Working with Custom Grids (30-m HRUs, Models, or Field Data)

Both `tb_hv()` and `retrieve()` operate purely on NumPy arrays and scalars (`smap_io.py` is optional), so you can substitute your own datasets at any spatial resolution—such as HydroBlocks 30-m HRUs, land-surface model states, or field observations—without touching SMAP HDF5 files. Every input is broadcast automatically to a common shape, and results are returned in that same shape.

```python
import numpy as np
from smap_rdca import FLAG_NOT_CONVERGED, nadir_to_slant_tau, retrieve, tb_hv

# Example: N custom 30-m HRUs or model grid cells
n = 5000
tbh_obs = np.full(n, 232.0)
tbv_obs = np.full(n, 254.0)
temp_k = np.full(n, 294.5)
porosity = np.full(n, 0.46)
angle_deg = 40.0

# Convert percent clay -> [0, 1] and nadir VOD -> slant opacity
clay_fraction = np.full(n, 22.0) / 100.0
tau_star = nadir_to_slant_tau(np.full(n, 0.14), angle_deg)

# Run R-DCA retrieval with per-cell porosity and custom prior weight
out = retrieve(
    tbh=tbh_obs, tbv=tbv_obs, temp=temp_k, omega=0.05, h=0.13,
    clay_fraction=clay_fraction, angle_deg=angle_deg, tau_star=tau_star,
    sm_min=0.02, sm_max=porosity, lam=20.0,
)
ok = (out["flag"] & FLAG_NOT_CONVERGED) == 0

# Evaluate the forward RTM on retrieved or model states
tbh_sim, tbv_sim = tb_hv(
    sm=out["sm"], tau=out["tau"], temp=temp_k,
    omega=0.05, h=0.13, clay_fraction=clay_fraction, angle_deg=angle_deg,
)
```

### Key Input Conventions

- **Clay fraction in `[0, 1]`:** Divide percent clay (for example, `clay = 22.0`) by `100.0`. Passing values outside `[0, 1]` raises `ValueError` in `mironov()` and `tb_hv()`, and triggers `FLAG_INVALID` (`64`) in `retrieve()`.
- **Slant VOD:** Both `tau` and `tau_star` represent slant optical depth ($\tau_{\mathrm{nadir}} / \cos\theta$). Convert nadir VOD with `nadir_to_slant_tau(tau_nadir, angle_deg)`.
- **Kelvin temperatures:** Effective temperature `temp` must be in Kelvin (`<= 0` is flagged invalid).
- **Custom physics and bounds:** You can pass per-cell `sm_min` and `sm_max` (such as soil porosity), tune `tau_max`, disable the VOD prior with `lam=0.0`, or switch off H/V polarization mixing with `q=0.0` for SCA-style behavior.

## Public API

### Forward Model and Helpers (`import smap_rdca`)

| Function | Purpose |
| --- | --- |
| `mironov` | Compute complex soil permittivity from moisture and clay fraction; pass `derivative=True` for `d(eps)/d(sm)`. |
| `fresnel` | Compute smooth-surface complex reflectivities `(rv, rh)` at incidence angle `theta` in radians; supports `derivative=True`. |
| `tb_hv` | Run the full $\tau\text{-}\omega$ forward model for `(tbh, tbv)` in Kelvin; pass `jacobian=True` for all four partial derivatives. |
| `nadir_to_slant_tau` | Scale nadir VOD by `1 / cos(theta)` given `angle_deg` in `[0, 90)`. |
| `slant_to_nadir_tau` | Convert slant VOD back to nadir VOD by multiplying by `cos(theta)`. |

### Retrieval and Constants (`import smap_rdca`)

| Symbol | Purpose |
| --- | --- |
| `retrieve` | Vectorized active-set Levenberg–Marquardt R-DCA solver; returns `sm`, `tau`, `cost`, `tbh_fit`, `tbv_fit`, `flag`, and `n_iter`. |
| `retrieve_scipy` | Scalar `scipy.optimize.least_squares` (TRF) reference solver used to verify `retrieve` in tests. |
| `LAMBDA`, `SM_BOUNDS`, `TAU_MAX` | Default regularization (`20.0`), SM bounds (`(0.02, 0.5)`), and slant VOD upper bound (`5.0`). |
| `FREQ_GHZ`, `Q_PER_H`, `NR`, `STALL_TOL` | Default frequency (`1.41 GHz`), DCA mixing factor (`0.1771`), roughness exponents `(2, 2)`, and stall tolerance (`1e-6`). |
| `FLAG_*` | Status bitmask constants: `FLAG_SM_LOW`, `FLAG_SM_HIGH`, `FLAG_TAU_ZERO`, `FLAG_TAU_MAX`, `FLAG_NOT_CONVERGED`, `FLAG_INVALID`. |

### Optional SMAP I/O (`from smap_rdca import smap_io`)

| Helper | Purpose |
| --- | --- |
| `read_pass` | Read `AM` or `PM` variables from a `SPL3SMP_E` HDF5 file (`netCDF4` required); maps `-9999` fills to `NaN`. |
| `porosity` | Compute SMAP's upper soil moisture bound `1.0 - bulk_density / 2.65` using NumPy only. |
| `sample_cells`, `concat`, `file_date` | Utilities for sampling valid grid cells across passes and parsing SMAP filenames. |

## Verification Commands

```bash
python tests/test_smap_real.py                  # real SMAP v6 regression tests (NumPy only)
python tests/test_retrieval_independent.py      # analytical Jacobian, solver, and kink tests
python examples/validate_smap_l3.py /path/to/SMAP_L3_SM_P_E_*.h5 --pass both
```

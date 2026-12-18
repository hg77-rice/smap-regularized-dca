# smap-rdca

`smap-rdca` provides a vectorized Python implementation of the SMAP Regularized Dual-Channel Algorithm (R-DCA). It includes both the L-band $\tau\text{-}\omega$ forward radiative transfer model for H and V brightness temperatures and a Levenberg–Marquardt solver that retrieves volumetric soil moisture and slant vegetation optical depth (VOD).

The core package depends only on NumPy and does not tie you to SMAP HDF5 files or a 9-km grid. You can pass NumPy arrays at any spatial resolution—from 30-m hydrologic response units to regional rasters—or single scalar values, with all inputs broadcast together automatically.

![SMAP L-band tau-omega radiative transfer geometry](docs/img/tau_omega_geometry.jpg)

## Installation

Install the NumPy-only core package from the repository root, or add optional SMAP file I/O if you plan to read `SPL3SMP_E` HDF5 products directly:

```bash
pip install -e .                                # core package (NumPy only)
pip install -e ".[io]"                          # includes netCDF4 for reading SMAP files
pip install --no-build-isolation --no-deps -e . # offline HPC or existing conda environment
```

## Quick Example

```python
from smap_rdca import retrieve, tb_hv

# Forward model: predict H and V brightness temperatures (K)
tbh, tbv = tb_hv(
    sm=0.25, tau=0.12, temp=295.0, omega=0.05, h=0.13,
    clay_fraction=0.2, angle_deg=40.0,
)

# Inverse retrieval: recover soil moisture and slant tau from observed TB
out = retrieve(
    tbh=[220.0, 250.0], tbv=[245.0, 265.0], temp=295.0, omega=0.05,
    h=0.13, clay_fraction=0.2, angle_deg=40.0, tau_star=0.1,
)
print(out["sm"], out["tau"], out["flag"])
```

The retrieval returns a dictionary containing `sm`, `tau`, `cost`, `tbh_fit`, `tbv_fit`, `flag`, and `n_iter` in the broadcast shape of your inputs.

## Documentation

- [Forward Model (`docs/forward.md`)](docs/forward.md) — Dielectric mixing, Fresnel reflection, H–Q roughness, slant $\tau\text{-}\omega$ emission, and analytical Jacobians.
- [Inverse Retrieval (`docs/inverse.md`)](docs/inverse.md) — Regularized cost function, active-set Levenberg–Marquardt, Mironov-kink handling, and status flags.
- [Custom Inputs & API Reference (`docs/custom_data_and_api.md`)](docs/custom_data_and_api.md) — Working with 30-m HRU or field grids, unit rules, and the public API.

## Repository Layout

The library lives in `smap_rdca/`, cleanly split by physical stage: `dielectric.py` handles Mironov (2009) soil permittivity, `model.py` implements Fresnel reflectivity, H–Q roughness, and $\tau\text{-}\omega$ emission (plus VOD conversion helpers), `retrieval.py` provides the vectorized solver (`retrieve`) alongside a SciPy reference (`retrieve_scipy`), and `smap_io.py` adds optional `SPL3SMP_E` HDF5 reading and a `porosity()` helper. Public functions and flag constants are re-exported in `__init__.py`.

For a quick sanity check on real data, run the standalone validation script against any SMAP `SPL3SMP_E` file (`examples/validate_smap_l3.py`), or run the test suites:

```bash
python tests/test_smap_real.py             # real SMAP v6 regression tests (NumPy only)
python tests/test_retrieval_independent.py # analytical Jacobian, solver, and kink tests
```

## References

- Chaubell, J., et al. (2022). *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, 15, 102–114.
- O'Neill, P., et al. (2021). *SMAP L2 & L3 Soil Moisture (Passive) ATBD*, Rev. G, JPL D-66480.
- Mironov, V. L., et al. (2009). *IEEE Trans. Geosci. Remote Sens.*, 47(7), 2059–2070.

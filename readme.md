# smap-rdca

Vectorized Python implementation of the SMAP Regularized Dual-Channel Algorithm (R-DCA) $\tau\text{-}\omega$ forward model and Levenberg–Marquardt retrieval for soil moisture and slant vegetation optical depth (VOD).

![SMAP L-band tau-omega radiative transfer geometry](docs/img/tau_omega_geometry.jpg)

## Installation

```bash
pip install -e .                                # core (NumPy only)
pip install -e ".[io]"                          # with optional SMAP netCDF4 reader
pip install --no-build-isolation --no-deps -e . # offline HPC / existing conda env
```

## Quick Usage

```python
from smap_rdca import tb_hv, retrieve

# Forward: soil moisture (m3/m3) + slant tau (nepers) -> TBh, TBv (K)
tbh, tbv = tb_hv(sm=0.25, tau=0.12, temp=295.0, omega=0.05, h=0.13,
                 clay_fraction=0.2, angle_deg=40.0)

# Inverse: arbitrary array shapes are broadcast together
out = retrieve(tbh=[220.0, 250.0], tbv=[245.0, 265.0], temp=295.0, omega=0.05,
               h=0.13, clay_fraction=0.2, angle_deg=40.0, tau_star=0.1)
print(out["sm"], out["tau"], out["flag"])
```

Both `tb_hv` and `retrieve` are resolution-agnostic and accept arbitrary arrays (e.g., 30-m or 9-km) or scalars; `retrieve` returns a `dict` (`sm`, `tau`, `cost`, `tbh_fit`, `tbv_fit`, `flag`, `n_iter`).

## Documentation

- [Forward Model (`docs/forward.md`)](docs/forward.md) — Mironov permittivity, Fresnel + H–Q roughness, slant $\tau\text{-}\omega$ emission, and Jacobian
- [Inverse Retrieval (`docs/inverse.md`)](docs/inverse.md) — R-DCA objective, active-set Levenberg–Marquardt, kink check, and flags
- [Custom Inputs & API Reference (`docs/custom_data_and_api.md`)](docs/custom_data_and_api.md) — passing custom 30-m/HRU arrays, unit conversions, and API table

## Package Layout

- `smap_rdca/__init__.py` — public API, version, and flag constants
- `smap_rdca/dielectric.py` — Mironov (2009) soil permittivity and `d(eps)/d(sm)`
- `smap_rdca/model.py` — Fresnel reflectivity, H–Q roughness, $\tau\text{-}\omega$ emission, Jacobian, and `tau` helpers
- `smap_rdca/retrieval.py` — vectorized R-DCA solver (`retrieve`) and SciPy reference (`retrieve_scipy`)
- `smap_rdca/smap_io.py` — optional SMAP L3 (`SPL3SMP_E`) reader and `porosity()`
- `examples/validate_smap_l3.py` — CLI validation against any SMAP `SPL3SMP_E` HDF5 file

Run tests: `python tests/test_smap_real.py` (real SMAP v6 fixture, NumPy only) and `python tests/test_retrieval_independent.py` (independent solver checks).

## References

- Chaubell, J., et al. (2022). *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, 15, 102–114.
- O'Neill, P., et al. (2021). *SMAP L2 & L3 Soil Moisture (Passive) ATBD*, Rev. G, JPL D-66480.
- Mironov, V. L., et al. (2009). *IEEE Trans. Geosci. Remote Sens.*, 47(7), 2059–2070.

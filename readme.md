# SMAP R-DCA forward model and retrieval in Python

A Python port of the SMAP regularized dual-channel algorithm (R-DCA). It has a tau-omega forward model for H and V
brightness temperature (Mironov dielectric, Fresnel reflectivity with roughness) and a vectorized
Levenberg-Marquardt retrieval of soil moisture and slant vegetation optical depth (VOD) from the two channels.

Reference: J. Chaubell et al., "Regularized Dual-Channel Algorithm for the Retrieval of Soil Moisture and Vegetation
Optical Depth From SMAP Measurements," *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, vol. 15,
pp. 102-114, 2022.

## Folder structure

```
smap_rdca/
  __init__.py     public functions and constants
  dielectric.py   Mironov soil permittivity (port of soil_fun_mironov.m), with d(eps)/d(sm)
  model.py        tau-omega H/V brightness temperature (port of model_function.m, reflcoeff.m), with Jacobian
  retrieval.py    retrieve: vectorized R-DCA retrieval; retrieve_scipy: slow one-value reference solver
  smap_io.py      read SMAP L3 enhanced (SPL3SMP_E) files, sample cells, porosity from bulk density
_matlab/          the developers' MATLAB reference code and the Chaubell et al. (2022) paper
```

## Forward model

Port of the developers' MATLAB code in `_matlab/`.

- tau-omega model with one temperature for soil and canopy (SMAP `surface_temperature`).
- tau is the slant opacity, as in the SMAP `vegetation_opacity` fields: gamma = exp(-tau), no sec(theta).
- Soil roughness: Q = 0.1771 h, N = 2 for H and V.
- Mironov dielectric at 1.41 GHz. Clay is a fraction (0-1), as in the SMAP `clay_fraction` field.

## Retrieval

No MATLAB retrieval code was available. The cost function and prior follow Chaubell et al. (2022) and the SMAP
L2/L3 passive ATBD (Rev. G).

- Cost: F = (TBv_sim - TBv)^2 + (TBh_sim - TBh)^2 + lambda^2 (tau - tau*)^2, with lambda = 20 and
  tau* = `vegetation_opacity_scav`.
- Bounds: SM in [0.02, porosity], with porosity = 1 - bulk_density/2.65; tau in [0, 5]. The SM bounds are taken
  from the SMAP product (0.02 is its `valid_min`; its DCA soil moisture never exceeds porosity), not from the papers.
- Solver: Levenberg-Marquardt with an active set for the bounds, started from a scan over SM at tau = tau*.
  The reference documents do not give SMAP's solver, start point or upper tau bound; these are choices made here.

The output flag bits (bounds hit, not converged, invalid input) are documented in `retrieval.py`.

## Usage

```python
from smap_rdca import tb_hv, retrieve

# Forward model: soil moisture (m3/m3) and slant tau -> TBh, TBv (K)
tbh, tbv = tb_hv(sm=0.25, tau=0.12, temp=295.0, omega=0.05, h=0.13,
                 clay_fraction=0.2, angle_deg=40.0)
print(tbh, tbv)

# Retrieval: inputs of any shape are broadcast together
out = retrieve(tbh=[220.0, 250.0], tbv=[245.0, 265.0], temp=295.0, omega=0.05, h=0.13,
               clay_fraction=0.2, angle_deg=40.0, tau_star=0.1)
print(out["sm"], out["tau"], out["flag"])
```

`retrieve` returns a dict with `sm`, `tau`, `cost`, `tbh_fit`, `tbv_fit`, `flag` and `n_iter`. Its default upper
SM bound is `sm_max=0.5`; SMAP uses porosity, so to match SMAP pass `sm_max=smap_io.porosity(bulk_density)`.

> **Disclaimer:** this code may contain inaccuracies and has not been fully tested. Check the results before relying
> on them.
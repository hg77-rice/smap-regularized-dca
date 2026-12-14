# SMAP R-DCA forward model and retrieval in Python

A Python port of the SMAP regularized dual-channel algorithm (R-DCA). It has a $\tau\text{-}\omega$ forward model for H and V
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

- $\tau\text{-}\omega$ model with one temperature $T$ for soil and canopy (SMAP `surface_temperature`).
- $\tau$ is the slant opacity, as in the SMAP `vegetation_opacity` fields: $\gamma = e^{-\tau}$, with no $\sec\theta$ factor.
- Soil roughness: $Q = 0.1771\,h$ and $N = 2$ for H and V.
- Mironov dielectric at 1.41 GHz. Clay is a fraction (0-1), as in the SMAP `clay_fraction` field.

## Retrieval

No MATLAB retrieval code was available. The cost function and prior follow Chaubell et al. (2022) and the SMAP
L2/L3 passive ATBD (Rev. G).

The cost, minimized over soil moisture $m_v$ and $\tau$, is

$$
F = \left(T_{Bv}^{\mathrm{sim}} - T_{Bv}^{\mathrm{obs}}\right)^2 + \left(T_{Bh}^{\mathrm{sim}} - T_{Bh}^{\mathrm{obs}}\right)^2 + \lambda^2 \left(\tau - \tau^{*}\right)^2
$$

with $\lambda = 20$ and $\tau^{*}$ = `vegetation_opacity_scav`.

- Bounds: $0.02 \le m_v \le \phi$ and $0 \le \tau \le 5$, with porosity $\phi = 1 - \rho_b / 2.65$ ($\rho_b$ = SMAP
  `bulk_density`, g cm⁻³). The $m_v$ bounds are taken from the SMAP product (0.02 is its `valid_min`; its DCA soil
  moisture never exceeds $\phi$), not from the papers.
- Solver: Levenberg-Marquardt with an active set for the bounds, started from a scan over $m_v$ at $\tau = \tau^{*}$.
  The reference documents do not give SMAP's solver, start point or upper $\tau$ bound; these are choices made here.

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

## Warning:
dielectic.py: It converts clay_fraction (0–1) into percent C = clay_fraction * 100. (Pitfall: if accidentally we pass HydroBlocks clay already in %, like 20, C becomes 2000%.)

## Related references

- O'Neill, P., et al. (2021). SMAP Algorithm Theoretical Basis Document: Level 2 & 3 Soil Moisture (Passive) Data
  Products, Revision G. JPL D-66480.
- Piepmeier, J., et al. (2021). SMAP Algorithm Theoretical Basis Document: L1B Radiometer Data Product (L1B_TB), Rev. D.
- Vergopolan, N., et al. (2020). Combining hyper-resolution land surface modeling with SMAP brightness temperatures to
  obtain 30-m soil moisture estimates. *Remote Sensing of Environment*, 242, 111740.
  https://doi.org/10.1016/j.rse.2020.111740
- Vergopolan, N., et al. (2021). SMAP-HydroBlocks, a 30-m satellite-based soil moisture dataset for the conterminous
  US. *Scientific Data*, 8, 264. https://doi.org/10.1038/s41597-021-01050-2
- Vergopolan, N., et al. (2022). High-resolution soil moisture data reveal complex multi-scale spatial variability
  across the United States. *Geophysical Research Letters*, 49, e2022GL098586. https://doi.org/10.1029/2022GL098586

> **Disclaimer:** this code may contain inaccuracies and has not been fully tested. Check the results before relying
> on them.
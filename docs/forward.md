# Forward Model (`tb_hv`)

The forward model simulates L-band (`1.41 GHz`) horizontal and vertical brightness temperatures from soil moisture, slant vegetation optical depth (VOD), and surface/canopy properties. It is implemented in `smap_rdca/dielectric.py` and `smap_rdca/model.py`.

![Forward tau-omega pipeline](img/forward_pipeline.jpg)

## 1. Mironov Soil Permittivity (`dielectric.py: mironov`)

Wet soil permittivity is governed mainly by how tightly water molecules are bound to mineral surfaces. Given volumetric soil moisture `sm` and `clay_fraction` ($C = 100\,f_{\mathrm{clay}}$ in percent), `mironov()` evaluates the empirical regressions of Mironov et al. (2009, Eqs. 17–25) to compute complex relative permittivity $\varepsilon = (n_m + i\,k_m)^2$.

At low moisture, water clings to clay particles and contributes less to the dielectric response; once moisture crosses the transition threshold

$$
m_{vt} = 0.02863 + 0.0030673\,C
$$

additional pore water behaves as free water with a steeper slope. Linear mixing in refractive index $(n_m, k_m)$ across these two regimes keeps $\varepsilon(m_v)$ continuous everywhere while introducing a slope kink at $m_{vt}$.

## 2. Smooth Fresnel Reflection (`model.py: fresnel`)

From the complex permittivity $\varepsilon$ and local incidence angle $\theta$ (`radians` in `fresnel`; `degrees` in `tb_hv`), Fresnel's equations give the smooth-surface complex reflection amplitudes and power reflectivities $R_p^{\ast} = |r_p|^2$:

$$
s = \sqrt{\varepsilon - \sin^2\theta}, \qquad r_V = \frac{\varepsilon\cos\theta - s}{\varepsilon\cos\theta + s}, \qquad r_H = \frac{\cos\theta - s}{\cos\theta + s}
$$

## 3. Surface Roughness and Polarization Mixing (`model.py: tb_hv`)

Natural soil surfaces scatter energy across polarizations and lower overall reflectivity. `tb_hv()` applies the H–Q roughness parameterization with $Q = 0.1771\,h$ by default for R-DCA (pass `q=0.0` for legacy SCA behavior) and $N_H = N_V = 2$:

$$
r_{s,H} = \big[(1 - Q) R_H^{\ast} + Q R_V^{\ast}\big] \exp\!\left(-h\cos^{N_H}\theta\right)
$$

$$
r_{s,V} = \big[(1 - Q) R_V^{\ast} + Q R_H^{\ast}\big] \exp\!\left(-h\cos^{N_V}\theta\right)
$$

## 4. Slant-Path $\tau\text{-}\omega$ Emission (`model.py: tb_hv`)

Assuming a single effective temperature $T$ (`temp`) for soil and canopy, and using slant opacity $\tau$ (which already incorporates $\sec\theta$), one-way canopy transmissivity is $\gamma = e^{-\tau}$. The observed surface brightness temperature combines attenuated soil emission, direct upward canopy emission, and downward canopy emission reflected back up by the soil:

$$
T_{B,p} = T(1 - r_{s,p})\gamma + T(1 - \omega)(1 - \gamma) + T(1 - \omega)(1 - \gamma) r_{s,p} \gamma, \quad p \in \{H, V\}
$$

![SMAP L-band tau-omega radiative transfer geometry](img/tau_omega_geometry.jpg)

## Analytical Sensitivities (`derivative=True`, `jacobian=True`)

Each forward function can compute exact analytical derivatives via the chain rule alongside the forward output, avoiding finite-difference tuning errors and cleanly handling the Mironov branch switch at $m_{vt}$. When enabled, `mironov(..., derivative=True)` returns `(eps, deps)` with $\partial\varepsilon/\partial m_v$, `fresnel(..., derivative=True)` returns `(rv, rh, drv, drh)` with $\partial r_p/\partial\varepsilon$, and `tb_hv(..., jacobian=True)` returns `(tbh, tbv, dtbh_dsm, dtbv_dsm, dtbh_dtau, dtbv_dtau)`.

Leave `jacobian=False` (the default) for pure forward runs or ensemble data assimilation (EnKF); enable `jacobian=True` for inverse optimization, variational/EKF tangent-linear operators, or checking automatic differentiation ports.

## Inputs and Units

| Parameter | Units or Range | Description |
| --- | --- | --- |
| `sm` | `m³/m³` | Volumetric soil moisture |
| `tau` | nepers (slant) | Slant optical depth along viewing path; convert nadir VOD with `nadir_to_slant_tau()` |
| `temp` | `K` | Single effective soil and canopy radiating temperature |
| `omega` | `[0, 1)` | Canopy single-scattering albedo |
| `h` | `>= 0` | Surface roughness height parameter |
| `clay_fraction` | `[0, 1]` | Clay mass fraction, not percent; raises `ValueError` if outside `[0, 1]` |
| `angle_deg` | degrees | Sensor incidence angle (`fresnel()` takes `theta` in radians) |
| `q` | dimensionless | H/V polarization mixing; defaults to `0.1771 * h` (`0.0` for SCA) |

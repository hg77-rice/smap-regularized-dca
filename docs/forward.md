# Forward Model (`tb_hv`)

Computes 1.41 GHz horizontal and vertical brightness temperatures `(TB_H, TB_V)` from soil moisture `sm`, slant VOD `tau`, and surface/canopy properties (`smap_rdca/dielectric.py`, `smap_rdca/model.py`).

![Forward tau-omega pipeline](img/forward_pipeline.jpg)

## 1. Mironov Soil Permittivity (`dielectric.py: mironov`)

Maps `sm` and `clay_fraction` ($C = 100\,f_{\mathrm{clay}}$ in `%`) to complex relative permittivity $\varepsilon = (n_m + i\,k_m)^2$ using Mironov et al. (2009, Eqs. 17–25):

$$
m_{vt} = 0.02863 + 0.0030673\,C
$$

Linear refractive-index mixing switches slope at transition moisture $m_{vt}$ between bound water (`sm <= m_vt`) and free pore water (`sm > m_vt`), giving a continuous $\varepsilon(m_v)$ with a slope kink at $m_{vt}$.

## 2. Smooth Fresnel Reflection (`model.py: fresnel`)

Converts $\varepsilon$ and incidence angle $\theta$ (`radians` in `fresnel`; `degrees` in `tb_hv`) into smooth reflection amplitudes and power reflectivities $R_p^{\ast} = |r_p|^2$:

$$
s = \sqrt{\varepsilon - \sin^2\theta}, \qquad r_V = \frac{\varepsilon\cos\theta - s}{\varepsilon\cos\theta + s}, \qquad r_H = \frac{\cos\theta - s}{\cos\theta + s}
$$

## 3. Roughness & Polarization Mixing (`model.py: tb_hv`)

Applies H–Q roughness with $Q = 0.1771\,h$ (R-DCA default; pass `q=0.0` for SCA) and $N_H = N_V = 2$:

$$
r_{s,H} = \big[(1 - Q) R_H^{\ast} + Q R_V^{\ast}\big] \exp\!\left(-h\cos^{N_H}\theta\right)
$$

$$
r_{s,V} = \big[(1 - Q) R_V^{\ast} + Q R_H^{\ast}\big] \exp\!\left(-h\cos^{N_V}\theta\right)
$$

## 4. Slant-Path $\tau\text{-}\omega$ Emission (`model.py: tb_hv`)

With single effective temperature $T$ (`temp`) and one-way transmissivity $\gamma = e^{-\tau}$ (where $\tau$ already includes $\sec\theta$):

$$
T_{B,p} = T(1 - r_{s,p})\gamma + T(1 - \omega)(1 - \gamma) + T(1 - \omega)(1 - \gamma) r_{s,p} \gamma, \quad p \in \{H, V\}
$$

The terms are attenuated soil emission, direct upward canopy emission, and soil-reflected canopy emission.

![SMAP L-band tau-omega radiative transfer geometry](img/tau_omega_geometry.jpg)

## Analytical Derivatives (`derivative=True`, `jacobian=True`)

- `mironov(..., derivative=True)` returns `(eps, deps)` (`d(eps)/d(sm)` on the active branch).
- `fresnel(..., derivative=True)` returns `(rv, rh, drv, drh)` (`d(r)/d(eps)`).
- `tb_hv(..., jacobian=True)` returns `(tbh, tbv, dtbh_dsm, dtbv_dsm, dtbh_dtau, dtbv_dtau)`.

Keep `jacobian=False` for forward runs/EnKF; enable `jacobian=True` for inversion, EKF/variational operators, or autodiff checks.

## Unit Conventions

| Argument | Units / Range | Notes |
| --- | --- | --- |
| `sm` | `m³/m³` | Volumetric soil moisture |
| `tau` | nepers (slant) | Includes `sec(theta)` (use `nadir_to_slant_tau()`) |
| `temp` | `K` | Effective soil/canopy temperature |
| `omega` | `[0, 1)` | Single-scattering albedo |
| `h` | `>= 0` | Surface roughness |
| `clay_fraction` | `[0, 1]` | Fraction, **not `%`** (`ValueError` outside `[0, 1]`) |
| `angle_deg` | degrees | `tb_hv` takes degrees; `fresnel` takes radians |
| `q` | dimensionless | `None` -> `0.1771 * h`; `0.0` for SCA |

"""Real-data SMAP v6 regression suite (NumPy-only; no netCDF4 or SciPy required).

Uses ``tests/data/smap_v6_sample.npz`` (600 real AM/PM cells from ``SPL3SMP_E`` v006,
2019-08-01) to test forward SCA-V/DCA physics, inverse R-DCA agreement, bound handling,
physics mutations, and input-unit guards.

Run standalone or with pytest:
    python tests/test_smap_real.py
    pytest tests/test_smap_real.py
"""
from pathlib import Path
import sys

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "smap_rdca").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smap_rdca import (  # noqa: E402
    FLAG_INVALID,
    FLAG_NOT_CONVERGED,
    FLAG_SM_HIGH,
    FLAG_SM_LOW,
    FLAG_TAU_ZERO,
    LAMBDA,
    mironov,
    nadir_to_slant_tau,
    retrieve,
    slant_to_nadir_tau,
    tb_hv,
)
from smap_rdca.retrieval import _cost  # noqa: E402
from smap_rdca.smap_io import porosity  # noqa: E402

FIXTURE_PATH = Path(__file__).resolve().parent / "data" / "smap_v6_sample.npz"


def _load_fixture():
    with np.load(FIXTURE_PATH) as z:
        return {k: z[k] for k in z.files}


def _slice(d, mask):
    return {k: v[mask] for k, v in d.items() if isinstance(v, np.ndarray) and v.shape == mask.shape}


def test_smap_real_forward_scav():
    """Verify forward model with q=0.0 matches SMAP SCA-V on real recommended interior cells."""
    d = _load_fixture()
    phi = porosity(d["bulk_density"])
    ok = (
        (~d["is_bound_sample"])
        & np.isin(d["retrieval_qual_flag_scav"], [0, 8])
        & (d["soil_moisture_scav"] > 0.021)
        & (d["soil_moisture_scav"] < phi - 0.005)
    )
    assert ok.sum() >= 200
    s = _slice(d, ok)
    _, tv = tb_hv(
        s["soil_moisture_scav"], s["vegetation_opacity_scav"], s["surface_temperature"],
        s["albedo_scav"], s["roughness_coefficient_scav"], s["clay_fraction"],
        s["boresight_incidence"], q=0.0,
    )
    dtbv = np.abs(tv - s["tb_v_corrected"])
    med = float(np.median(dtbv))
    p99 = float(np.percentile(dtbv, 99))
    print(f"[real 01] SCA-V forward (n={ok.sum()}): median |dTBv|={med:.5f} K, p99={p99:.5f} K")
    assert med < 0.01 and p99 < 0.05


def test_smap_real_forward_dca():
    """Verify forward model with SMAP DCA (sm, tau) stays close to observed TB_H and TB_V."""
    d = _load_fixture()
    s = _slice(d, ~d["is_bound_sample"])
    th, tv = tb_hv(
        s["soil_moisture_dca"], s["vegetation_opacity_dca"], s["surface_temperature"],
        s["albedo_dca"], s["roughness_coefficient_dca"], s["clay_fraction"],
        s["boresight_incidence"],
    )
    dh = th - s["tb_h_corrected"]
    dv = tv - s["tb_v_corrected"]
    rmse_h, bias_h = float(np.sqrt(np.mean(dh ** 2))), float(np.mean(dh))
    rmse_v, bias_v = float(np.sqrt(np.mean(dv ** 2))), float(np.mean(dv))
    print(f"[real 02] DCA forward (n={s['soil_moisture_dca'].size}): "
          f"H RMSE={rmse_h:.3f} K (bias={bias_h:+.3f}), V RMSE={rmse_v:.3f} K (bias={bias_v:+.3f})")
    assert rmse_h < 2.0 and rmse_v < 2.0
    assert abs(bias_h) < 0.5 and abs(bias_v) < 0.5


def test_smap_real_inverse_dca():
    """Verify R-DCA retrieval matches SMAP DCA (sm, tau) across AM, PM, and combined cells."""
    d = _load_fixture()
    masks = {
        "AM": (~d["is_bound_sample"]) & (~d["is_pm"]),
        "PM": (~d["is_bound_sample"]) & d["is_pm"],
        "ALL": ~d["is_bound_sample"],
    }
    for label, m in masks.items():
        s = _slice(d, m)
        sm_max = porosity(s["bulk_density"])
        r = retrieve(
            s["tb_h_corrected"], s["tb_v_corrected"], s["surface_temperature"],
            s["albedo_dca"], s["roughness_coefficient_dca"], s["clay_fraction"],
            s["boresight_incidence"], s["vegetation_opacity_scav"], sm_max=sm_max,
        )
        assert np.all((r["flag"] & (FLAG_NOT_CONVERGED | FLAG_INVALID)) == 0)
        sm_rmse = float(np.sqrt(np.mean((r["sm"] - s["soil_moisture_dca"]) ** 2)))
        tau_rmse = float(np.sqrt(np.mean((r["tau"] - s["vegetation_opacity_dca"]) ** 2)))

        th_smap, tv_smap = tb_hv(
            s["soil_moisture_dca"], s["vegetation_opacity_dca"], s["surface_temperature"],
            s["albedo_dca"], s["roughness_coefficient_dca"], s["clay_fraction"],
            s["boresight_incidence"],
        )
        smap_cost = _cost(
            th_smap, tv_smap, s["tb_h_corrected"], s["tb_v_corrected"],
            s["vegetation_opacity_dca"], s["vegetation_opacity_scav"], LAMBDA,
        )
        max_cost_gap = float(np.max(r["cost"] - smap_cost))
        print(f"[real 03] Inverse {label} (n={m.sum()}): sm RMSE={sm_rmse:.2e}, "
              f"tau RMSE={tau_rmse:.2e}, max(cost-smap)={max_cost_gap:.2e}")
        assert sm_rmse < 5e-4 and tau_rmse < 2e-3
        assert np.all(r["cost"] <= smap_cost + 1e-2)


def test_smap_real_bounds_and_mutations():
    """Verify real bound-clamped SMAP cells converge within bounds and physics mutations fail."""
    d = _load_fixture()

    # Bound-clamped real cells
    sb = _slice(d, d["is_bound_sample"])
    sm_max_b = porosity(sb["bulk_density"])
    rb = retrieve(
        sb["tb_h_corrected"], sb["tb_v_corrected"], sb["surface_temperature"],
        sb["albedo_dca"], sb["roughness_coefficient_dca"], sb["clay_fraction"],
        sb["boresight_incidence"], sb["vegetation_opacity_scav"], sm_max=sm_max_b,
    )
    assert np.all((rb["flag"] & (FLAG_NOT_CONVERGED | FLAG_INVALID)) == 0)
    assert np.all((rb["sm"] >= 0.02 - 1e-12) & (rb["sm"] <= sm_max_b + 1e-12))
    assert np.all((rb["tau"] >= -1e-12) & (rb["tau"] <= 5.0 + 1e-12))
    bound_hits = int(((rb["flag"] & (FLAG_SM_LOW | FLAG_SM_HIGH | FLAG_TAU_ZERO)) != 0).sum())
    assert bound_hits > 0

    # Physics mutations on interior cells must degrade SM RMSE by > 10x
    si = _slice(d, ~d["is_bound_sample"])
    sm_max_i = porosity(si["bulk_density"])
    base = retrieve(
        si["tb_h_corrected"], si["tb_v_corrected"], si["surface_temperature"],
        si["albedo_dca"], si["roughness_coefficient_dca"], si["clay_fraction"],
        si["boresight_incidence"], si["vegetation_opacity_scav"], sm_max=sm_max_i,
    )
    base_rmse = float(np.sqrt(np.mean((base["sm"] - si["soil_moisture_dca"]) ** 2)))
    for label, mut in (("q=0", dict(q=0.0)), ("nr=(0,0)", dict(nr=(0, 0))), ("lam=10", dict(lam=10.0))):
        rm = retrieve(
            si["tb_h_corrected"], si["tb_v_corrected"], si["surface_temperature"],
            si["albedo_dca"], si["roughness_coefficient_dca"], si["clay_fraction"],
            si["boresight_incidence"], si["vegetation_opacity_scav"], sm_max=sm_max_i, **mut,
        )
        m_rmse = float(np.sqrt(np.mean((rm["sm"] - si["soil_moisture_dca"]) ** 2)))
        assert m_rmse > 10.0 * base_rmse, f"{label} RMSE {m_rmse:.2e} vs base {base_rmse:.2e}"
    print(f"[real 04] Bound cells (n={sb['is_pm'].size}, hits={bound_hits}) & mutations: PASS")


def test_input_unit_guards_and_tau_helpers():
    """Verify clay_fraction [0, 1] ValueError guards, NaN passthrough, and tau conversion helpers."""
    for call in (
        lambda: mironov(0.2, 20.0),
        lambda: mironov(0.2, -0.1),
        lambda: tb_hv(0.2, 0.1, 295.0, 0.05, 0.13, 20.0, 40.0),
    ):
        raised = False
        try:
            call()
        except ValueError:
            raised = True
        assert raised

    # NaN clay passes through mironov/tb_hv as NaN without raising; retrieve flags invalid clay as 64.
    eps_nan = mironov(0.2, np.nan)
    th_nan, tv_nan = tb_hv(0.2, 0.1, 295.0, 0.05, 0.13, np.nan, 40.0)
    assert np.isnan(eps_nan) and np.isnan(th_nan) and np.isnan(tv_nan)
    bad = retrieve(220.0, 245.0, 295.0, 0.05, 0.13, 20.0, 40.0, 0.1)
    assert bad["flag"][0] == FLAG_INVALID and np.isnan(bad["sm"][0])

    # Slant <-> nadir tau round-trip and angle validation
    tau_n = np.array([0.0, 0.15, 0.8])
    ang = np.array([0.0, 40.0, 55.0])
    tau_s = nadir_to_slant_tau(tau_n, ang)
    assert np.allclose(tau_s, tau_n / np.cos(np.deg2rad(ang)), rtol=0, atol=1e-14)
    assert np.allclose(slant_to_nadir_tau(tau_s, ang), tau_n, rtol=0, atol=1e-14)

    for bad_ang in (-1.0, 90.0, 95.0):
        for fn in (nadir_to_slant_tau, slant_to_nadir_tau):
            raised = False
            try:
                fn(0.2, bad_ang)
            except ValueError:
                raised = True
            assert raised
    print("[real 05] Input unit guards and slant/nadir tau helpers: PASS")


def main():
    test_smap_real_forward_scav()
    test_smap_real_forward_dca()
    test_smap_real_inverse_dca()
    test_smap_real_bounds_and_mutations()
    test_input_unit_guards_and_tau_helpers()
    print("ALL REAL SMAP TESTS PASSED")


if __name__ == "__main__":
    main()

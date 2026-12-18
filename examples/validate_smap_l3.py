"""Validate ``smap_rdca`` forward and inverse agreement against a SMAP SPL3SMP_E file.

Usage:
    python examples/validate_smap_l3.py /path/to/SMAP_L3_SM_P_E_YYYYMMDD_R19240_001.h5
    python examples/validate_smap_l3.py /path/to/file.h5 --pass AM --max-cells 10000
"""
import argparse
import numpy as np

from smap_rdca import FLAG_NOT_CONVERGED, retrieve, tb_hv
from smap_rdca.retrieval import FLAG_INVALID, FLAG_SM_HIGH, FLAG_SM_LOW, FLAG_TAU_MAX, FLAG_TAU_ZERO
from smap_rdca.smap_io import INT_FILL, porosity, read_pass


def _metrics(pred, ref):
    diff = pred - ref
    return float(np.sqrt(np.mean(diff ** 2))), float(np.mean(diff)), float(np.max(np.abs(diff)))


def validate_pass(path, pass_name, max_cells=None, seed=0):
    d = read_pass(path, pass_name)
    phi = porosity(d["bulk_density"])

    # Recommended-quality DCA cells with finite inputs and stored outputs.
    rec = (
        np.isin(d["retrieval_qual_flag_dca"], [0, 8])
        & (d["retrieval_qual_flag_dca"] != INT_FILL)
        & np.isfinite(d["tb_h_corrected"])
        & np.isfinite(d["tb_v_corrected"])
        & np.isfinite(d["surface_temperature"])
        & np.isfinite(d["albedo_dca"])
        & np.isfinite(d["roughness_coefficient_dca"])
        & np.isfinite(d["clay_fraction"])
        & np.isfinite(d["boresight_incidence"])
        & np.isfinite(d["vegetation_opacity_scav"])
        & np.isfinite(d["soil_moisture_dca"])
        & np.isfinite(d["vegetation_opacity_dca"])
        & np.isfinite(phi)
    )
    idx = np.flatnonzero(rec)
    if max_cells is not None and idx.size > max_cells:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=max_cells, replace=False))

    s = {k: v.ravel()[idx] for k, v in d.items()}
    sm_max = phi.ravel()[idx]

    # 1. Forward check: SMAP DCA (sm, tau) -> TB_H, TB_V vs observed
    th_dca, tv_dca = tb_hv(
        s["soil_moisture_dca"], s["vegetation_opacity_dca"], s["surface_temperature"],
        s["albedo_dca"], s["roughness_coefficient_dca"], s["clay_fraction"], s["boresight_incidence"],
    )
    th_rmse, th_bias, _ = _metrics(th_dca, s["tb_h_corrected"])
    tv_rmse, tv_bias, _ = _metrics(tv_dca, s["tb_v_corrected"])

    # 2. Forward check: SMAP SCA-V (q=0.0) -> |TB_V - obs|
    scav_ok = (
        np.isin(s["retrieval_qual_flag_scav"], [0, 8])
        & np.isfinite(s["soil_moisture_scav"])
        & np.isfinite(s["albedo_scav"])
        & np.isfinite(s["roughness_coefficient_scav"])
        & (s["soil_moisture_scav"] > 0.021)
        & (s["soil_moisture_scav"] < sm_max - 0.005)
    )
    _, tv_scav = tb_hv(
        s["soil_moisture_scav"][scav_ok], s["vegetation_opacity_scav"][scav_ok],
        s["surface_temperature"][scav_ok], s["albedo_scav"][scav_ok],
        s["roughness_coefficient_scav"][scav_ok], s["clay_fraction"][scav_ok],
        s["boresight_incidence"][scav_ok], q=0.0,
    )
    dtbv_scav = np.abs(tv_scav - s["tb_v_corrected"][scav_ok])

    # 3. Inverse check: observed TB -> retrieved (sm, tau) vs SMAP DCA
    res = retrieve(
        s["tb_h_corrected"], s["tb_v_corrected"], s["surface_temperature"],
        s["albedo_dca"], s["roughness_coefficient_dca"], s["clay_fraction"],
        s["boresight_incidence"], s["vegetation_opacity_scav"], sm_max=sm_max,
    )
    conv = (res["flag"] & (FLAG_NOT_CONVERGED | FLAG_INVALID)) == 0
    sm_rmse, sm_bias, sm_max_err = _metrics(res["sm"][conv], s["soil_moisture_dca"][conv])
    tau_rmse, tau_bias, tau_max_err = _metrics(res["tau"][conv], s["vegetation_opacity_dca"][conv])

    print(f"=== Pass {pass_name} (cells={idx.size}, converged={conv.sum()}/{idx.size} = {100*conv.mean():.2f}%) ===")
    print(
        "  Flags: interior={}, sm_low={}, sm_high={}, tau_zero={}, tau_max={}, not_conv={}, invalid={}".format(
            int((res["flag"] == 0).sum()),
            int(((res["flag"] & FLAG_SM_LOW) != 0).sum()),
            int(((res["flag"] & FLAG_SM_HIGH) != 0).sum()),
            int(((res["flag"] & FLAG_TAU_ZERO) != 0).sum()),
            int(((res["flag"] & FLAG_TAU_MAX) != 0).sum()),
            int(((res["flag"] & FLAG_NOT_CONVERGED) != 0).sum()),
            int(((res["flag"] & FLAG_INVALID) != 0).sum()),
        )
    )
    print(f"  SCA-V forward |dTB_V| (n={scav_ok.sum()}): median={np.median(dtbv_scav):.4f} K, p99={np.percentile(dtbv_scav, 99):.4f} K")
    print(f"  DCA forward TB: H RMSE={th_rmse:.3f} K (bias={th_bias:+.3f} K), V RMSE={tv_rmse:.3f} K (bias={tv_bias:+.3f} K)")
    print(f"  R-DCA inverse SM : RMSE={sm_rmse:.2e}, bias={sm_bias:+.2e}, max|diff|={sm_max_err:.2e} m3/m3")
    print(f"  R-DCA inverse tau: RMSE={tau_rmse:.2e}, bias={tau_bias:+.2e}, max|diff|={tau_max_err:.2e} nepers")


def main():
    parser = argparse.ArgumentParser(description="Validate smap_rdca against a SMAP SPL3SMP_E HDF5 file")
    parser.add_argument("smap_file", help="Path to SMAP_L3_SM_P_E_*.h5")
    parser.add_argument("--pass", dest="pass_sel", choices=("AM", "PM", "both"), default="both")
    parser.add_argument("--max-cells", type=int, default=None, help="Optional max recommended cells per pass")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed when subsampling with --max-cells")
    args = parser.parse_args()

    passes = ("AM", "PM") if args.pass_sel == "both" else (args.pass_sel,)
    for p in passes:
        validate_pass(args.smap_file, p, max_cells=args.max_cells, seed=args.seed)


if __name__ == "__main__":
    main()

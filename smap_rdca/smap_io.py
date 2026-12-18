"""Read SMAP L3 enhanced passive soil moisture files (SPL3SMP_E, 9 km EASE-2) and sample cells.

Each daily file has an AM (descending, ~6 am) and a PM (ascending, ~6 pm) group;
PM variable names end in ``_pm``. Float fill -9999 becomes NaN; integer flags
keep their raw values (fill 65534, the _FillValue of the v006 flag fields).
"""
import re
from pathlib import Path

import numpy as np

INT_FILL = 65534          # _FillValue of retrieval_qual_flag_*, surface_flag (checked in v006 files)
GROUPS = {"AM": ("Soil_Moisture_Retrieval_Data_AM", ""), "PM": ("Soil_Moisture_Retrieval_Data_PM", "_pm")}

# Inputs of the R-DCA retrieval and the SMAP outputs used to check it.
RDCA_FIELDS = ["tb_h_corrected", "tb_v_corrected", "surface_temperature", "albedo_dca",
               "roughness_coefficient_dca", "clay_fraction", "boresight_incidence",
               "vegetation_opacity_scav", "soil_moisture_dca", "vegetation_opacity_dca",
               "retrieval_qual_flag_dca"]
# Useful for stratifying results.
EXTRA_FIELDS = ["bulk_density", "vegetation_water_content", "freeze_thaw_fraction", "surface_flag", "latitude", "longitude",
                "soil_moisture_scav", "albedo_scav", "roughness_coefficient_scav", "retrieval_qual_flag_scav",
                "tb_qual_flag_h", "tb_qual_flag_v", "vegetation_opacity_scah", "soil_moisture_scah", "albedo_scah",
                "roughness_coefficient_scah", "retrieval_qual_flag_scah"]
INT_FIELDS = {"retrieval_qual_flag_dca", "retrieval_qual_flag_scav", "retrieval_qual_flag_scah", "surface_flag", "tb_qual_flag_h",
              "tb_qual_flag_v", "retrieval_qual_flag"}


def file_date(path):
    """Date string YYYYMMDD from a SMAP file name."""
    m = re.search(r"_(\d{8})_", Path(path).name)
    return m.group(1) if m else ""


def read_pass(path, pass_, fields=RDCA_FIELDS + EXTRA_FIELDS):
    """Read 2-D fields of one pass ('AM' or 'PM'). Floats: -9999 -> NaN. Ints: raw (int64)."""
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError("netCDF4 is required to read SMAP files; install with: pip install 'smap-rdca[io]'") from exc

    group, suffix = GROUPS[pass_]
    out = {}
    with netCDF4.Dataset(path) as ds:
        g = ds.groups[group]
        for f in fields:
            v = g.variables[f + suffix]
            v.set_auto_maskandscale(False)
            x = v[:]
            if f in INT_FIELDS:
                out[f] = np.asarray(x, dtype=np.int64)
            else:
                x = np.asarray(x, dtype=np.float64)
                x[x == -9999.0] = np.nan
                out[f] = x
    return out


def sample_cells(path, pass_, n, rng, fields=RDCA_FIELDS + EXTRA_FIELDS, require=RDCA_FIELDS[:-1]):
    """Draw up to ``n`` random cells of one pass where all ``require`` fields are finite.

    Returns a dict of 1-D arrays (one entry per cell) plus 'row', 'col', 'date', 'pass'.
    """
    d = read_pass(path, pass_, fields)
    ok = np.ones(d[fields[0]].shape, dtype=bool)
    for f in require:
        ok &= np.isfinite(d[f]) if f not in INT_FIELDS else (d[f] != INT_FILL)
        # old: (d[f] != 65535)   (wrong fill value; v006 uses 65534)
    rows, cols = np.nonzero(ok)
    if rows.size == 0:
        return None
    pick = rng.choice(rows.size, size=min(n, rows.size), replace=False)
    r, c = rows[pick], cols[pick]
    s = {f: d[f][r, c] for f in fields}
    s["row"], s["col"] = r, c
    s["date"] = np.full(r.size, file_date(path))
    s["pass"] = np.full(r.size, pass_)
    return s


def porosity(bulk_density):
    """Soil porosity 1 - bulk_density / 2.65. SMAP's DCA soil moisture never exceeds it (checked on
    1.5 million cells of 2025-06-02, AM and PM), so it is SMAP's upper bound."""
    return 1.0 - np.asarray(bulk_density, dtype=np.float64) / 2.65


def concat(samples):
    """Join sample dicts (skipping None). Returns {} if there is nothing to join."""
    samples = [s for s in samples if s is not None]
    if not samples:
        return {}
    return {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}

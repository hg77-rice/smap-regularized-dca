"""Standalone SMAP R-DCA radiative transfer model and retrieval (port of the developers' MATLAB code).

Modules
-------
dielectric  Mironov (2009) permittivity (``soil_fun_mironov.m``), vectorized, with derivative.
model       tau-omega H/V brightness temperature (``model_function.m``, ``reflcoeff.m``), with Jacobian.
retrieval   regularized DCA retrieval of soil moisture and slant VOD (vectorized; scipy reference).
smap_io     read SMAP L3 enhanced (SPL3SMP_E) files and draw random cell samples.
"""
from .dielectric import FREQ_GHZ, mironov
from .model import NR, Q_PER_H, fresnel, nadir_to_slant_tau, slant_to_nadir_tau, tb_hv
from .retrieval import (FLAG_INVALID, FLAG_NOT_CONVERGED, FLAG_SM_HIGH, FLAG_SM_LOW, FLAG_TAU_MAX,
                        FLAG_TAU_ZERO, LAMBDA, SM_BOUNDS, STALL_TOL, TAU_MAX, retrieve, retrieve_scipy)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FREQ_GHZ",
    "mironov",
    "NR",
    "Q_PER_H",
    "fresnel",
    "nadir_to_slant_tau",
    "slant_to_nadir_tau",
    "tb_hv",
    "LAMBDA",
    "SM_BOUNDS",
    "TAU_MAX",
    "STALL_TOL",
    "FLAG_SM_LOW",
    "FLAG_SM_HIGH",
    "FLAG_TAU_ZERO",
    "FLAG_TAU_MAX",
    "FLAG_NOT_CONVERGED",
    "FLAG_INVALID",
    "retrieve",
    "retrieve_scipy",
]

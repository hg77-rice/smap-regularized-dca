"""Standalone SMAP R-DCA radiative transfer model and retrieval (port of the developers' MATLAB code).

Modules
-------
dielectric  Mironov (2009) permittivity (``soil_fun_mironov.m``), vectorized, with derivative.
model       tau-omega H/V brightness temperature (``model_function.m``, ``reflcoeff.m``), with Jacobian.
retrieval   regularized DCA retrieval of soil moisture and slant VOD (vectorized; scipy reference).
smap_io     read SMAP L3 enhanced (SPL3SMP_E) files and draw random cell samples.
"""
from .dielectric import FREQ_GHZ, mironov
from .model import NR, Q_PER_H, fresnel, tb_hv
from .retrieval import LAMBDA, SM_BOUNDS, TAU_MAX, retrieve, retrieve_scipy

__all__ = ["FREQ_GHZ", "mironov", "NR", "Q_PER_H", "fresnel", "tb_hv", "LAMBDA", "SM_BOUNDS", "TAU_MAX",
           "retrieve", "retrieve_scipy"]

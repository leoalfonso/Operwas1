"""Operwas: optional, vectorized screening-level intermittent WWPS costing.

The new model separates the PEAK collection inflow, the MEAN annual inflow,
and actual pump-on discharge. It preserves the historical Bester-derived
cost equations and maintenance expression for a controlled comparison.

Not an engineer-certified design: no additional wet-well CAPEX, storage,
standby pump redundancy, equipment renewal, tariffs escalation, or modernized
cost-price calibration. Zero-pressure candidate links, if supplied, remain
charged according to the old indicative station/transfer expression and are
NOT proof of a physically appropriate pumping location.

This module intentionally has no pandas dependency for use in optimization.
"""
from __future__ import annotations
import numpy as np
from src.modules import config
import src.user_inputs as usin
from src.utils import pumping_hydraulics_costs_computations as hyd


def costs_for_pump_links(
    q_peak_m3s: np.ndarray,
    q_mean_m3s: np.ndarray,
    length_pressure_m: np.ndarray,
    length_gravity_m: np.ndarray,
    height_geometric_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return station + link CAPEX [ILS], annual energy+legacy-maintenance [ILS/yr].

    All arrays refer to WWPS only; dimensions must match. q_peak >= q_mean.
    All dimensions are SI except the diameter from the historical API (mm).
    """
    q_peak = np.asarray(q_peak_m3s,dtype=float)
    q_mean = np.asarray(q_mean_m3s,dtype=float)
    lp = np.asarray(length_pressure_m,dtype=float)
    lg = np.asarray(length_gravity_m,dtype=float)
    h = np.asarray(height_geometric_m,dtype=float)
    if q_peak.ndim != 1 or any(x.shape != q_peak.shape for x in (q_mean,lp,lg,h)):
        raise ValueError('Pumping cost arrays must be one-dimensional with the same shape')
    if any(not np.isfinite(x).all() for x in (q_peak,q_mean,lp,lg,h)):
        raise ValueError('Invalid NaN/infinity in pumping cost arrays')
    if (q_peak<=0).any() or (q_mean<0).any() or (q_mean>q_peak).any():
        raise ValueError('WWPS flows must satisfy 0 <= average <= positive peak')
    if (lp<0).any() or (lg<0).any() or (h<0).any():
        raise ValueError('Pumping lengths and geometric head cannot be negative')
    pressure = lp>0
    policy=getattr(config,'PUMPING_ZERO_PRESSURE_POLICY','indicative')
    if np.any(~pressure) and policy=='reject':
        raise ValueError('WWPS has no pressurized transfer; check gravity-only link feasibility')
    if policy not in ('indicative','reject'):
        raise ValueError('Unknown PUMPING_ZERO_PRESSURE_POLICY')
    floor_p = float(getattr(config,'PUMPING_MIN_PRESSURE_DIAMETER_MM',100.0))
    floor_g = float(getattr(config,'PUMPING_MIN_GRAVITY_DIAMETER_MM',200.0))
    vmin = float(getattr(config,'PUMPING_MIN_PRESSURE_VELOCITY_M_S',0.6))
    if min(floor_p,floor_g,vmin)<=0:
        raise ValueError('Minimum diameters and velocity must be positive')

    diameter_bresse = np.asarray(hyd.calc_diameter(q_peak),dtype=float)
    diam_p = np.where(pressure,np.maximum(diameter_bresse,floor_p),diameter_bresse)
    diam_g = np.where(lg>0,np.maximum(diameter_bresse,floor_g),diameter_bresse)
    q_cleaning = vmin*(np.pi/4.0)*(diam_p/1e3)**2
    q_on = np.where(pressure,np.maximum(q_peak,q_cleaning),q_peak)
    # Annual energy depends on the mean throughput, not on continuous operation
    # at design peak flow. Pump hydraulic power uses the PUMP-ON discharge.
    energy = np.zeros_like(q_peak)
    if np.any(pressure):
        power = hyd.calc_pump_power(q_on[pressure],lp[pressure],h[pressure],diam_p[pressure])
        duty = q_mean[pressure]/q_on[pressure]
        energy[pressure] = (
            power*24.0*365.25*duty*float(usin.price_average_kwh)
        )
    station = np.asarray(hyd.calc_wwps_construction_cost(q_on),dtype=float)
    force_main = np.asarray(hyd.calc_pipeline_cost_pump(lp,diam_p),dtype=float)
    gravity_main = np.asarray(hyd.calc_pipeline_cost_grav(lg,diam_g),dtype=float)
    annual_maintenance = np.asarray(hyd.calc_maintenance_cost_year(energy,station),dtype=float)
    capex = station + force_main + gravity_main
    annual_opex = energy + annual_maintenance
    if not np.isfinite(capex).all() or not np.isfinite(annual_opex).all():
        raise ValueError('Non-finite pumping-cost result')
    if (capex<0).any() or (annual_opex<0).any():
        raise ValueError('Negative pumping-cost result')
    return capex, annual_opex

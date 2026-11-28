"""Operwas optional intermittent WWPS cost model with explicit economics.

For planning-level cost estimation only. Uses the *same* hydraulic/physical
sizing and historic Bester-derived capital cost curves as intermittent_v1.
Separates energy (mean annual volume) from non-energy routine maintenance and
an explicitly discounted, one-time proxy for equipment renewal.

No additional wet-well CAPEX is included to avoid potential double-counting.
Historical coefficients/prices are not calibrated to site-specific prices.
A WWPS with zero pressure-pipe length is not a verified pump installation; see
PUMPING_ZERO_PRESSURE_POLICY. No pump redundancy or wet-well sizing is priced.
"""
from __future__ import annotations

import numpy as np
from src.modules import config
import src.user_inputs as usin
from src.utils import pumping_hydraulics_costs_computations as hyd


def _fraction(name: str, max_value: float | None = None) -> float:
    value = float(getattr(config, name))
    if not np.isfinite(value) or value < 0 or (max_value is not None and value > max_value):
        raise ValueError(f"{name} must be finite and in [0, {max_value or 'infinity'}]")
    return value


def costs_for_pump_links_v2(
    q_peak_m3s: np.ndarray,
    q_mean_m3s: np.ndarray,
    length_pressure_m: np.ndarray,
    length_gravity_m: np.ndarray,
    height_geometric_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (CAPEX, annual energy+nonenergy O&M, PV equipment renewal) in ILS.

    Inputs are 1-D WWPS-only vectors; flows in m3/s, lengths/heads in m.
    The calling function discounts annual O&M using the existing Operwas PV
    factor. This function separately discounts only the one-time replacement.
    """
    qp = np.asarray(q_peak_m3s, dtype=float)
    qm = np.asarray(q_mean_m3s, dtype=float)
    lp = np.asarray(length_pressure_m, dtype=float)
    lg = np.asarray(length_gravity_m, dtype=float)
    hg = np.asarray(height_geometric_m, dtype=float)
    if qp.ndim != 1 or any(a.shape != qp.shape for a in (qm,lp,lg,hg)):
        raise ValueError("Pumping cost inputs must be one-dimensional arrays of equal length")
    if not all(np.isfinite(a).all() for a in (qp,qm,lp,lg,hg)):
        raise ValueError("Pumping cost inputs contain NaN or infinity")
    if (qp<=0).any() or (qm<0).any() or (qm>qp).any():
        raise ValueError("Flows must satisfy peak>0 and 0<=mean<=peak")
    if (lp<0).any() or (lg<0).any() or (hg<0).any():
        raise ValueError("Negative pipeline length or geometric head")
    pressure = lp>0
    policy = str(getattr(config,'PUMPING_ZERO_PRESSURE_POLICY','indicative'))
    if policy not in ('indicative','reject'):
        raise ValueError("Invalid PUMPING_ZERO_PRESSURE_POLICY")
    if (~pressure).any() and policy=='reject':
        raise ValueError("Selected WWPS has no pressurized transfer; investigate gravity-only link")

    floor_p = _fraction('PUMPING_MIN_PRESSURE_DIAMETER_MM')
    floor_g = _fraction('PUMPING_MIN_GRAVITY_DIAMETER_MM')
    vmin = _fraction('PUMPING_MIN_PRESSURE_VELOCITY_M_S')
    if min(floor_p, floor_g, vmin) <= 0:
        raise ValueError("Diameter floors and minimum velocity must be strictly positive")
    station_factor = _fraction('PUMPING_V2_STATION_CAPEX_FACTOR')
    pressure_factor = _fraction('PUMPING_V2_PRESSURE_PIPE_CAPEX_FACTOR')
    gravity_factor = _fraction('PUMPING_V2_GRAVITY_PIPE_CAPEX_FACTOR')
    maintenance_ratio = _fraction('PUMPING_V2_MAINTENANCE_RATE_STATION_CAPEX')
    replacement_fraction = _fraction('PUMPING_V2_REPLACEMENT_FRACTION_STATION_CAPEX')
    replacement_year = int(getattr(config,'PUMPING_V2_REPLACEMENT_YEAR'))
    years = int(usin.no_of_years)
    discount = float(usin.discount_rate)
    if not (np.isfinite(discount) and discount >= 0 and years >= 1):
        raise ValueError("Invalid discount rate or model horizon")
    if replacement_fraction>0 and not (1 <= replacement_year <= years):
        raise ValueError("PUMPING_V2_REPLACEMENT_YEAR must be within project horizon")

    diam_bresse = np.asarray(hyd.calc_diameter(qp), dtype=float)
    diam_p = np.where(pressure, np.maximum(diam_bresse,floor_p), diam_bresse)
    diam_g = np.where(lg>0, np.maximum(diam_bresse,floor_g), diam_bresse)
    q_min_velocity = vmin * (np.pi/4.0)*(diam_p/1000.0)**2
    q_on = np.where(pressure,np.maximum(qp,q_min_velocity), qp)

    annual_energy = np.zeros_like(qp)
    if pressure.any():
        power_kw = np.asarray(hyd.calc_pump_power(
            q_on[pressure], lp[pressure], hg[pressure], diam_p[pressure]
        ), dtype=float)
        operating_fraction = qm[pressure]/q_on[pressure]
        annual_energy[pressure] = (power_kw * 24 * 365.25 * operating_fraction
                                   * float(usin.price_average_kwh))

    station_capex = np.asarray(hyd.calc_wwps_construction_cost(q_on),dtype=float)*station_factor
    pressure_capex = np.asarray(hyd.calc_pipeline_cost_pump(lp,diam_p),dtype=float)*pressure_factor
    gravity_capex = np.asarray(hyd.calc_pipeline_cost_grav(lg,diam_g),dtype=float)*gravity_factor
    capex = station_capex + pressure_capex + gravity_capex
    routine_annual = station_capex * maintenance_ratio
    annual_opex = annual_energy + routine_annual
    renewal_pv = (replacement_fraction * station_capex /
                  ((1.0 + discount)**replacement_year) if replacement_fraction>0
                  else np.zeros_like(capex))
    if not all(np.isfinite(v).all() and (v>=0).all() for v in (capex,annual_opex,renewal_pv)):
        raise ValueError("Pumping cost terms contain negative or non-finite values")
    return capex, annual_opex, renewal_pv

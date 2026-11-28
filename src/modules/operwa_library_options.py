"""Objective, benefit, and reporting utilities shared by Operwas planning options."""

import logging
from typing import Callable, Optional, List, Dict, Any

import numpy as np
import src.user_inputs as usin
from src.modules import config
from src.modules.config import JSON_TP_TRAINS_PATH

from src.utils.custom_typing import DataInterpolator, Scalar
from src.utils.node_types import NodeType
from src.utils.pumping_hydraulics_costs_computations import (calc_wwps_capex,
                                                             calc_wwps_opex_and_maint_year)
from src.utils.reuse_types import ReuseType

try:
    from src.modules.module_3_pipe_network_design.sewer_cost_lookup import SewerCostLookup
except ImportError:
    SewerCostLookup = None

_SEWER_COST_LOOKUP: Optional["SewerCostLookup"] = None
_SEWER_COST_LOOKUP_WARNING_EMITTED: bool = False

# Conditional import for Odur's module
if config.USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT:
    try:
        import src.modules.module_4_treatment_trains.operwa_TT_module as tt_module
        import src.modules.module_4_treatment_trains.TT_knowledgebase_model as tt_kb

    except ImportError as e:
        print(f"WARNING: Could not import Treatment Train modules: {e}. Refined costs will not be available.")
        config.USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT = False

logging.basicConfig()


# --- All helper functions (present_value, calculate_scale_factor, Alice's original cost funcs, etc.) ---
def present_value(dr, n, c_op_year: Scalar) -> Scalar:
    if c_op_year == 0: return 0.0
    if n == 0: return 0.0
    if dr == 0: return c_op_year * n
    return c_op_year * (1 - (1 + dr) ** (-n)) / dr


def calculate_scale_factor(Inv_1, Inv_2, Q1, Q2):
    if Inv_1 <= 0 or Inv_2 <= 0 or Q1 <= 0 or Q2 <= 0: return 0.7
    if Q1 == Q2: return 1.0 if Inv_1 == Inv_2 else 0.7
    if Inv_1 == Inv_2: return 0.7
    log_inv_ratio = np.log(Inv_2 / Inv_1)
    log_q_ratio = np.log(Q2 / Q1)
    if log_q_ratio == 0: return 0.7
    sc_factor = log_inv_ratio / log_q_ratio
    return 0.7 if sc_factor > 1 or sc_factor <= 0 else sc_factor


def _alice_original_wwtp_pv_costs_calc(flow_wwtp_values, known_flow_1, known_flow_2, known_inv_1, known_inv_2,
                                       known_oem_1_annual, known_oem_2_annual, discount_rate, n_years):
    if np.all(np.array(flow_wwtp_values) <= 0): return np.zeros_like(np.array(flow_wwtp_values))
    pv_oem_1 = present_value(discount_rate, n_years, known_oem_1_annual)
    pv_oem_2 = present_value(discount_rate, n_years, known_oem_2_annual)
    sc_oem = calculate_scale_factor(pv_oem_1, pv_oem_2, known_flow_1, known_flow_2)
    sc_inv = calculate_scale_factor(known_inv_1, known_inv_2, known_flow_1, known_flow_2)
    if known_flow_1 == 0: return np.zeros_like(np.array(flow_wwtp_values))
    oem_costs_pv = ((np.array(flow_wwtp_values) / known_flow_1) ** sc_oem) * pv_oem_1
    investment_costs = ((np.array(flow_wwtp_values) / known_flow_1) ** sc_inv) * known_inv_1
    return investment_costs + oem_costs_pv


def _calculate_alice_original_wwtp_treatment_costs_pv(flow_wwtp_peak_arr, types_reuse_arr):
    treatment_costs_pv = np.zeros_like(flow_wwtp_peak_arr, dtype=float)
    idx_agricultural = (types_reuse_arr == ReuseType.AGRICULTURAL)
    if np.any(idx_agricultural):
        treatment_costs_pv[idx_agricultural] = _alice_original_wwtp_pv_costs_calc(
            flow_wwtp_peak_arr[idx_agricultural], usin.known_flow_cas_1, usin.known_flow_cas_2,
            usin.known_inv_cost_cas_1, usin.known_inv_cost_cas_2, usin.known_oem_cost_cas_1,
            usin.known_oem_cost_cas_2, usin.discount_rate, usin.no_of_years)
    idx_mbr = (types_reuse_arr == ReuseType.URBAN) | (types_reuse_arr == ReuseType.NO_REUSE)
    if np.any(idx_mbr):
        treatment_costs_pv[idx_mbr] = _alice_original_wwtp_pv_costs_calc(
            flow_wwtp_peak_arr[idx_mbr], usin.known_flow_mbr_1, usin.known_flow_mbr_2,
            usin.known_inv_cost_mbr_1, usin.known_inv_cost_mbr_2, usin.known_oem_cost_mbr_1,
            usin.known_oem_cost_mbr_2, usin.discount_rate, usin.no_of_years)
    return treatment_costs_pv


def _calculate_alice_original_wwtp_land_costs_investment(land_cost_per_m2_arr, flow_wwtp_peak_arr, types_reuse_arr):
    land_costs_investment = np.zeros_like(flow_wwtp_peak_arr, dtype=float)
    idx_agricultural = (types_reuse_arr == ReuseType.AGRICULTURAL)
    if np.any(idx_agricultural):
        land_costs_investment[idx_agricultural] = usin.area_usage_cas * flow_wwtp_peak_arr[idx_agricultural] * \
                                                  land_cost_per_m2_arr[idx_agricultural]
    idx_mbr = (types_reuse_arr == ReuseType.URBAN) | (types_reuse_arr == ReuseType.NO_REUSE)
    if np.any(idx_mbr):
        land_costs_investment[idx_mbr] = usin.area_usage_mbr * flow_wwtp_peak_arr[idx_mbr] * land_cost_per_m2_arr[
            idx_mbr]
    return land_costs_investment


def _get_alice_original_tech_names(types_reuse_arr):
    tech_names = np.full(types_reuse_arr.shape, "N/A_Original", dtype=object)
    tech_names[types_reuse_arr == ReuseType.AGRICULTURAL] = "Alice_CAS_Agri"
    tech_names[types_reuse_arr == ReuseType.URBAN] = "Alice_MBR_Urban"
    tech_names[types_reuse_arr == ReuseType.NO_REUSE] = "Alice_MBR_NoReuse"
    return tech_names


def calculate_flow_based_on_population(pop_per_town_subcatchment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    water_consumption_per_person_arr = np.array(usin.water_consumption)
    water_consumption_total: np.ndarray = np.einsum("ij,i->j", pop_per_town_subcatchment,
                                                    water_consumption_per_person_arr)
    flow_to_be_treated: np.ndarray = water_consumption_total * (1 - usin.losses_infiltration)
    flow_to_be_treated_peak = flow_to_be_treated * usin.coef_peak
    return flow_to_be_treated, flow_to_be_treated_peak


def coverage_check(pop_served: float, total_reference_pop: float) -> float:
    if total_reference_pop == 0: return 0.0
    return pop_served / total_reference_pop


def calc_benefit_connections(pop_per_catchment: np.ndarray) -> np.ndarray:
    _fee_connection_per_hh = getattr(usin, 'fee_connection_centralized_hh', usin.fee_connection)
    _inhabit_per_household = getattr(usin, 'inhabit_per_household_centralized', usin.inhabit_per_household)
    if _inhabit_per_household == 0: return np.zeros_like(pop_per_catchment)
    fee_per_person = _fee_connection_per_hh / _inhabit_per_household
    return pop_per_catchment * fee_per_person


def calc_benefit_ww_yearly_fees(pop_per_town_per_subcatchment: np.ndarray) -> np.ndarray:
    water_consumtion_arr = np.array(usin.water_consumption)
    fee_sanitary_arr = np.array(usin.fee_sanitary)
    c_arr = water_consumtion_arr * fee_sanitary_arr * 365
    return np.einsum("ij,i->j", pop_per_town_per_subcatchment, c_arr)


def calculate_land_cost_wwps(land_cost_per_m2_all_nodes: np.ndarray) -> np.ndarray:
    return np.zeros(land_cost_per_m2_all_nodes.shape)


def calc_pipeline_reuse_inv_cost_factory(pipe_cost: list[float], hRan: list[float]) -> Callable[[float], float]:
    pipe_cost_arr = np.array(pipe_cost)
    hRan_arr = np.array(hRan)
    hRan_start_zero = np.append(np.array([0.0]), hRan_arr)
    hRan_diff = np.diff(hRan_start_zero)
    cost_for_full_segments = hRan_diff * pipe_cost_arr[:-1]
    cumulative_cost_at_segment_start = np.concatenate(([0.0], np.cumsum(cost_for_full_segments)))
    hRan_arr_end_inf = np.append(hRan_arr, [np.inf])

    def inner(pipe_length: float) -> float:
        if pipe_length <= 0: return 0.0
        for i, hran_upper_bound in enumerate(hRan_arr_end_inf):
            if pipe_length <= hran_upper_bound:
                length_in_current_segment = pipe_length - hRan_start_zero[i]
                return cumulative_cost_at_segment_start[i] + length_in_current_segment * pipe_cost_arr[i]
        raise RuntimeError("Pipe length exceeded defined ranges.")

    return inner


PIPELINE_REUSE_INV_COST_CALCULATOR = calc_pipeline_reuse_inv_cost_factory(pipe_cost=usin.Pw, hRan=usin.hRan)


def _rough_sewer_network_costs(data_dict: dict[str, np.ndarray]) -> np.ndarray:
    """Return the legacy per-node sewer-network investment cost estimate.

    This applies the historical piecewise pipeline cost curve to each active
    node's accumulated wastewater network length. The result is used directly
    when sewer-network refinement is disabled, and as the allocation basis when
    a refined module-3 total cost is available only for the full outlet set.
    """
    return np.array([PIPELINE_REUSE_INV_COST_CALCULATOR(l) for l in data_dict["network_length"]], dtype=float)


def _load_sewer_cost_lookup() -> Optional["SewerCostLookup"]:
    """Load and cache the module-3 sewer-cost lookup table when enabled."""
    global _SEWER_COST_LOOKUP, _SEWER_COST_LOOKUP_WARNING_EMITTED

    if not config.USE_SEWER_NETWORK_COST_REFINEMENT:
        return None

    if _SEWER_COST_LOOKUP is not None:
        return _SEWER_COST_LOOKUP

    if SewerCostLookup is None:
        if not _SEWER_COST_LOOKUP_WARNING_EMITTED:
            logging.warning(
                "Sewer cost lookup module could not be imported. Falling back to the approximate sewer cost curve."
            )
            _SEWER_COST_LOOKUP_WARNING_EMITTED = True
        return None

    csv_path = getattr(config, "SEWER_NETWORK_COST_SUMMARY_CSV_PATH", "")
    if not csv_path:
        if not _SEWER_COST_LOOKUP_WARNING_EMITTED:
            logging.warning(
                "SEWER_NETWORK_COST_SUMMARY_CSV_PATH is empty. Falling back to the approximate sewer cost curve."
            )
            _SEWER_COST_LOOKUP_WARNING_EMITTED = True
        return None

    try:
        _SEWER_COST_LOOKUP = SewerCostLookup.from_csv(csv_path)
    except Exception as exc:
        if not _SEWER_COST_LOOKUP_WARNING_EMITTED:
            logging.warning(
                "Could not load sewer cost lookup from %s. Falling back to the approximate sewer cost curve. Error: %s",
                csv_path,
                exc,
            )
            _SEWER_COST_LOOKUP_WARNING_EMITTED = True
        _SEWER_COST_LOOKUP = None

    return _SEWER_COST_LOOKUP


def _allocate_total_cost_to_active_outlets(
    rough_costs_all_active: np.ndarray,
    wwtp_mask_in_active: np.ndarray,
    refined_total_cost: float,
) -> np.ndarray:
    """Allocate a refined total sewer collection cost to active outlets.

    Active outlets include both treatment plants and pumping stations: each
    needs a gravity collection network. The WWPS-to-receiver transfer pipeline
    is costed separately in the pumping module. This allocation is for
    reporting; the total refined cost enters the objective unchanged.
    """
    allocated = np.zeros_like(rough_costs_all_active, dtype=float)
    num_active_wwtps = int(wwtp_mask_in_active.sum())

    if num_active_wwtps == 0 or refined_total_cost <= 0:
        return allocated

    rough_wwtp_costs = rough_costs_all_active[wwtp_mask_in_active]
    rough_total = float(rough_wwtp_costs.sum())

    if rough_total > 0:
        allocated[wwtp_mask_in_active] = rough_wwtp_costs / rough_total * float(refined_total_cost)
    else:
        allocated[wwtp_mask_in_active] = float(refined_total_cost) / num_active_wwtps

    return allocated


def _calculate_sewer_network_costs(
    data_dict: dict[str, np.ndarray],
    wwtp_mask_in_active: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Return sewer-network costs for the active solution.

    Returns
    -------
    tuple
        ``(costs_used_per_node, total_cost_used, metadata)`` where:
        - ``costs_used_per_node`` matches the shape of ``data_dict["network_length"]``
        - ``total_cost_used`` is the value that should enter the objective
        - ``metadata`` documents whether the refined module-3 lookup was used
    """
    rough_costs_all_active = _rough_sewer_network_costs(data_dict)
    # All rows in data_dict are activated TPs or PSs. Both need gravity
    # collection, while a WWPS transfer link is costed separately.
    active_collection_mask = np.ones(len(rough_costs_all_active), dtype=bool)
    rough_total_cost = float(rough_costs_all_active.sum())

    metadata: dict[str, Any] = {
        "method": "approximate_interpolated_curve",
        "used_refined_lookup": False,
        "lookup_mode": None,
        "lookup_used_exact": False,
        "lookup_exact_level": None,
        "lookup_candidate_ids": tuple(),
        "lookup_error": "",
        "total_cost_approximate": rough_total_cost,
        "total_cost_refined": rough_total_cost,
    }

    if not config.USE_SEWER_NETWORK_COST_REFINEMENT:
        return rough_costs_all_active, rough_total_cost, metadata

    lookup = _load_sewer_cost_lookup()
    if lookup is None:
        metadata["lookup_error"] = "lookup_unavailable"
        return rough_costs_all_active, rough_total_cost, metadata

    active_outlet_candidate_ids = tuple(int(x) for x in data_dict["idx_node"])
    metadata["lookup_candidate_ids"] = active_outlet_candidate_ids

    try:
        lookup_details = lookup.estimate_details(
            active_outlet_candidate_ids,
            mode=config.SEWER_NETWORK_COST_LOOKUP_MODE,
            prefer_exact=config.SEWER_NETWORK_COST_LOOKUP_PREFER_EXACT,
        )
        refined_total_cost = float(lookup_details["estimated_cost"])
        costs_used_per_node = _allocate_total_cost_to_active_outlets(
            rough_costs_all_active=rough_costs_all_active,
            wwtp_mask_in_active=active_collection_mask,
            refined_total_cost=refined_total_cost,
        )
        metadata.update({
            "method": "module_3_sewer_cost_lookup",
            "used_refined_lookup": True,
            "lookup_mode": config.SEWER_NETWORK_COST_LOOKUP_MODE,
            "lookup_used_exact": bool(lookup_details.get("used_exact", False)),
            "lookup_exact_level": lookup_details.get("exact_level"),
            "total_cost_refined": refined_total_cost,
        })
        return costs_used_per_node, refined_total_cost, metadata
    except Exception as exc:
        metadata["lookup_error"] = str(exc)
        if config.SEWER_NETWORK_COST_LOOKUP_FALLBACK_TO_APPROXIMATE:
            logging.warning(
                "Falling back to approximate sewer-network costs for candidate IDs %s because the refined lookup failed: %s",
                active_outlet_candidate_ids,
                exc,
            )
            return rough_costs_all_active, rough_total_cost, metadata
        raise


def calculate_reuse_network_costs(pipe_length_reuse: np.ndarray, types_reuse: np.ndarray) -> np.ndarray:
    reuse_network_costs_new = np.zeros(pipe_length_reuse.shape)
    for i, (type_r, length) in enumerate(zip(types_reuse, pipe_length_reuse)):
        if type_r in {ReuseType.AGRICULTURAL, ReuseType.URBAN}:
            reuse_network_costs_new[i] = PIPELINE_REUSE_INV_COST_CALCULATOR(length)
    return reuse_network_costs_new


def calculate_flows_reuse(area_reuse: np.ndarray, flow_reuse: np.ndarray, types_reuse: np.ndarray) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    types_reuse_arr = np.array(types_reuse)
    flow_agricultural = np.zeros_like(flow_reuse)
    flow_per_area_agricultural = np.zeros_like(flow_reuse)
    idx_agricultural = types_reuse_arr == ReuseType.AGRICULTURAL
    flow_agricultural[idx_agricultural] = flow_reuse[idx_agricultural]
    valid_agri_area_idx = idx_agricultural & (area_reuse > 0)
    flow_per_area_agricultural[valid_agri_area_idx] = flow_reuse[valid_agri_area_idx] / area_reuse[valid_agri_area_idx]
    flow_urban = np.zeros_like(flow_reuse)
    flow_per_area_urban = np.zeros_like(flow_reuse)
    idx_urban = types_reuse_arr == ReuseType.URBAN
    flow_urban[idx_urban] = flow_reuse[idx_urban]
    valid_urban_area_idx = idx_urban & (area_reuse > 0)
    flow_per_area_urban[valid_urban_area_idx] = flow_reuse[valid_urban_area_idx] / area_reuse[valid_urban_area_idx]
    flow_no_reuse = np.zeros_like(flow_reuse)
    idx_no_reuse = types_reuse_arr == ReuseType.NO_REUSE
    flow_no_reuse[idx_no_reuse] = flow_reuse[idx_no_reuse]
    return flow_agricultural, flow_urban, flow_no_reuse, flow_per_area_agricultural, flow_per_area_urban


def benefits_freshwater_with_reuse(population: np.ndarray, flow_urban_reuse: Optional[np.ndarray] = None) -> np.ndarray:
    wc_arr = np.array(usin.water_consumption)
    tariff_arr = np.array(usin.tariff)
    ce_arr = np.array(usin.collection_efficiency)
    vol_consum_annual: np.ndarray = np.einsum("ij,i->ij", population, wc_arr) * 365
    if flow_urban_reuse is not None and usin.urb_irrig_use_coef > 0:
        reduct_factor = np.ones(vol_consum_annual.shape[1])
        if flow_urban_reuse.ndim == 1 and flow_urban_reuse.size == reduct_factor.size:
            reduct_factor[flow_urban_reuse > 0] = 1 - usin.urb_irrig_use_coef
        vol_consum_annual = np.einsum("ij,j->ij", vol_consum_annual, reduct_factor)
    c_tariff_coll = tariff_arr * ce_arr
    return np.einsum("ij,i->j", vol_consum_annual, c_tariff_coll)


def benefits_reuse_selling(flow_agriculture_reuse: np.ndarray, flow_urban_reuse: np.ndarray) -> tuple[
    np.ndarray, np.ndarray]:
    tariff_reclaimed_arr = np.array(usin.tariff_reclaimed)
    ce_arr = np.array(usin.collection_efficiency)
    c_benf_mult = (
            tariff_reclaimed_arr * ce_arr * 365).sum() if tariff_reclaimed_arr.ndim > 0 else tariff_reclaimed_arr * ce_arr * 365
    return flow_agriculture_reuse * c_benf_mult, flow_urban_reuse * c_benf_mult


def calculate_energy_savings(idx_towns_wwtp: np.ndarray, flow_applied_reuse: np.ndarray) -> np.ndarray:
    c_src_sub_yr_town = np.array(usin.c_source_substitute) * 365
    if np.any(idx_towns_wwtp >= len(c_src_sub_yr_town)) or np.any(idx_towns_wwtp < 0): return np.zeros_like(
        flow_applied_reuse)
    rel_sub_costs = c_src_sub_yr_town[idx_towns_wwtp.astype(int)]
    return flow_applied_reuse * rel_sub_costs


def calculate_environmental_savings(flow_applied_reuse: np.ndarray, flow_discharged: np.ndarray) -> np.ndarray:
    return flow_applied_reuse * usin.ww_treatment_after_discharge * 365


def costs_freshwater_without_reuse_factory() -> Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]:
    wc_arr = np.array(usin.water_consumption)
    ld_arr = np.array(usin.losses_distribution)
    ps_arr = np.array([usin.portion_s1, usin.portion_s2, usin.portion_s3]).T
    lt_arr = np.array(usin.losses_transmission)
    cp_s = np.array([usin.c_prod_s1, usin.c_prod_s2, usin.c_prod_s3]).T
    ct_s = np.array([usin.c_tran_s1, usin.c_tran_s2, usin.c_tran_s3]).T
    ct_adm_arr = np.array(usin.c_tran_adm)
    cds_arr = np.array(usin.c_dist_staff)
    cde_arr = np.array(usin.c_dist_energy)
    cda_arr = np.array(usin.c_dist_adm)
    ld_inv = 1 / (1 - np.clip(ld_arr, 0, 0.999))
    lt_inv = 1 / (1 - np.clip(lt_arr, 0, 0.999))
    c_dist_cost = cds_arr + cde_arr + cda_arr

    def inner(pop_town_outlet: np.ndarray, flow_urb_reuse_outlet: Optional[np.ndarray]) -> np.ndarray:
        vol_consum_ann: np.ndarray = np.einsum("ij,i->ij", pop_town_outlet, wc_arr) * 365
        if flow_urb_reuse_outlet is not None and usin.urb_irrig_use_coef > 0:
            reduct = np.ones(vol_consum_ann.shape[1])
            if flow_urb_reuse_outlet.ndim == 1 and flow_urb_reuse_outlet.size == reduct.size: reduct[
                flow_urb_reuse_outlet > 0] = 1 - usin.urb_irrig_use_coef
            vol_consum_ann = np.einsum("ij,j->ij", vol_consum_ann, reduct)
        vol_consum_s = np.einsum("ij,ik->ijk", vol_consum_ann, ps_arr * 1e-2)
        vol_dist_s: np.ndarray = np.einsum("ijk,i->ijk", vol_consum_s, ld_inv)
        vol_tran_s: np.ndarray = np.einsum("ijk,i->ijk", vol_dist_s, lt_inv)
        c_tran_all_s_town = ct_s + ct_adm_arr[:, np.newaxis]
        tot_cost_tran_ann_outlet = np.einsum("ijk,ik->j", vol_tran_s, c_tran_all_s_town)
        tot_cost_prod_ann_outlet = np.einsum("ijk,ik->j", vol_tran_s, cp_s)
        tot_vol_dist_town_outlet = vol_dist_s.sum(axis=2)
        tot_cost_dist_ann_outlet = np.einsum("ij,i->j", tot_vol_dist_town_outlet, c_dist_cost)
        return tot_cost_prod_ann_outlet + tot_cost_tran_ann_outlet + tot_cost_dist_ann_outlet

    return inner


COSTS_FRESHWATER_CALCULATOR = costs_freshwater_without_reuse_factory()


def calc_pumping_reuse_costs(radius_buffer: np.ndarray, flow_wwtp_peak: np.ndarray,
                             type_reuse: np.ndarray) -> np.ndarray:
    costs_pump_yr = np.zeros_like(radius_buffer, dtype=float)
    max_s = usin.max_slope_area / 100.0
    dia = usin.diameter
    ff = usin.f
    hs = usin.h_suction
    ho = usin.h_outlet
    llc = usin.local_losses_coef
    hr = usin.h_reservoir
    den = usin.density
    pot_hr_day = usin.pump_operation_time
    pkwh = usin.price_average_kwh
    fc_month = usin.fixed_cost
    tax_p = usin.tax_percent / 100.0
    for i, type_r_i in enumerate(type_reuse):
        if type_r_i in {ReuseType.AGRICULTURAL, ReuseType.URBAN} and flow_wwtp_peak[i] > 0 and radius_buffer[i] > 0:
            dist = radius_buffer[i]
            dz = max_s * dist
            flow_m3s = flow_wwtp_peak[i] / (24 * 3600)
            if dia <= 0: continue
            vel_ms = flow_m3s / (np.pi * (dia ** 2) / 4)
            lin_hl = ff * (dist / dia) * ((vel_ms ** 2) / (2 * 9.81))
            loc_l = llc * dist
            head_tot = dz + hs + ho + hr + lin_hl + loc_l
            head_tot = max(0, head_tot)
            hyd_pow_kw = (flow_m3s * den * 9.81 * head_tot) / 1000
            shaft_pow_kw = hyd_pow_kw / getattr(usin, 'pump_efficiency', 0.7)
            daily_en_kwh = shaft_pow_kw * pot_hr_day
            monthly_en_cost = daily_en_kwh * pkwh * 30
            costs_fixed_mon = monthly_en_cost + fc_month
            taxes_mon = costs_fixed_mon * tax_p
            costs_pump_yr[i] = (costs_fixed_mon + taxes_mon) * 12
    return costs_pump_yr


def onsite_treat_costs(total_reg_pop: float, pop_served_centr: float) -> tuple[float, float, float]:
    ppb_unit = getattr(usin, 'onsite_people_per_unit', 6.2 * 4)
    ef_yr = getattr(usin, 'onsite_empty_freq_year', 2)
    ec_time = getattr(usin, 'onsite_empty_cost_ils', 1500)
    cc_unit = getattr(usin, 'onsite_construct_cost_ils_unit', 8500)
    onsite_p = total_reg_pop - pop_served_centr
    if onsite_p <= 0: return 0.0, 0.0, 0.0
    num_u = onsite_p / ppb_unit if ppb_unit > 0 else 0
    opc_yr = ef_yr * ec_time * num_u
    invc = cc_unit * num_u
    return invc, opc_yr, onsite_p


def calculate_reuse(idx_nodes: np.ndarray, flows_avail: np.ndarray,
                    interpolators: dict[int, dict[str, DataInterpolator]]) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rad_reuse = np.zeros_like(flows_avail)
    flows_appl = np.zeros_like(flows_avail)
    types_r = np.full(idx_nodes.shape, ReuseType.NO_REUSE, dtype=ReuseType)
    areas_r = np.zeros_like(flows_avail)
    for i, (idx_n, flow_av) in enumerate(zip(idx_nodes, flows_avail)):
        if flow_av <= 0.0: types_r[i] = ReuseType.NO_REUSE; continue
        rad_min, type_win, area_req = float('inf'), ReuseType.NO_REUSE, 0.0
        try:
            node_interp = interpolators.get(idx_n)
            if node_interp is None: types_r[i] = ReuseType.NO_REUSE; continue
            area_agr = flow_av / usin.irr_oper_agr if usin.irr_oper_agr > 0 else float('inf')
            interp_agr = node_interp.get(f"area__{str(ReuseType.AGRICULTURAL)}_to_radius")
            rad_agr = interp_agr(area_agr) if interp_agr and area_agr != float('inf') else float('inf')
            area_urb = flow_av / usin.irr_oper_urb if usin.irr_oper_urb > 0 else float('inf')
            interp_urb = node_interp.get(f"area__{str(ReuseType.URBAN)}_to_radius")
            rad_urb = interp_urb(area_urb) if interp_urb and area_urb != float('inf') else float('inf')
            if rad_agr < rad_min: rad_min = rad_agr; type_win = ReuseType.AGRICULTURAL; area_req = area_agr
            if rad_urb < rad_min: rad_min = rad_urb; type_win = ReuseType.URBAN; area_req = area_urb
            if rad_min == float('inf'): type_win = ReuseType.NO_REUSE; area_req = 0.0; rad_min = 0.0
        except Exception:
            type_win = ReuseType.NO_REUSE
            rad_min = 0.0
            area_req = 0.0
        rad_reuse[i] = rad_min
        types_r[i] = type_win
        areas_r[i] = area_req
        if type_win != ReuseType.NO_REUSE:
            flows_appl[i] = flow_av
        else:
            flows_appl[i] = 0.0
    return rad_reuse, flows_appl, types_r, areas_r


def get_reuse_network_length(idx_nodes: np.ndarray, radiuses: np.ndarray,
                             interpolators: dict[int, dict[str, DataInterpolator]]) -> np.ndarray:
    net_len_reuse = np.zeros_like(radiuses)
    for i, (idx_n, rad) in enumerate(zip(idx_nodes, radiuses)):
        if rad > 0:
            node_interp = interpolators.get(idx_n)
            if node_interp:
                interp_f = node_interp.get("radius_to_reuse_network_length")
                if interp_f:
                    try:
                        net_len_reuse[i] = interp_f(rad)
                    except Exception:
                        net_len_reuse[i] = 0
    return net_len_reuse


def get_pop_per_town_per_buffer(idx_nodes: np.ndarray, radiuses: np.ndarray,
                                interpolators: dict[int, dict[str, DataInterpolator]]) -> np.ndarray:
    num_t = len(usin.water_consumption)
    pop_town_buff = np.zeros((num_t, idx_nodes.shape[0]))
    for i_node, (idx_n_val, rad_buff) in enumerate(zip(idx_nodes, radiuses)):
        if rad_buff > 0:
            node_interp = interpolators.get(idx_n_val)
            if node_interp:
                for i_t in range(num_t):
                    interp_f = node_interp.get(f"radius_to_population__town_{i_t}")
                    if interp_f:
                        try:
                            pop_town_buff[i_t, i_node] = interp_f(rad_buff)
                        except Exception:
                            pop_town_buff[i_t, i_node] = 0
    return pop_town_buff


def get_pop_per_town_per_subcatchment(data_dict: dict[str, np.ndarray]) -> np.ndarray:
    num_t = len(usin.water_consumption)
    num_n = data_dict["idx_node"].shape[0]
    pop_town_subcatch = np.zeros((num_t, num_n))
    for i_t in range(num_t):
        pop_k = f"population_served__town_{i_t}"
        if pop_k in data_dict: pop_town_subcatch[i_t, :] = data_dict[pop_k]
    return pop_town_subcatch


def calculate_reuse_reservoir_costs(flow_wwtp_pk: np.ndarray, type_reuse: np.ndarray) -> np.ndarray:
    if usin.known_reservoir_volume_1 <= 0 or usin.known_inv_cost_reservoir_1 <= 0: return np.zeros_like(flow_wwtp_pk)
    sc_res = calculate_scale_factor(Inv_1=usin.known_inv_cost_reservoir_1, Inv_2=usin.known_inv_cost_reservoir_2,
                                    Q1=usin.known_reservoir_volume_1, Q2=usin.known_reservoir_volume_2)
    reuse_res_costs = np.zeros_like(flow_wwtp_pk)
    idx_active = (type_reuse == ReuseType.AGRICULTURAL) | (type_reuse == ReuseType.URBAN)
    active_flows = flow_wwtp_pk[idx_active]
    if active_flows.size > 0:
        res_vols = active_flows * getattr(usin, 'reservoir_storage_days', 1.25)
        scaled_t = np.power(np.maximum(res_vols / usin.known_reservoir_volume_1, 1e-9), sc_res)
        reuse_res_costs[idx_active] = scaled_t * usin.known_inv_cost_reservoir_1
    return reuse_res_costs


def calculate_flow_available_reuse(flow_wwtp_avg: np.ndarray) -> np.ndarray: return flow_wwtp_avg.copy()


def calculate_flow_discharged(flow_avail_reuse: np.ndarray, flow_appl_reuse: np.ndarray) -> np.ndarray:
    return np.maximum(flow_avail_reuse - flow_appl_reuse, 0)


def calculate_decentralization_degree(flow_wwtp_act: np.ndarray, pop_subcatch_wwtp_act: np.ndarray) -> tuple[
    float, float]:
    if flow_wwtp_act.size == 0 or pop_subcatch_wwtp_act.size == 0 or np.sum(flow_wwtp_act) == 0: return np.nan, np.nan
    tot_flow = flow_wwtp_act.sum()
    if usin.inhabit_per_household <= 0: return np.nan, np.nan
    num_hh = pop_subcatch_wwtp_act / usin.inhabit_per_household
    valid_hh_idx = num_hh > 0
    if not np.any(valid_hh_idx): return np.nan, np.nan
    tot_hh = num_hh.sum()
    if tot_hh == 0: return np.nan, np.nan
    sum_flow_phh = (flow_wwtp_act[valid_hh_idx] / num_hh[valid_hh_idx]).sum()
    dec_egg = (tot_flow - sum_flow_phh) / tot_flow if tot_flow > 0 else np.nan
    sum_flow_x_hh = (flow_wwtp_act * num_hh).sum()
    dec_huang = sum_flow_x_hh / (tot_flow * tot_hh) if (tot_flow * tot_hh) > 0 else np.nan
    return float(dec_egg), float(dec_huang)


def split_population_wwtp_wwps(pop_town_subcatch: np.ndarray, node_types: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pop_town_wwtp = np.zeros_like(pop_town_subcatch)
    idx_wwtp = node_types == NodeType.WWTP
    pop_town_wwtp[:, idx_wwtp] = pop_town_subcatch[:, idx_wwtp]
    pop_town_wwps = np.zeros_like(pop_town_subcatch)
    idx_wwps = node_types == NodeType.WWPS
    pop_town_wwps[:, idx_wwps] = pop_town_subcatch[:, idx_wwps]
    return pop_town_wwtp, pop_town_wwps


def calculate_wwps_costs(flow_wwps_m3pd: np.ndarray, type_node: np.ndarray, pipe_length_pump: np.ndarray,
                         pipe_length_grav: np.ndarray, pump_height: np.ndarray,
                         flow_wwps_avg_m3pd: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    secs_per_day = 24 * 3600
    flow_wwps_m3ps = flow_wwps_m3pd * (1 / secs_per_day)
    wwps_costs_investment = np.zeros_like(flow_wwps_m3ps)
    wwps_costs_operational_year = np.zeros_like(flow_wwps_m3ps)
    idx_pump_station = (type_node == NodeType.WWPS)
    if getattr(config, "PUMPING_COST_MODEL", "legacy") == "intermittent_v2":
        if flow_wwps_avg_m3pd is None:
            raise ValueError("intermittent_v2 requires average WWPS flow")
        if np.any(idx_pump_station):
            from src.utils.pumping_costs_intermit_v2 import costs_for_pump_links_v2
            capex, annual_opex, renewal_pv = costs_for_pump_links_v2(
                flow_wwps_m3ps[idx_pump_station],
                np.asarray(flow_wwps_avg_m3pd, dtype=float)[idx_pump_station] / secs_per_day,
                pipe_length_pump[idx_pump_station],
                pipe_length_grav[idx_pump_station],
                pump_height[idx_pump_station],
            )
            wwps_costs_investment[idx_pump_station] = capex
            wwps_costs_operational_year[idx_pump_station] = annual_opex
        else:
            renewal_pv = np.array([],dtype=float)
        pv_annuity = present_value(dr=usin.discount_rate, n=usin.no_of_years, c_op_year=1.0)
        lifetime_opex = pv_annuity * wwps_costs_operational_year
        # Equipment replacement is one-time discounted future expenditure,
        # accounted for in the second (lifetime cost) return value.
        lifetime_opex[idx_pump_station] += renewal_pv
        return wwps_costs_investment, lifetime_opex
    if getattr(config, "PUMPING_COST_MODEL", "legacy") == "intermittent_v1":
        if flow_wwps_avg_m3pd is None:
            raise ValueError("intermittent_v1 requires average WWPS flow, not only peak flow")
        if np.any(idx_pump_station):
            from src.utils.pumping_costs_intermit import costs_for_pump_links
            capex, annual_opex = costs_for_pump_links(
                flow_wwps_m3ps[idx_pump_station],
                np.asarray(flow_wwps_avg_m3pd, dtype=float)[idx_pump_station] / secs_per_day,
                pipe_length_pump[idx_pump_station],
                pipe_length_grav[idx_pump_station],
                pump_height[idx_pump_station],
            )
            wwps_costs_investment[idx_pump_station] = capex
            wwps_costs_operational_year[idx_pump_station] = annual_opex
        scale_factor_present_value = present_value(dr=usin.discount_rate, n=usin.no_of_years, c_op_year=1.0)
        return wwps_costs_investment, scale_factor_present_value * wwps_costs_operational_year
    if getattr(config, "PUMPING_COST_MODEL", "legacy") != "legacy":
        raise ValueError("Unknown PUMPING_COST_MODEL: " + str(config.PUMPING_COST_MODEL))
    if np.any(idx_pump_station):
        wwps_costs_investment[idx_pump_station] = calc_wwps_capex(
            flow_wwps_m3ps[idx_pump_station], pipe_length_pump[idx_pump_station], pipe_length_grav[idx_pump_station])
        wwps_costs_operational_year[idx_pump_station] = calc_wwps_opex_and_maint_year(
            flow_wwps_m3ps[idx_pump_station], pipe_length_pump[idx_pump_station], pump_height[idx_pump_station])
    scale_factor_present_value: float = present_value(dr=usin.discount_rate, n=usin.no_of_years, c_op_year=1.0)
    wwps_costs_operational_lifetime = scale_factor_present_value * wwps_costs_operational_year
    return wwps_costs_investment, wwps_costs_operational_lifetime


# --- Odur's TT Module Integration Helpers ---
def map_alice_reuse_to_odur_type_string(flow_wwtp_peak_value: float, alice_reuse_type: ReuseType) -> str:
    if flow_wwtp_peak_value <= 0: return "no_wwtp"
    if alice_reuse_type == ReuseType.AGRICULTURAL: return "cas with agr. reuse"
    if alice_reuse_type == ReuseType.URBAN: return "mbr with urb. reuse"
    if alice_reuse_type == ReuseType.NO_REUSE: return "mbr with no reuse"
    return "no_wwtp"


def map_odur_type_string_to_reuse_standard(odur_type_string: str) -> Optional[str]:
    if odur_type_string == "cas with agr. reuse": return "Agricultural reuse standard"
    if odur_type_string == "mbr with urb. reuse": return "Urban reuse standard"
    if odur_type_string == "mbr with no reuse": return "Environmental discharge standard"
    return None


def extract_total_pv_treatment_costs_from_tt_module(best_train_data_list: List[Optional[Dict[str, any]]]) -> np.ndarray:
    costs = []
    for item in best_train_data_list:
        if item and isinstance(item.get('all_costs_details_pv_and_annual'), dict):
            constituent_costs = item['all_costs_details_pv_and_annual']
            cap_cost = constituent_costs.get('capital_cost', 0.0)
            op_cost_pv = constituent_costs.get('operational_cost', 0.0)
            en_cost_pv = constituent_costs.get('energy_cost', 0.0)
            costs.append(cap_cost + op_cost_pv + en_cost_pv)
        else:
            costs.append(0.0)
    return np.array(costs)


def extract_land_costs_from_tt_module(best_train_data_list: List[Optional[Dict[str, any]]]) -> np.ndarray:
    costs = []
    for item in best_train_data_list:
        if item and isinstance(item.get('all_costs_details_pv_and_annual'), dict):
            costs.append(item['all_costs_details_pv_and_annual'].get('land_requirement_cost', 0.0))
        else:
            costs.append(0.0)
    return np.array(costs)


def extract_selected_technologies_from_tt_module(best_train_data_list: List[Optional[Dict[str, any]]]) -> np.ndarray:
    tech_names = []
    for item in best_train_data_list:
        if item and isinstance(item.get('display_train'), str):
            tech_names.append(item['display_train'])
        else:
            tech_names.append("No_WWTP_Selected_By_TT_Module")
    return np.array(tech_names)


def _node_values_for_mask(mask, values, default=0):
    """Align full-length or type-filtered node quantities to all active nodes.

    `mask` addresses active nodes. `values` may have one entry per active node,
    or only one entry per selected node of this type (WWTP or WWPS). The latter
    must be scattered into the full active-node vector before CSV export.
    """
    mask = np.asarray(mask, dtype=bool)
    values = np.asarray(values)
    if mask.ndim != 1 or values.ndim != 1:
        raise ValueError('Node masks and node reporting values must be 1-D')
    n_active = mask.size
    n_selected = int(mask.sum())
    if values.size not in (n_active, n_selected):
        raise ValueError(
            f'Node reporting array has {values.size} values; '
            f'expected {n_active} all-node or {n_selected} selected-node values'
        )
    output = np.full(n_active, default, dtype=np.result_type(values.dtype, np.asarray(default).dtype))
    if values.size == n_active:
        output[mask] = values[mask]
    else:
        output[mask] = values
    return output


# --- Main Calculation Function ---
def Join_Calcul(
        data_dict: dict[str, np.ndarray],
        interpolators: dict[int, dict[str, DataInterpolator]],
        store_node_results: bool = True,
        store_total_results: bool = True,
        knowledge_base_path: str = "TT_module_knowledgebase.json"
) -> tuple[float, float, Optional[dict[str, Scalar]], Optional[dict[str, np.ndarray]]]:
    # --- Setup and Flow Calculations ---
    active_node_indices_original = data_dict["idx_node"]
    active_node_types = data_dict["node_type"]
    wwtp_mask_in_active = (active_node_types == NodeType.WWTP)
    wwps_mask_in_active = (active_node_types == NodeType.WWPS)

    pop_per_town_per_subcatchment = get_pop_per_town_per_subcatchment(data_dict)
    pop_per_town_per_subcatchment_wwtp, pop_per_town_per_subcatchment_wwps = split_population_wwtp_wwps(
        pop_per_town_per_subcatchment, active_node_types)

    pop_per_subcatchment_wwtp = pop_per_town_per_subcatchment_wwtp.sum(axis=0)[wwtp_mask_in_active]

    flow_wwtp_avg_all_active, flow_wwtp_peak_all_active = calculate_flow_based_on_population(
        pop_per_town_per_subcatchment_wwtp)
    flow_wwps_avg_all_active, flow_wwps_peak_all_active = calculate_flow_based_on_population(
        pop_per_town_per_subcatchment_wwps)

    # --- Reuse Calculations ---
    flow_available_for_reuse = calculate_flow_available_reuse(flow_wwtp_avg_all_active)

    radiuses_reuse, flow_applied_reuse, types_reuse_all_active, areas_per_reuse_per_buffer = calculate_reuse(
        active_node_indices_original,
        flow_available_for_reuse,
        interpolators
    )
    types_reuse_wwtp_specific = types_reuse_all_active[wwtp_mask_in_active]

    # --- Conditional WWTP Costing ---
    num_active_wwtps = wwtp_mask_in_active.sum()
    treatment_costs_pv = np.zeros(num_active_wwtps, dtype=float)
    land_cost_by_wwtp_investment = np.zeros(num_active_wwtps, dtype=float)
    selected_technology_names = np.full(num_active_wwtps, "N/A_Fallback", dtype=object)

    if config.USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT:
        try:
            tt_kb.initialize_economic_parameters(
                n_years=usin.no_of_years, dr=usin.discount_rate, unit_energy_cost=usin.price_average_kwh,
                exchange_rate_val=getattr(usin, 'exchange_rate', None))

            tt_kb.load_technology_data(JSON_TP_TRAINS_PATH)

            if tt_kb.CONFIG_LOADED:
                active_wwtp_flows_avg = flow_wwtp_avg_all_active[wwtp_mask_in_active]
                active_wwtp_flows_peak = flow_wwtp_peak_all_active[wwtp_mask_in_active]
                land_cost_active_wwtps = data_dict["land_cost"][wwtp_mask_in_active]

                alice_mapped_reuse_for_odur = np.array(
                    [
                        map_alice_reuse_to_odur_type_string(
                            active_wwtp_flows_peak[i],
                            types_reuse_wwtp_specific[i],
                        )
                        for i in range(num_active_wwtps)
                    ]
                )
                odur_reuse_standards = [
                    map_odur_type_string_to_reuse_standard(reuse_type)
                    for reuse_type in alice_mapped_reuse_for_odur
                ]

                tt_module.run_integration(
                    active_wwtp_flows_avg,
                    land_cost_active_wwtps,
                    odur_reuse_standards,
                )
                best_train_data = tt_module.run_treatment_module_integration(
                    active_wwtp_flows_avg,
                    alice_mapped_reuse_for_odur,
                    land_cost_active_wwtps,
                )

                treatment_costs_pv = extract_total_pv_treatment_costs_from_tt_module(best_train_data)
                land_cost_by_wwtp_investment = extract_land_costs_from_tt_module(best_train_data)
                selected_technology_names = extract_selected_technologies_from_tt_module(best_train_data)
        except Exception as e:
            print(f"ERROR during Odur's cost calculation: {e}")
    else:
        active_wwtp_flows_peak = flow_wwtp_peak_all_active[wwtp_mask_in_active]
        land_cost_active_wwtps = data_dict["land_cost"][wwtp_mask_in_active]
        treatment_costs_pv = _calculate_alice_original_wwtp_treatment_costs_pv(
            active_wwtp_flows_peak, types_reuse_wwtp_specific)
        land_cost_by_wwtp_investment = _calculate_alice_original_wwtp_land_costs_investment(
            land_cost_active_wwtps, active_wwtp_flows_peak, types_reuse_wwtp_specific)
        selected_technology_names = _get_alice_original_tech_names(types_reuse_wwtp_specific)

    # --- Other Costs and Benefits ---
    ww_pipe_inv_costs, total_sewer_network_cost_used, sewer_cost_metadata = _calculate_sewer_network_costs(
        data_dict=data_dict,
        wwtp_mask_in_active=wwtp_mask_in_active,
    )
    benefit_connection_investment = calc_benefit_connections(pop_per_subcatchment_wwtp)
    benefit_ww_fees_annual = calc_benefit_ww_yearly_fees(pop_per_town_per_subcatchment_wwtp)

    flow_discharged = calculate_flow_discharged(flow_available_for_reuse, flow_applied_reuse)
    reuse_network_length_theoric = get_reuse_network_length(active_node_indices_original, radiuses_reuse, interpolators)
    reuse_network_costs_investment = calculate_reuse_network_costs(reuse_network_length_theoric, types_reuse_all_active)

    capex_costs_wwps_investment, oem_costs_wwps_pv = calculate_wwps_costs(
        flow_wwps_peak_all_active, active_node_types, data_dict["pumping_length_pump"],
        data_dict["pumping_length_grav"], data_dict["pumping_height"],
        flow_wwps_avg_m3pd=flow_wwps_avg_all_active)

    land_costs_wwps_investment = calculate_land_cost_wwps(data_dict["land_cost"])

    reuse_reservoir_costs_investment = calculate_reuse_reservoir_costs(flow_wwtp_peak_all_active[wwtp_mask_in_active],
                                                                       types_reuse_wwtp_specific)

    flow_agriculture_reuse, flow_urban_reuse, flow_no_reuse_val, applied_flow_agriculture, applied_flow_urban = calculate_flows_reuse(
        area_reuse=areas_per_reuse_per_buffer, flow_reuse=flow_applied_reuse, types_reuse=types_reuse_all_active)

    costs_reuse_pumping_annual = calc_pumping_reuse_costs(
        radius_buffer=radiuses_reuse, flow_wwtp_peak=flow_available_for_reuse,
        type_reuse=types_reuse_all_active)

    total_pop_served_by_wwtp = pop_per_subcatchment_wwtp.sum()
    onsite_inv_costs, onsite_oem_year, onsite_pop = onsite_treat_costs(usin.total_population, total_pop_served_by_wwtp)
    pv_oem_onsite = present_value(usin.discount_rate, usin.no_of_years, onsite_oem_year)
    _inhabit_per_hh_onsite = getattr(usin, 'inhabit_per_household_onsite', 6.2)
    _fee_conn_onsite_hh = getattr(usin, 'fee_connection_onsite_hh', 1500)
    benefit_connection_onsite_investment = (
                                                   onsite_pop / _inhabit_per_hh_onsite) * _fee_conn_onsite_hh if _inhabit_per_hh_onsite > 0 else 0.0
    _onsite_daily_water_m3_p = getattr(usin, 'onsite_daily_water_m3_person', 0.07)
    _onsite_tariff_ils_m3 = getattr(usin, 'onsite_tariff_ils_m3', 1.5)
    benefit_ww_fees_onsite_annual = onsite_pop * _onsite_daily_water_m3_p * _onsite_tariff_ils_m3 * 365
    pv_fees_onsite = present_value(usin.discount_rate, usin.no_of_years, benefit_ww_fees_onsite_annual)

    pop_per_town_per_buffer = get_pop_per_town_per_buffer(active_node_indices_original, radiuses_reuse, interpolators)
    total_costs_freshwater_without_reuse_annual = COSTS_FRESHWATER_CALCULATOR(pop_per_town_per_buffer, None)
    total_costs_water_per_buffer_annual = COSTS_FRESHWATER_CALCULATOR(pop_per_town_per_buffer, flow_urban_reuse)
    benefit_freshwater_per_subcatch_annual = benefits_freshwater_with_reuse(pop_per_town_per_buffer,
                                                                            flow_urban_reuse=flow_urban_reuse)

    benefits_agriculture_annual, benefits_urban_annual = benefits_reuse_selling(flow_agriculture_reuse,
                                                                                flow_urban_reuse)
    benefit_energy_savings_annual = calculate_energy_savings(data_dict["idx_town"], flow_applied_reuse)
    environmental_savings_annual = calculate_environmental_savings(flow_applied_reuse, flow_discharged)

    # --- Totals (PV) ---
    total_benefit_ww_pv = benefit_connection_investment.sum() + present_value(usin.discount_rate, usin.no_of_years,
                                                                              benefit_ww_fees_annual.sum())
    benefits_reclaimed_water_pv = present_value(usin.discount_rate, usin.no_of_years,
                                                benefits_agriculture_annual.sum()) + present_value(
        usin.discount_rate, usin.no_of_years, benefits_urban_annual.sum())
    benefits_freshwater_pv = present_value(usin.discount_rate, usin.no_of_years,
                                           benefit_freshwater_per_subcatch_annual.sum())
    benefits_energy_savings_pv = present_value(usin.discount_rate, usin.no_of_years,
                                               benefit_energy_savings_annual.sum())
    benefits_env_savings_pv = present_value(usin.discount_rate, usin.no_of_years, environmental_savings_annual.sum())
    total_benefits_onsite_pv = benefit_connection_onsite_investment + pv_fees_onsite
    total_benefits_pv = (total_benefit_ww_pv + benefits_reclaimed_water_pv + benefits_freshwater_pv +
                         benefits_energy_savings_pv + benefits_env_savings_pv + total_benefits_onsite_pv)

    total_costs_ww_pv = total_sewer_network_cost_used + treatment_costs_pv.sum() + land_cost_by_wwtp_investment.sum()
    total_costs_wwps_all_nodes_pv = capex_costs_wwps_investment[wwps_mask_in_active].sum() + oem_costs_wwps_pv[
        wwps_mask_in_active].sum() + land_costs_wwps_investment[wwps_mask_in_active].sum()
    total_costs_reclaimed_ww_pv = reuse_reservoir_costs_investment.sum() + reuse_network_costs_investment.sum() + present_value(
        usin.discount_rate, usin.no_of_years, costs_reuse_pumping_annual.sum())
    total_costs_freshwater_mngt_pv = present_value(usin.discount_rate, usin.no_of_years,
                                                   total_costs_water_per_buffer_annual.sum())
    total_costs_onsite_pv = onsite_inv_costs + pv_oem_onsite
    total_costs_pv = (total_costs_ww_pv + total_costs_reclaimed_ww_pv + total_costs_freshwater_mngt_pv +
                      total_costs_onsite_pv + total_costs_wwps_all_nodes_pv)

    # --- Ratios and Checks ---
    coverage_catchment = coverage_check(pop_per_subcatchment_wwtp.sum(), usin.population_catchment)

    active_wwtp_flows_for_dec = flow_wwtp_avg_all_active[wwtp_mask_in_active]
    active_wwtp_pops_for_dec = pop_per_subcatchment_wwtp
    if active_wwtp_flows_for_dec.size > 0:
        cent_degree_eggiman, dec_degree_huang = calculate_decentralization_degree(
            active_wwtp_flows_for_dec, active_wwtp_pops_for_dec)
    else:
        cent_degree_eggiman, dec_degree_huang = np.nan, np.nan
    benefits_over_costs_ratio = total_benefits_pv / total_costs_pv if total_costs_pv > 0 else 0.0

    # --- Results Dictionaries ---
    if store_node_results:
        results_nodes = {
            'Node index': data_dict["idx_node"],
            'Node type': data_dict["node_type"],
            'Geographic coordinates (UTM)': data_dict["coordinates"],
            'Network length of ww pipeline (m)': data_dict["network_length"],
            'Cost of wastewater pipeline (ILS Investment)': ww_pipe_inv_costs,
            'Approximate cost of wastewater pipeline (ILS Investment)': _rough_sewer_network_costs(data_dict),
            'Population supplied by one WWTP (inhab)': _node_values_for_mask(wwtp_mask_in_active, pop_per_subcatchment_wwtp, 0),
            'Treated flow (m3/d, average)': _node_values_for_mask(wwtp_mask_in_active, flow_wwtp_avg_all_active[wwtp_mask_in_active],
                                                     0),
            'Peak treated flow (m3/d)': _node_values_for_mask(wwtp_mask_in_active, flow_wwtp_peak_all_active[wwtp_mask_in_active],
                                                 0),
            'Benefit from connections (ILS Investment)': _node_values_for_mask(wwtp_mask_in_active, benefit_connection_investment,
                                                                  0),
            'Benefit from ww fees (ILS / year)': _node_values_for_mask(wwtp_mask_in_active, benefit_ww_fees_annual, 0),
            'Type of treatment of each wwtp': _node_values_for_mask(wwtp_mask_in_active, selected_technology_names, "N/A_WWPS"),
            'Radius for reuse at each wwtp (m)': radiuses_reuse,
            'Flow applied in irrigation (m3/d)': flow_applied_reuse,
            'Length of reuse pipeline distribution (m)': reuse_network_length_theoric,
            'Costs of reuse network pipeline (ILS Investment)': reuse_network_costs_investment,
            'Treatment costs (ILS PV)': _node_values_for_mask(wwtp_mask_in_active, treatment_costs_pv, 0),
            'Land costs in each wwtp area (ILS / m2, unit)': data_dict["land_cost"],
            'Land purchase costs at each WWTP (ILS Investment)': _node_values_for_mask(wwtp_mask_in_active,
                                                                          land_cost_by_wwtp_investment, 0),
            'Costs of reservoir investment (ILS Investment)': _node_values_for_mask(wwtp_mask_in_active,
                                                                       reuse_reservoir_costs_investment, 0),
            'Flow used for agriculture (m3 / d)': flow_agriculture_reuse,
            'Flow used for urban reuse (m3/d)': flow_urban_reuse,
            'Flow not used for reuse (m3/d)': flow_discharged,
            'Ratio m3 / m2  used for agriculture in each buffer': applied_flow_agriculture,
            'Ratio m3/m2 used for urban reuse in each buffer': applied_flow_urban,
            'Costs with reuse pumping (ILS / year)': costs_reuse_pumping_annual,
            'Costs in the buffers with water management - WITHOUT reuse (ILS/year)': total_costs_freshwater_without_reuse_annual,
            'Costs in the buffers with water management - considering reuse (ILS/year)': total_costs_water_per_buffer_annual,
            'Benefit received from the benefit of freshwater selling (ILS/year)': benefit_freshwater_per_subcatch_annual,
            'Benefit received (in a year) for reuse selling for agriculture (ILS / year)': benefits_agriculture_annual,
            'Benefit received (in a year) for reuse selling for urban use  (ILS /year)': benefits_urban_annual,
            'Equivalent in energy savings (ILS/year)': benefit_energy_savings_annual,
            'Equivalent in wastewater tariff saved (ILS/year)': environmental_savings_annual,
            'Population supplied by one WWPS (inhab)': _node_values_for_mask(wwps_mask_in_active,
                                                                pop_per_town_per_subcatchment_wwps.sum(axis=0), 0),
            'Pumped flow (m3/d, average)': _node_values_for_mask(wwps_mask_in_active, flow_wwps_avg_all_active[wwps_mask_in_active],
                                                    0),
            'Peak pumped flow (m3/d)': _node_values_for_mask(wwps_mask_in_active, flow_wwps_peak_all_active[wwps_mask_in_active], 0),
            'Connects to': data_dict["connects_to"],
            'Land purchase costs at each WWPS (ILS Investment)': _node_values_for_mask(wwps_mask_in_active,
                                                                          land_costs_wwps_investment, 0),
            "Pumping pipeline length (pump) [m]": data_dict["pumping_length_pump"],
            "Pumping pipeline length (gravity) [m]": data_dict["pumping_length_grav"],
            "Pumping height [m]": data_dict["pumping_height"],
            'Wastewater pumping station total costs (ILS PV)': _node_values_for_mask(wwps_mask_in_active,
                                                                        capex_costs_wwps_investment[
                                                                            wwps_mask_in_active] + oem_costs_wwps_pv[
                                                                            wwps_mask_in_active], 0),
            "WWPS investment cost (ILS Investment)": _node_values_for_mask(wwps_mask_in_active,
                                                              capex_costs_wwps_investment[wwps_mask_in_active], 0),
            "WWPS OEM costs (PV) [ILS]": _node_values_for_mask(wwps_mask_in_active, oem_costs_wwps_pv[wwps_mask_in_active], 0),
        }
        # Keep node-column alignment explicit, rather than relying on DataFrame
        # to detect it after optimisation has already evaluated a solution.
        n_active_reported = len(active_node_indices_original)
        for column_name, column_values in results_nodes.items():
            if len(column_values) != n_active_reported:
                raise ValueError(
                    f'Results node column {column_name!r} has {len(column_values)} entries; '
                    f'expected {n_active_reported}'
                )
    else:
        results_nodes = None

    if store_total_results:
        coverage_region = coverage_check(pop_per_subcatchment_wwtp.sum(), usin.total_population)
        results_total = {
            'Total population supplied by WWTPs (inhab)': total_pop_served_by_wwtp,
            'Benefit wastewater (Total ILS PV)': total_benefit_ww_pv,
            'Total benefit reclaimed wastewater (ILS PV)': benefits_reclaimed_water_pv,
            'Total benefit freshwater management (ILS PV)': benefits_freshwater_pv,
            'Total benefits of energy savings (ILS PV)': benefits_energy_savings_pv,
            'Total benefits of environmental savings (ILS PV)': benefits_env_savings_pv,
            'Total benefits onsite (ILS PV)': total_benefits_onsite_pv,
            'Total benefits  (ILS PV)': total_benefits_pv,
            'Total costs with wastewater (pipelines & WWTP treatment & land) (ILS PV)': total_costs_ww_pv,
            'Total sewer network cost used in objective (ILS Investment)': total_sewer_network_cost_used,
            'Total sewer network cost approximate (ILS Investment)': sewer_cost_metadata['total_cost_approximate'],
            'Total sewer network cost refined (ILS Investment)': sewer_cost_metadata['total_cost_refined'],
            'Sewer network cost method': sewer_cost_metadata['method'],
            'Sewer network cost lookup mode': sewer_cost_metadata['lookup_mode'],
            'Sewer network cost lookup exact level': sewer_cost_metadata['lookup_exact_level'],
            'Sewer network cost lookup candidate IDs': sewer_cost_metadata['lookup_candidate_ids'],
            'Sewer network cost lookup error': sewer_cost_metadata['lookup_error'],
            'Total costs with reclaimed ww management (ILS PV)': total_costs_reclaimed_ww_pv,
            'Total costs with freshwater in the buffer (ILS PV)': total_costs_freshwater_mngt_pv,
            'Total costs onsite (ILS PV)': total_costs_onsite_pv,
            'Total costs WWPS (ILS PV)': total_costs_wwps_all_nodes_pv,
            'Total costs (ILS PV)': total_costs_pv,
            'Costs - benefits (ILS PV)': total_costs_pv - total_benefits_pv,
            'Coverage (region) by WWTPs': coverage_region,
            'Coverage (catchment) by WWTPs': coverage_catchment,
            'Benefits/costs ratio': benefits_over_costs_ratio,
            'Onsite construction costs (ILS Investment)': onsite_inv_costs,
            'Onsite OeM costs (ILS/year)': onsite_oem_year,
            'Onsite OeM costs (total PV) ': pv_oem_onsite,
            'Benefits onsite treatment (connection fee) (ILS Investment)': benefit_connection_onsite_investment,
            'Benefits onsite treatment (sanitation fee) (ILS PV)': pv_fees_onsite,
            'Population supplied with onsite treatment (inhabitants)': onsite_pop,
            'Centralization degree Eggiman': cent_degree_eggiman,
            'Centralization degree Huang': dec_degree_huang,
            'Number activated nodes': data_dict['idx_node'].size,
            'Number WWTP': wwtp_mask_in_active.sum(),
            'Number WWPS': wwps_mask_in_active.sum(),
        }
    else:
        results_total = None

    return benefits_over_costs_ratio, coverage_catchment, results_total, results_nodes

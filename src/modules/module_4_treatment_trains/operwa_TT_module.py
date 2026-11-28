"""Treatment-train selection and scoring routines used in Operwas evaluations."""

import json
from typing import Tuple, List, Dict, Union, Any, Optional

import numpy as np
from src.modules.config import JSON_TP_TRAINS_PATH


import src.modules.module_4_treatment_trains.TT_knowledgebase_model as tt_kb

GENERATED_TRAINS: Dict[str, List[List[str]]] = {}
BEST_TRAIN_TEMPLATES: Dict[tuple[str, str], Optional[Dict[str, Any]]] = {}
TRAIN_SCORE_CACHE: Dict[tuple[str, ...], tuple[float, Dict[str, float]]] = {}
VALID_RE_USE_STANDARDS = [
    "Agricultural reuse standard",
    "Domestic non-potable reuse standard",
    "Urban reuse standard",
    "Environmental discharge standard ",  # Note the trailing space, ensure it's intentional
]

DECENTRALIZED = "Decentralized_Systems"
SEMI_CENTRALIZED = "Semi_centralized_systems"
ACTIVE_CENTRALIZATION_TYPE = None

INFO = 1
DEBUG = 2
VERBOSITY = INFO  # Or DEBUG for more prints


def dprint(arg: str):
    if VERBOSITY >= DEBUG:  # Changed to >= for flexibility
        print(arg)


def get_technology_data(tech_id: str) -> Optional[tt_kb.Technology]:  # Added None to Union
    """return the technology data"""
    global ACTIVE_CENTRALIZATION_TYPE
    if ACTIVE_CENTRALIZATION_TYPE is None:
        # dprint(f"Warning: ACTIVE_CENTRALIZATION_TYPE is not set in get_technology_data for {tech_id}")
        # Fallback or error handling might be needed if this is critical
        # For now, try to find it in any centralization type if not specified
        for cent_type_data in tt_kb.CENTRALIZATION_KEYED_TECHNOLOGY_DATA.values():
            if tech_id in cent_type_data:
                return cent_type_data.get(tech_id)
        return None  # Not found anywhere
    return tt_kb.CENTRALIZATION_KEYED_TECHNOLOGY_DATA.get(ACTIVE_CENTRALIZATION_TYPE, {}).get(
        tech_id
    )


def continue_train(prefix_multiplier: int, tech: tt_kb.Technology, train_text: str, current_train_list: List[str]) -> \
List[
    List[str]]:
    """
    Recursively continues building treatment trains.
    Args:
        prefix_multiplier: For debug printing indentation.
        tech: The current Technology object to extend from.
        train_text: The string representation of the train so far (for debugging).
        current_train_list: The list of technology IDs in the train so far.
    Returns:
        A list of completed treatment trains (each train is a list of tech IDs).
    """
    prefix = "=" * prefix_multiplier
    if prefix_multiplier > 25:  # Max recursion depth
        # dprint(prefix + "> Reached max configured depth for train")
        return []

    completed_trains: List[List[str]] = []
    extended_at_this_level = False

    assembly_rules = tech.assembly_rules
    # dprint(prefix + f" Continuing from '{tech.id}', Assembly Rules: {list(assembly_rules.keys())}")

    for next_tech_id, valid_here in assembly_rules.items():
        if valid_here == 0:  # Rule explicitly forbids this next tech
            continue

        # Prevent cycles by checking if next_tech_id is already in current_train_list
        if next_tech_id in current_train_list:
            # dprint(prefix + f" Cycle detected: '{next_tech_id}' already in train. Skipping.")
            continue

        next_tech_data = get_technology_data(next_tech_id)
        if next_tech_data is None:
            # dprint(prefix + f"> Tech data for next_tech '{next_tech_id}' not found. Skipping.")
            continue

        # Logic to skip "No_..." placeholder technologies if they are end points
        # This means if a "No_..." is chosen, the train effectively ends for that level.
        is_placeholder_end = (
                (next_tech_data.level == "preliminary_level" and next_tech_id == "Start") or
                (next_tech_data.level == "primary_level" and next_tech_id == "No_pri") or
                (next_tech_data.level == "secondary_level" and next_tech_id == "No_sec") or
                (next_tech_data.level == "tertiary_level" and next_tech_id == "No_ter") or
                (next_tech_data.level == "disinfection_level" and next_tech_id == "No_dis")
        )

        new_train_list = current_train_list + [next_tech_id]
        new_train_text = train_text + f" -> {next_tech_id}"
        # dprint(prefix + f"> Trying next: {next_tech_id}. Train: {new_train_text}")

        extended_at_this_level = True

        if is_placeholder_end and next_tech_id != "Start":  # "Start" is a special case, not an end placeholder
            pass  # Handled by recursive call; if "No_..." has no further assembly rules, it becomes a terminal train.

        # Recursively call continue_train
        # If next_tech_id is a "No_..." type, its assembly_rules should be empty or lead to termination.
        sub_trains = continue_train(prefix_multiplier + 1, next_tech_data, new_train_text, new_train_list)
        completed_trains.extend(sub_trains)

    # If no valid next technologies were found from this 'tech' (i.e., all assembly rules led to dead ends
    # or were invalid), then the current_train_list itself is a complete train.
    if not extended_at_this_level and current_train_list:  # and current_train_list ensures we don't add empty list if start_tech had no rules
        # dprint(prefix + f" No further extensions from '{tech.id}'. Finalizing train: {train_text}")
        # Only add if it's not just the "Start" node itself and it's a meaningful train
        if not (len(current_train_list) == 1 and current_train_list[0] == "Start"):
            completed_trains.append(current_train_list)

    return completed_trains


def build_trains(
        start_level_name: str, start_technology_ids: List[str], q_inf: float
) -> Union[tuple[bool, str, list[Any]], tuple[bool, None, list[list[str]]]]:
    """Builds trains of technologies based on q_inf for centralization type."""
    global ACTIVE_CENTRALIZATION_TYPE

    centralization_type_for_q_inf = None
    if 1 <= q_inf < 100:  # Adjusted to < 100 for decentralized as per typical interpretation
        centralization_type_for_q_inf = DECENTRALIZED
    elif q_inf >= 100:
        centralization_type_for_q_inf = SEMI_CENTRALIZED
    else:  # q_inf < 1 or invalid
        # dprint(f"q_inf of {q_inf} is not valid for train building (must be >= 1).")
        return False, f"q_inf of {q_inf} is not in a valid range (>=1).", []

    # dprint(f"For q_inf of {q_inf}, determined centralization type: {centralization_type_for_q_inf}")
    ACTIVE_CENTRALIZATION_TYPE = centralization_type_for_q_inf

    if ACTIVE_CENTRALIZATION_TYPE not in tt_kb.CENTRALIZATION_KEYED_TECHNOLOGY_DATA:
        # dprint(f"Centralization type '{ACTIVE_CENTRALIZATION_TYPE}' not found in tt_kb.CENTRALIZATION_KEYED_TECHNOLOGY_DATA.")
        return False, f"Technology data for centralization type '{ACTIVE_CENTRALIZATION_TYPE}' not found.", []

    # The TECHNOLOGIES dict seems to be structured by level first, then tech_id.
    # The start_level_name should directly access the level's technologies.
    level_specific_technologies = tt_kb.TECHNOLOGIES.get(start_level_name)
    if level_specific_technologies is None:
        # dprint(f"Start level '{start_level_name}' not found in tt_kb.TECHNOLOGIES data structure.")
        return False, f"Start level '{start_level_name}' not found.", []

    # dprint(f"=> Building trains starting with level '{start_level_name}' for {ACTIVE_CENTRALIZATION_TYPE} systems.")
    all_generated_trains: List[List[str]] = []

    for start_tech_id in start_technology_ids:
        # Get the specific Technology object using get_technology_data, which respects ACTIVE_CENTRALIZATION_TYPE
        start_tech_object = get_technology_data(start_tech_id)

        if start_tech_object is None:
            # dprint(f"Start technology '{start_tech_id}' not found in level '{start_level_name}' for current centralization type.")
            # Continue to next start_tech_id, or return error if all fail
            continue

        # dprint(f"==> Building trains starting with technology '{start_tech_id}' (Level: {start_tech_object.level})")

        initial_train_list = []
        initial_train_text = ""
        if start_tech_id != "Start":  # "Start" is a conceptual entry, not part of the train itself
            initial_train_list = [start_tech_id]
            initial_train_text = start_tech_id

        # Start recursion
        trains_from_this_start_tech = continue_train(3, start_tech_object, initial_train_text, initial_train_list)

        # dprint(f"==> Found {len(trains_from_this_start_tech)} trains starting with '{start_tech_id}'")
        all_generated_trains.extend(trains_from_this_start_tech)

    # Filter out empty trains if any were added (e.g. if "Start" led to no extensions)
    all_generated_trains = [train for train in all_generated_trains if train]
    # dprint(f"Total trains built before cleaning: {len(all_generated_trains)}")
    return True, None, all_generated_trains


def calculate_effluent_conc(
        train_tech_ids: List[str], pollutant_id: str
) -> Union[tuple[bool, str, None], tuple[bool, None, Union[Union[int, float], Any]]]:  # Return type float or None
    """
    Calculate effluent concentration for a given technology train and pollutant.
    C_eff_TT = C_inf * [(1-r1)*(1-r2)*...*(1-rn)]
    """
    pollutant = tt_kb.POLLUTANTS.get(pollutant_id)
    if pollutant is None:
        return False, f"Invalid pollutant ID '{pollutant_id}'", None

    c_inf = pollutant.c_inf
    cumulative_product_of_one_minus_removal = 1.0

    for tech_id in train_tech_ids:
        tech_data = get_technology_data(tech_id)  # Respects ACTIVE_CENTRALIZATION_TYPE
        if tech_data is None:
            return False, f"Train technology '{tech_id}' not found in technology data.", None

        removal_efficiency = tech_data.removal_efficiencies.get(pollutant_id)
        if removal_efficiency is None:
            # This means the technology has no defined removal for this pollutant. Assume 0 removal.
            # dprint(f"Warning: Removal efficiency for pollutant '{pollutant_id}' not found for technology '{tech_id}'. Assuming 0% removal.")
            removal_efficiency = 0.0

        if not (0 <= removal_efficiency <= 1):
            # dprint(f"Warning: Invalid removal efficiency {removal_efficiency} for {tech_id}, {pollutant_id}. Clamping to [0,1].")
            removal_efficiency = max(0.0, min(1.0, removal_efficiency))

        cumulative_product_of_one_minus_removal *= (1 - removal_efficiency)

    effluent_conc = c_inf * cumulative_product_of_one_minus_removal
    return True, None, effluent_conc


def data_clean_trains(raw_trains: List[List[str]]) -> List[List[str]]:  # Input is already List[List[str]]
    """
    Data clean trains of technologies.
    Original function took List[str] where each string was "A -> B -> C".
    Modified build_trains now returns List[List[str]], so this might just validate.
    """
    cleaned_trains: List[List[str]] = []
    for train_list in raw_trains:
        if not train_list:  # Skip empty lists if they somehow occur
            continue
        # Further cleaning could be added here if needed (e.g., removing specific placeholders if they shouldn't be costed)
        # For now, assume build_trains produces valid lists of tech IDs.
        cleaned_trains.append(train_list)
    return cleaned_trains


def screen_trains_by_reuse_standard(
        trains_as_lists: List[List[str]], reuse_standard_data: Dict[str, float]  # Value is c_eff target
) -> Tuple[List[List[str]], List[Dict[str, float]]]:  # Returns valid trains and their effluent concentrations
    """
    Filters trains based on whether their effluent concentrations meet the reuse standard.
    """
    # dprint(f"Screening {len(trains_as_lists)} trains by reuse standard...")
    valid_trains_passing_standard: List[List[str]] = []
    effluent_concentrations_for_valid_trains: List[Dict[str, float]] = []

    for train_list in trains_as_lists:
        if not train_list: continue  # Skip empty trains

        passes_all_pollutants = True
        current_train_effluents: Dict[str, float] = {}

        for pollutant_id_in_standard, target_c_eff in reuse_standard_data.items():
            # Calculate the effluent concentration of this train for this pollutant
            calculated_ok, reason, train_c_eff_for_pollutant = calculate_effluent_conc(
                train_list, pollutant_id_in_standard
            )

            if not calculated_ok:
                # dprint(f"Could not calculate effluent for train {' -> '.join(train_list)} for pollutant {pollutant_id_in_standard}: {reason}. Train fails standard.")
                passes_all_pollutants = False
                break

            current_train_effluents[pollutant_id_in_standard] = train_c_eff_for_pollutant

            if train_c_eff_for_pollutant > target_c_eff['c_eff']:
                ## print(f"Train {' -> '.join(train_list)} fails for {pollutant_id_in_standard}: Effluent {train_c_eff_for_pollutant:.2f} > Standard {target_c_eff:.2f}")
                passes_all_pollutants = False
                break

        if passes_all_pollutants:
            valid_trains_passing_standard.append(train_list)
            effluent_concentrations_for_valid_trains.append(current_train_effluents)
            # dprint(f"Train {' -> '.join(train_list)} PASSED standard. Effluents: {current_train_effluents}")

    # dprint(f"Screening complete. {len(valid_trains_passing_standard)} trains passed.")
    return valid_trains_passing_standard, effluent_concentrations_for_valid_trains


def calculate_land_requirement(
        train_tech_ids: List[str], q_inf: float, unit_cost_of_land: float
) -> Union[tuple[bool, str, None], tuple[bool, None, dict[str, Union[Union[float, int], Any]]]]:
    """
    Calculates land requirement (m2) and land requirement cost (ILS) for a TT.
    Land_requirement of UP_i = l1 * Qinf^l2 (result in ha)
    Land_requirement of TT = 1.15 * Sum(Land_req of UPs in TT) (converted to m2)
    Cost of land of _TT = Land_requirement_m2 * unit_land_cost_ils_m2
    """
    total_land_requirement_ha = 0.0
    for tech_id in train_tech_ids:
        tech_data = get_technology_data(tech_id)
        if tech_data is None:
            return False, f"Train technology '{tech_id}' not found in technology data for land calculation.", None

        l1 = tech_data.land_requirement_coefficient.get("l1")
        l2 = tech_data.land_requirement_coefficient.get("l2")
        if l1 is None or l2 is None:
            # dprint(f"Warning: Land requirement coeffs (l1, l2) not found for '{tech_id}'. Assuming 0 area.")
            # return False, f"Land requirement coefficients not found for technology '{tech_id}'", None
            continue  # Skip this tech's land area, or assume 0

        # Land requirement for this UP in hectares
        land_req_up_ha = l1 * (q_inf ** l2) if q_inf > 0 else 0
        total_land_requirement_ha += land_req_up_ha

    # Total TT land requirement with 15% auxiliary, converted from ha to m2
    total_land_requirement_m2 = (1.15 * total_land_requirement_ha) * 10000  # 1 ha = 10,000 m2

    land_requirement_total_cost_ils = total_land_requirement_m2 * unit_cost_of_land

    return True, None, {
        "land_requirement_m2": total_land_requirement_m2,  # Total area in m2
        "land_requirement_cost": land_requirement_total_cost_ils,  # Total cost in ILS
    }


def calculate_capital_cost(  # This is Investment Cost
        train_tech_ids: List[str], q_inf: float, exchange_rate: [float]
) -> Union[tuple[bool, str, None], tuple[bool, None, Union[float, Any]]]:
    """
    Calculate capital cost (Investment Cost) for a given technology train in ILS.
    C_cap_UP_i = c1 * Qinf^c2 (USD2006)
    C_cap_TT = Sum(C_cap_UP_i) (USD2006)
    Convert to ILS using exchange_rate.
    """
    capital_cost_usd2006 = 0.0
    for tech_id in train_tech_ids:
        tech_data = get_technology_data(tech_id)
        if tech_data is None:
            return False, f"Train technology '{tech_id}' not found for capital cost.", None

        c1 = tech_data.capital_cost_coefficients.get("c1")
        c2 = tech_data.capital_cost_coefficients.get("c2")
        if c1 is None or c2 is None:
            # dprint(f"Warning: Capital cost coeffs (c1,c2) not found for '{tech_id}'. Assuming 0 cost.")
            continue

        capital_cost_up_usd2006 = c1 * (q_inf ** c2) if q_inf > 0 else 0
        capital_cost_usd2006 += capital_cost_up_usd2006

    capital_cost_ils = capital_cost_usd2006
    if exchange_rate is not None and exchange_rate > 0:
        capital_cost_ils = capital_cost_usd2006 * exchange_rate
    # else:
    # dprint(f"Warning: Exchange rate not provided or invalid for capital cost. Result in USD2006 equivalent.")

    return True, None, capital_cost_ils  # This is total investment cost in ILS


def calculate_operational_cost(  # This is O&M (non-energy) Present Value
        train_tech_ids: List[str], q_inf: float, exchange_rate: [float], annuity_factor: float
) -> Union[tuple[bool, str, None], tuple[bool, None, Union[float, Any]]]:
    """
    Calculate Present Value of Operational & Maintenance (O&M) costs (excluding energy) for a TT in ILS.
    C_om_UP_i = m1 * Qinf^m2 (USD2006/year)
    C_om_TT_annual_usd = Sum(C_om_UP_i) (USD2006/year)
    Convert to ILS/year using exchange_rate.
    Convert to Present Value using annuity_factor.
    """
    om_cost_annual_usd2006 = 0.0
    for tech_id in train_tech_ids:
        tech_data = get_technology_data(tech_id)
        if tech_data is None:
            return False, f"Train technology '{tech_id}' not found for O&M cost.", None

        m1 = tech_data.om_coefficients.get("m1")
        m2 = tech_data.om_coefficients.get("m2")
        if m1 is None or m2 is None:
            # dprint(f"Warning: O&M coeffs (m1,m2) not found for '{tech_id}'. Assuming 0 cost.")
            continue

        om_cost_up_annual_usd2006 = m1 * (q_inf ** m2) if q_inf > 0 else 0
        om_cost_annual_usd2006 += om_cost_up_annual_usd2006

    om_cost_annual_ils = om_cost_annual_usd2006
    if exchange_rate is not None and exchange_rate > 0:
        om_cost_annual_ils = om_cost_annual_usd2006 * exchange_rate
    # else:
    # dprint("Warning: Exchange rate not provided for O&M cost. Annual result in USD2006 equivalent before PV.")

    # Present Worth of O&M Cost (ILS)
    om_cost_pv_ils = om_cost_annual_ils * annuity_factor if annuity_factor > 0 else om_cost_annual_ils  # if annuity factor is 0, implies 1 year or error
    return True, None, om_cost_pv_ils


def calculate_energy_cost_pv(  # Renamed to clarify it's PV
        train_tech_ids: List[str], q_inf: float, unit_cost_of_energy_ils_kwh: float, annuity_factor: float
) -> Union[tuple[bool, str, None], tuple[bool, None, Union[float, Any]]]:
    """
    Calculates Present Value of Energy costs for a TT in ILS.
    E_consump_UP_i = e1 * Qinf^e2 (kWh/year)
    E_consump_TT_annual_kwh = Sum(E_consump_UP_i) (kWh/year)
    E_cost_TT_annual_ils = E_consump_TT_annual_kwh * unit_cost_of_energy_ils_kwh (ILS/year)
    Convert to Present Value using annuity_factor.
    """
    energy_consumption_annual_kwh = 0.0
    for tech_id in train_tech_ids:
        tech_data = get_technology_data(tech_id)
        if tech_data is None:
            return False, f"Train technology '{tech_id}' not found for energy calculation.", None

        e1 = tech_data.energy_requirement_coefficient.get("e1")
        e2 = tech_data.energy_requirement_coefficient.get("e2")
        if e1 is None or e2 is None:
            # dprint(f"Warning: Energy coeffs (e1,e2) not found for '{tech_id}'. Assuming 0 energy.")
            continue

        energy_up_annual_kwh = e1 * (q_inf ** e2) if q_inf > 0 else 0
        energy_consumption_annual_kwh += energy_up_annual_kwh

    energy_cost_annual_ils = energy_consumption_annual_kwh * unit_cost_of_energy_ils_kwh

    energy_cost_pv_ils = energy_cost_annual_ils * annuity_factor if annuity_factor > 0 else energy_cost_annual_ils
    return True, None, energy_cost_pv_ils


def life_cycle_cost_pv(  # Renamed to clarify it's PV based
        train_tech_ids: List[str],
        q_inf: float,
        cost_data: tt_kb.CostData,
        # Contains DR, N, exchange_rate, unit_land_cost, unit_energy_cost, annuity_factor, crf
) -> Union[tuple[bool, Any, None, None], tuple[bool, None, Any, dict[str, Any]]]:
    """
    Calculates the total Present Value Life Cycle Cost (LCC_PV) of a treatment train.
    LCC_PV = CapitalCost_Inv + LandCost_Inv + OpCost_PV + EnergyCost_PV (all in ILS)
    Returns: (success_flag, reason, total_lcc_pv, dictionary_of_cost_components_pv)
    """
    # Capital Cost (Investment, ILS)
    calc_ok_cap, reason_cap, capital_cost_ils = calculate_capital_cost(
        train_tech_ids, q_inf, cost_data.exchange_rate)
    if not calc_ok_cap: return False, reason_cap, None, None

    # Land Requirement Cost (Investment, ILS)
    calc_ok_land, reason_land, land_details_dict = calculate_land_requirement(
        train_tech_ids, q_inf, cost_data.unit_cost_of_land)
    if not calc_ok_land: return False, reason_land, None, None
    land_requirement_cost_ils = land_details_dict["land_requirement_cost"]
    land_area_m2 = land_details_dict["land_requirement_m2"]

    # Operational Cost (Present Value, ILS)
    calc_ok_op, reason_op, operational_cost_pv_ils = calculate_operational_cost(
        train_tech_ids, q_inf, cost_data.exchange_rate, cost_data.annuity_factor)
    if not calc_ok_op: return False, reason_op, None, None

    # Energy Cost (Present Value, ILS)
    calc_ok_en, reason_en, energy_cost_pv_ils = calculate_energy_cost_pv(
        train_tech_ids, q_inf, cost_data.unit_cost_of_energy, cost_data.annuity_factor)
    if not calc_ok_en: return False, reason_en, None, None

    total_life_cycle_cost_pv = (
            capital_cost_ils +
            land_requirement_cost_ils +
            operational_cost_pv_ils +
            energy_cost_pv_ils
    )

    costs_dictionary = {
        "capital_cost": capital_cost_ils,  # Investment
        "land_requirement_cost": land_requirement_cost_ils,  # Investment
        "land_area_m2": land_area_m2,  # Info
        "operational_cost": operational_cost_pv_ils,  # PV
        "energy_cost": energy_cost_pv_ils,  # PV
        "total_lcc_pv": total_life_cycle_cost_pv  # PV
    }
    return True, None, total_life_cycle_cost_pv, costs_dictionary


def calculate_annualized_treatment_cost_and_unit_cost(  # Renamed for clarity
        train_tech_ids: List[str],
        q_inf: float,
        cost_data: tt_kb.CostData,
) -> Union[tuple[bool, Any, None, None], tuple[
    bool, None, Union[float, Any], Any]]:  # Returns Unit Cost and the full cost dict
    """
    Calculates:
    1. Total LCC_PV (using life_cycle_cost_pv)
    2. Annualized Capital Cost (ACC) = LCC_PV * CRF (ILS/year)
    3. Unit Cost of treatment = ACC / (Qinf_m3_day * 365_days_year) (ILS/m3)
    Returns the Unit Cost (ILS/m3) and an updated dictionary with all cost components.
    """
    calc_ok_lcc, reason_lcc, total_lcc_pv, costs_dict_pv = life_cycle_cost_pv(
        train_tech_ids, q_inf, cost_data)
    if not calc_ok_lcc:
        return False, reason_lcc, None, None

    annualized_total_cost_ils_year = total_lcc_pv * cost_data.crf if cost_data.crf > 0 else 0  # ACC

    unit_cost_of_treatment_ils_m3 = 0.0
    if q_inf > 0:
        unit_cost_of_treatment_ils_m3 = annualized_total_cost_ils_year / (q_inf * 365)

    # Add these to the dictionary
    costs_dict_pv["annualized_total_cost"] = annualized_total_cost_ils_year  # ILS/year
    costs_dict_pv["unit_treatment_cost"] = unit_cost_of_treatment_ils_m3  # ILS/m3

    return True, None, unit_cost_of_treatment_ils_m3, costs_dict_pv


# --- Scoring Functions (Technical, Environmental, Economic) ---
def _calculate_generic_scores(
        train_tech_ids: List[str], score_category_key: str, normalize_positive: bool
) -> Union[tuple[bool, None, dict[Any, Any]], tuple[bool, str, dict[Any, Any]], tuple[bool, None, dict[str, float]]]:
    """Helper for calculating normalized scores for a category."""
    sum_of_scores_per_criterion: Dict[str, int] = {}
    count_of_scores_per_criterion: Dict[str, int] = {}  # To average if a tech doesn't have a score for a criterion

    # Assume all criteria are present in the first tech for initialization, or define them statically
    # This is a bit fragile if not all techs have all score keys.
    # It's better if the score criteria are predefined.
    # For now, let's build criteria list dynamically.
    all_criteria_keys_in_category = set()

    for tech_id in train_tech_ids:
        tech_data = get_technology_data(tech_id)
        if tech_data is None: return False, f"Tech '{tech_id}' not found for scoring.", {}

        scores_for_this_tech_category = getattr(tech_data, score_category_key, {})
        if not scores_for_this_tech_category:  # If empty dict or None
            # dprint(f"Warning: No scores in category '{score_category_key}' for tech '{tech_id}'.")
            continue

        for criterion_key, score_value in scores_for_this_tech_category.items():
            all_criteria_keys_in_category.add(criterion_key)
            sum_of_scores_per_criterion[criterion_key] = sum_of_scores_per_criterion.get(criterion_key, 0) + score_value
            count_of_scores_per_criterion[criterion_key] = count_of_scores_per_criterion.get(criterion_key, 0) + 1

    normalized_scores: Dict[str, float] = {}
    if not train_tech_ids or not all_criteria_keys_in_category:  # Avoid division by zero if no techs or no criteria
        return True, None, {}  # Return empty scores

    num_techs_in_train = len(train_tech_ids)

    for criterion_key in all_criteria_keys_in_category:
        total_score_for_criterion = sum_of_scores_per_criterion.get(criterion_key, 0)
        # Average score for this criterion across techs that have it (or all techs if all have it)
        # The original code divides by len(train_tech_ids), implying all techs contribute (even if 0).
        average_raw_score = total_score_for_criterion / num_techs_in_train

        # Normalize: score is 0-3. Normalized score is 0-1.
        # (1/3) * average_raw_score gives a value from 0 to 1 if max score is 3.
        normalized_value = (1.0 / 3.0) * average_raw_score

        if normalize_positive:  # Higher is better
            normalized_scores[criterion_key] = normalized_value
        else:  # Lower is better (e.g., impact, land requirement as a score)
            normalized_scores[criterion_key] = 1.0 - normalized_value

    return True, None, normalized_scores


def calculate_technical_scores(train_tech_ids: List[str]) -> Tuple[bool, str, Dict[str, float]]:
    return _calculate_generic_scores(train_tech_ids, "technical_evaluation_scores", normalize_positive=True)


def calculate_environmental_scores(train_tech_ids: List[str]) -> Tuple[bool, str, Dict[str, float]]:
    return _calculate_generic_scores(train_tech_ids, "environmental_evaluation_scores", normalize_positive=False)


def calculate_economic_scores(train_tech_ids: List[str]) -> Tuple[bool, str, Dict[str, float]]:
    # Note: "Cost of treatment" is listed as a criterion with weight.
    # This function calculates scores based on predefined economic criteria in JSON.
    # The actual "Cost of treatment" (ILS/m3) is calculated separately.
    # If "Cost of treatment" is one of the JSON-based economic scores, it's handled here.
    # If it's meant to be the calculated ILS/m3, it needs to be incorporated differently into overall score.
    return _calculate_generic_scores(train_tech_ids, "economic_evaluation_scores", normalize_positive=False)


def get_score_weights_from_user() -> Dict[str, float]:
    # These weights should sum to 1 or 100 for easy interpretation.
    # The user provides these. Example values:
    return {
        "Reliability": 14,
        "Ease to upgrade": 3,
        "Adaptability to varying flow": 5,
        "Adaptability to varying quality": 8,
        "Ease of O & M": 4,
        "Ease of construction": 3.5,
        "Ease of demonstration": 1.5,  # This was "Ease of demonstration"
        "Power demand": 10,
        "Chemical demand": 2,
        "Odor generation": 4,
        "Impact on ground water": 6,  # This was "Impact on ground water"
        "Land requirement": 14,  # This score is for "Land Requirement" as a criterion, not the m2 value
        "Cost of treatment": 20,  # This score is for "Cost of Treatment" as a criterion, not the ILS/m3 value
        "sludge production": 5,  # This was "sludge production"
    }


def calculate_overall_score(
        train_tech_ids: List[str],
        # Optional: Pass calculated unit_treatment_cost_ils_m3 if "Cost of treatment" weight applies to it.
        # unit_treatment_cost_ils_m3: float
) -> Union[tuple[bool, str, None, None], tuple[bool, str, float, dict[Any, Any]], tuple[
    bool, None, Union[float, Any], dict[Any, Any]]]:
    """
    Calculates the overall weighted score for a treatment train.
    """
    calc_ok_tech, reason_tech, tech_scores = calculate_technical_scores(train_tech_ids)
    if not calc_ok_tech: return False, reason_tech, None, None

    calc_ok_env, reason_env, env_scores = calculate_environmental_scores(train_tech_ids)
    if not calc_ok_env: return False, reason_env, None, None

    calc_ok_eco, reason_eco, eco_scores = calculate_economic_scores(train_tech_ids)
    if not calc_ok_eco: return False, reason_eco, None, None

    # Combine all normalized scores into one dictionary
    all_normalized_scores = {**tech_scores, **env_scores, **eco_scores}

    weights = get_score_weights_from_user()

    weighted_score_sum = 0.0
    total_weight_sum = 0.0

    for criterion_name, normalized_score_value in all_normalized_scores.items():
        weight = weights.get(criterion_name)
        if weight is None:
            # dprint(f"Warning: No weight found for criterion '{criterion_name}'. Skipping in overall score.")
            continue
        weighted_score_sum += weight * normalized_score_value
        total_weight_sum += weight

    # TODO: Incorporate actual calculated "Cost of treatment (ILS/m3)" and "Land Requirement (m2)"
    # if their weights are meant to apply to these quantitative values rather than qualitative scores.
    # This would require normalizing these quantitative values across all feasible trains.
    # For now, assuming weights apply to the 0-1 normalized scores from JSON.

    if total_weight_sum == 0:
        # dprint("Warning: Total weight sum is zero. Cannot calculate overall score.")
        return True, "Total weight sum is zero", 0.0, all_normalized_scores  # Or None for score

    overall_normalized_score = weighted_score_sum / total_weight_sum

    return True, None, overall_normalized_score, all_normalized_scores


def sort_trains(
        trains_as_lists: List[List[str]],  # List of [tech_id_1, tech_id_2, ...]
        effluent_concentrations_for_trains: List[Dict[str, float]],  # Parallel list
        q_inf: float,
        cost_data_obj: tt_kb.CostData,  # Already initialized CostData object
        sort_key="score",  # "score" or "cost" (unit_treatment_cost)
) -> List[Dict[str, Union[str, float, List[str], Dict]]]:  # More specific return type
    """
    Sorts feasible trains by either 'cost' (unit treatment cost ILS/m3) or 'score' (overall weighted score).
    Adds cost and score information to each train dictionary.
    """
    # dprint(f"Sorting {len(trains_as_lists)} trains based on '{sort_key}'.")
    trains_with_details = []

    for i, train_list_ids in enumerate(trains_as_lists):
        eff_conc_this_train = effluent_concentrations_for_trains[i]
        display_train_str = " -> ".join(train_list_ids)

        # Calculate costs (including unit cost)
        calc_ok_cost, reason_cost, unit_treat_cost, full_costs_dict = calculate_annualized_treatment_cost_and_unit_cost(
            train_list_ids, q_inf, cost_data_obj
        )
        if not calc_ok_cost:
            # dprint(f"Cost calculation failed for train {display_train_str}: {reason_cost}. Skipping.")
            unit_treat_cost = float('inf')  # Penalize heavily if cost calc fails
            full_costs_dict = {}  # Empty dict

        # Calculate scores
        calc_ok_score, reason_score, overall_score, individual_scores_dict = calculate_overall_score(
            train_list_ids
        )
        if not calc_ok_score:
            # dprint(f"Score calculation failed for train {display_train_str}: {reason_score}. Assigning low score.")
            overall_score = -float('inf')  # Penalize heavily
            individual_scores_dict = {}

        trains_with_details.append({
            "display_train": display_train_str,
            "train_ids_list": train_list_ids,
            "unit_treatment_cost_ils_m3": unit_treat_cost,
            "overall_score": overall_score,
            "all_costs_details_pv_and_annual": full_costs_dict,  # Contains LCC_PV, ACC, unit cost, and components
            "all_scores_details_normalized": individual_scores_dict,
            "effluent_concentrations": eff_conc_this_train,
        })

    # Sort the trains
    # For 'cost', lower is better. For 'score', higher is better.
    reverse_sort = True if sort_key == "score" else False
    try:
        sorted_trains_detailed = sorted(
            trains_with_details,
            key=lambda k: k.get(sort_key, 0 if reverse_sort else float('inf')),  # Default for missing key
            reverse=reverse_sort
        )
    except TypeError as e:
        # dprint(f"Error during sorting on key '{sort_key}': {e}. Returning unsorted list.")
        # This can happen if a 'cost' is None or not comparable.
        sorted_trains_detailed = trains_with_details

    # Debug print top N trains
    # num_to_print = min(5, len(sorted_trains_detailed))
    # dprint(f"\nTop {num_to_print} trains after sorting by '{sort_key}':")
    # for rank, train_detail in enumerate(sorted_trains_detailed[:num_to_print]):
    #     dprint(f" Rank {rank+1}: {train_detail['display_train']}, {sort_key.capitalize()}: {train_detail.get(sort_key):.4f}")
    #     if VERBOSITY >= DEBUG: # Print full details only in debug
    #         dprint(json.dumps(train_detail, indent=2, default=str))

    return sorted_trains_detailed




def _centralization_type_for_flow(q_inf: float) -> Optional[str]:
    """Return the centralization type used by the knowledge base for a given flow."""
    if q_inf is None or q_inf < 1:
        return None
    if q_inf < 100:
        return DECENTRALIZED
    return SEMI_CENTRALIZED


def _representative_flow_for_centralization(centralization_type: str) -> float:
    """Return a representative flow inside the centralization class.

    Train generation depends only on whether the flow is interpreted as decentralized
    or semi-centralized. Screening and MCDA scoring are otherwise flow-independent,
    so we can safely generate a template once per (centralization, reuse standard)
    pair and later materialize site-specific costs for the selected best train.
    """
    if centralization_type == DECENTRALIZED:
        return 50.0
    return 200.0


def _score_train_cached(train_ids: List[str]) -> tuple[float, Dict[str, float]]:
    """Return the cached MCDA score details for a train."""
    cache_key = tuple(train_ids)
    cached = TRAIN_SCORE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    calc_ok_score, _reason_score, overall_score, individual_scores_dict = calculate_overall_score(train_ids)
    if not calc_ok_score:
        overall_score = -float('inf')
        individual_scores_dict = {}

    cached = (overall_score, individual_scores_dict)
    TRAIN_SCORE_CACHE[cache_key] = cached
    return cached


def _best_train_template_for(centralization_type: str, reuse_standard_name: str) -> Optional[Dict[str, Any]]:
    """Return the best train template for a centralization/reuse pair.

    The returned template deliberately excludes land- and flow-specific cost values.
    Those are computed later for each WWTP site using the selected template.
    """
    global ACTIVE_CENTRALIZATION_TYPE

    cache_key = (centralization_type, reuse_standard_name)
    cached = BEST_TRAIN_TEMPLATES.get(cache_key)
    if cache_key in BEST_TRAIN_TEMPLATES:
        return cached

    representative_q_inf = _representative_flow_for_centralization(centralization_type)
    built_ok, _reason_build, raw_trains_as_lists = build_trains(
        start_level_name="preliminary_level",
        start_technology_ids=["Start"],
        q_inf=representative_q_inf,
    )
    if not built_ok or not raw_trains_as_lists:
        BEST_TRAIN_TEMPLATES[cache_key] = None
        return None

    cleaned_trains_lists = data_clean_trains(raw_trains_as_lists)
    if not cleaned_trains_lists:
        BEST_TRAIN_TEMPLATES[cache_key] = None
        return None

    target_effluent_data_for_standard = tt_kb.RE_USE_STANDARDS.get(reuse_standard_name)
    if target_effluent_data_for_standard is None:
        BEST_TRAIN_TEMPLATES[cache_key] = None
        return None

    ACTIVE_CENTRALIZATION_TYPE = centralization_type
    feasible_trains_lists, effluent_concs_for_feasible_trains = screen_trains_by_reuse_standard(
        cleaned_trains_lists,
        target_effluent_data_for_standard,
    )
    if not feasible_trains_lists:
        BEST_TRAIN_TEMPLATES[cache_key] = None
        return None

    best_template: Optional[Dict[str, Any]] = None
    best_score = -float('inf')

    for train_ids, eff_conc in zip(feasible_trains_lists, effluent_concs_for_feasible_trains):
        overall_score, score_details = _score_train_cached(train_ids)
        if overall_score > best_score:
            best_score = overall_score
            best_template = {
                "display_train": " -> ".join(train_ids),
                "train_ids_list": train_ids,
                "overall_score": overall_score,
                "all_scores_details_normalized": score_details,
                "effluent_concentrations": eff_conc,
            }

    BEST_TRAIN_TEMPLATES[cache_key] = best_template
    return best_template


def _materialize_best_train_for_site(
    train_template: Dict[str, Any],
    q_inf: float,
    unit_land_cost_ils_m2: float,
    centralization_type: str,
) -> Optional[Dict[str, Any]]:
    """Attach site-specific cost information to a cached train template."""
    global ACTIVE_CENTRALIZATION_TYPE

    ACTIVE_CENTRALIZATION_TYPE = centralization_type
    cost_data_for_scenario = tt_kb.get_cost_data(unit_land_cost_ils_m2)
    train_ids = train_template["train_ids_list"]

    calc_ok_cost, _reason_cost, unit_treat_cost, full_costs_dict = calculate_annualized_treatment_cost_and_unit_cost(
        train_ids,
        q_inf,
        cost_data_for_scenario,
    )
    if not calc_ok_cost:
        unit_treat_cost = float('inf')
        full_costs_dict = {}

    return {
        **train_template,
        "unit_treatment_cost_ils_m3": unit_treat_cost,
        "all_costs_details_pv_and_annual": full_costs_dict,
    }


def _map_alice_type_to_reuse_standard(alice_type_str_site: str) -> Optional[str]:
    """Map Operwas treatment/reuse labels to the knowledge-base reuse standard."""
    if alice_type_str_site == "cas with agr. reuse":
        return "Agricultural reuse standard"
    if alice_type_str_site == "mbr with urb. reuse":
        return "Urban reuse standard"
    if alice_type_str_site == "mbr with no reuse":
        return "Environmental discharge standard"
    return None


def generate_trains_with(q_inf: float, reuse_standard_name: str, unit_land_cost_ils_m2: float):
    """
    Main function to generate, screen, and sort treatment trains for a specific scenario.
    Stores the best train (and potentially others) in the global GENERATED_TRAINS.
    """
    global GENERATED_TRAINS  # RE_USE_STANDARDS
    # dprint(f"\n--- Generating trains for Q_inf={q_inf}, Reuse='{reuse_standard_name}', LandCost={unit_land_cost_ils_m2} ---")

    # 1. Build initial set of trains (List[List[str]])
    # "Start" is a conceptual node in the knowledge base to begin train generation.
    built_ok, reason_build, raw_trains_as_lists = build_trains(
        start_level_name="preliminary_level",  # As per original logic
        start_technology_ids=["Start"],  # As per original logic
        q_inf=q_inf,
    )
    if not built_ok:
        # dprint(f"Train building failed: {reason_build}")
        GENERATED_TRAINS[f"{q_inf}_{reuse_standard_name}"] = []  # Store empty list for this combo
        return
    # dprint(f"Raw trains built: {len(raw_trains_as_lists)}")

    # 2. Data Cleaning (optional, if build_trains is robust)
    cleaned_trains_lists = data_clean_trains(raw_trains_as_lists)  # Currently a pass-through
    # dprint(f"Cleaned trains: {len(cleaned_trains_lists)}")
    if not cleaned_trains_lists:
        GENERATED_TRAINS[f"{q_inf}_{reuse_standard_name}"] = []
        return

    # 3. Get the specific reuse standard data (target effluent concentrations)
    target_effluent_data_for_standard = tt_kb.RE_USE_STANDARDS.get(reuse_standard_name)
    if target_effluent_data_for_standard is None:
        # dprint(f"Reuse standard '{reuse_standard_name}' data not found in knowledge base. Cannot screen.")
        GENERATED_TRAINS[f"{q_inf}_{reuse_standard_name}"] = []
        return

    # 4. Screen trains by the reuse standard
    feasible_trains_lists, effluent_concs_for_feasible_trains = screen_trains_by_reuse_standard(
        cleaned_trains_lists, target_effluent_data_for_standard
    )
    # dprint(f"Trains feasible for '{reuse_standard_name}': {len(feasible_trains_lists)}")
    if not feasible_trains_lists:
        GENERATED_TRAINS[f"{q_inf}_{reuse_standard_name}"] = []
        return

    # 5. Prepare CostData object (using globally set N, DR, UnitEnergyCost from Alice's usin)
    cost_data_for_scenario = tt_kb.get_cost_data(unit_land_cost_ils_m2)  # unit_land_cost is scenario specific

    # 6. Sort feasible trains (e.g., by 'score' or 'cost')
    # The sort_key can be made a parameter or configured globally if needed.
    # Defaulting to "score" as per original file's lambda in sort_trains.
    # For LCA, it would be "unit_treatment_cost_ils_m3" (or a similar key for total LCC_PV).
    # The original sort_trains had sort_key="cost" which mapped to unit_treatment_cost.
    # Let's use "overall_score" for MCDA, and "unit_treatment_cost_ils_m3" for LCA.
    # This needs to be configurable. For now, let's stick to 'score' to match original intent.
    # TODO: Make sort_key configurable for LCA vs MCDA.

    # Original file used sort_key="score" with reverse=True (higher score is better)
    # If using "cost", reverse should be False (lower cost is better)
    # The sort_trains function now handles reverse based on the key.

    sorted_trains_with_all_details = sort_trains(
        feasible_trains_lists,
        effluent_concs_for_feasible_trains,
        q_inf,
        cost_data_for_scenario,
        sort_key="overall_score"  # Example: MCDA approach
        # sort_key="unit_treatment_cost_ils_m3" # Example: LCA approach
    )
    # dprint(f"Trains sorted: {len(sorted_trains_with_all_details)}")

    # Store all sorted trains with their details for this scenario
    GENERATED_TRAINS[f"{q_inf}_{reuse_standard_name}"] = sorted_trains_with_all_details

    # if sorted_trains_with_all_details:
    # dprint(f"Best train for Q_inf={q_inf}, Reuse='{reuse_standard_name}': {sorted_trains_with_all_details[0]['display_train']}")
    # if VERBOSITY >= DEBUG:
    # dprint("Full details of best train:")
    # dprint(json.dumps(sorted_trains_with_all_details[0], indent=2, default=str))
    # else:
    # dprint(f"No trains remained after sorting for Q_inf={q_inf}, Reuse='{reuse_standard_name}'.")


def get_best_train(q_inf: float, reuse_standard_name: str) -> Union[
    tuple[bool, str, None], tuple[bool, Any, list[str]]]:
    """
    Retrieves the best train (first in the sorted list) for a given q_inf and reuse_standard.
    The 'best' depends on how trains were sorted in generate_trains_with (e.g., by score or cost).
    """
    global GENERATED_TRAINS, VALID_RE_USE_STANDARDS
    if reuse_standard_name not in VALID_RE_USE_STANDARDS:
        # dprint(f"Invalid reuse standard name '{reuse_standard_name}' in get_best_train.")
        return False, f"Invalid reuse standard: {reuse_standard_name}", None

    scenario_key = f"{q_inf}_{reuse_standard_name}"
    sorted_trains_for_scenario = GENERATED_TRAINS.get(scenario_key)

    if sorted_trains_for_scenario is None:
        # dprint(f"Train data for scenario '{scenario_key}' not pre-generated. Call generate_trains_with first.")
        return False, f"Trains not generated for {scenario_key}", None
    if not sorted_trains_for_scenario:  # Empty list
        # dprint(f"No valid trains found for scenario '{scenario_key}'.")
        return False, f"No trains found for {scenario_key}", None

    best_train_details = sorted_trains_for_scenario[0]  # The first one is the "best" by the sort criteria

    # The 'constituent_costs' key was in the original structure passed to to_v1_cost_array
    # Now, the 'best_train_details' dictionary contains 'all_costs_details_pv_and_annual'
    # and other relevant info. We should return the whole 'best_train_details' dictionary.
    # The 'display_train' string is also useful.

    display_train_str = best_train_details.get("display_train", "N/A")
    # dprint(f"Best train for {scenario_key}: {display_train_str}")

    # Return the entire dictionary of the best train, which includes costs, scores, etc.
    return True, display_train_str, best_train_details


# --- Main Entry Points for Integration with operwa_library_Alice ---

# Global variable to cache results from run_treatment_module_integration if needed, though
# operwa_library_Alice seems to call it per evaluation.
# For efficiency, if Join_Calcul is called multiple times with the same WWTP flows
# and types within one optimization step (unlikely with Platypus), caching could help.
# However, GENERATED_TRAINS already caches the train generation.

# TREATMENT_MODULE_RESULTS_CACHE: Dict[str, List[Optional[Dict]]] = {}


def run_integration(q_infs: np.ndarray,
                    unit_land_costs_ils_m2: np.ndarray,
                    reuse_standards_for_qinfs: List[str]):
    """Pre-warm the best-train template cache for the active evaluation.

    The heavy part of Module 4 is train generation, screening, and MCDA scoring.
    Those steps depend only on the centralization type implied by the flow and the
    reuse standard, not on the exact flow or land price. This function therefore
    caches one best template per unique (centralization_type, reuse_standard)
    combination needed by the current solution.
    """
    try:
        tt_kb.load_technology_data()
        if not tt_kb.CONFIG_LOADED:
            print(
                "ERROR in operwa_TT_module.run_integration: Technology data not loaded. Call load_technology_data first.")
            return

        scenarios = set()
        for q, reuse_std in zip(q_infs, reuse_standards_for_qinfs):
            centralization_type = _centralization_type_for_flow(float(q))
            if centralization_type is None or reuse_std is None:
                continue
            scenarios.add((centralization_type, reuse_std))

        for centralization_type, reuse_std in scenarios:
            _best_train_template_for(centralization_type, reuse_std)

    except Exception as e:
        print(f"Error during operwa_TT_module.run_integration (template pre-generation): {e}")
        import traceback
        traceback.print_exc()



def run_treatment_module_integration(
        wwtp_flows_q_inf: np.ndarray,
        alice_mapped_reuse_type_strings: np.ndarray,
        unit_land_costs_ils_m2: np.ndarray,
) -> List[Optional[Dict]]:
    """Return the best train and site-specific costs for each active WWTP.

    The best train topology is retrieved from a cache keyed by
    (centralization type, reuse standard). Site-specific costs are then
    materialized using the WWTP flow and land cost.
    """
    results_for_all_wwtp_sites: List[Optional[Dict]] = []

    for q_inf_site, alice_type_str_site, land_cost_site in zip(
        wwtp_flows_q_inf,
        alice_mapped_reuse_type_strings,
        unit_land_costs_ils_m2,
    ):
        if q_inf_site <= 0 or alice_type_str_site == "no_wwtp":
            results_for_all_wwtp_sites.append(None)
            continue

        reuse_standard_name = _map_alice_type_to_reuse_standard(alice_type_str_site)
        centralization_type = _centralization_type_for_flow(float(q_inf_site))
        if reuse_standard_name is None or centralization_type is None:
            results_for_all_wwtp_sites.append(None)
            continue

        train_template = _best_train_template_for(centralization_type, reuse_standard_name)
        if train_template is None:
            results_for_all_wwtp_sites.append(None)
            continue

        best_train_data_for_site = _materialize_best_train_for_site(
            train_template=train_template,
            q_inf=float(q_inf_site),
            unit_land_cost_ils_m2=float(land_cost_site),
            centralization_type=centralization_type,
        )
        results_for_all_wwtp_sites.append(best_train_data_for_site)

    return results_for_all_wwtp_sites


def to_v1_cost_array(

        # List of dictionaries, where each dict is the result from get_best_train (best_train_details)
        # This list corresponds to all potential WWTP sites. Some entries can be None.
        treatment_module_results_list: List[Optional[Dict]],
        which_costs_keys: List[str]  # e.g., ["capital_cost", "operational_cost"]
) -> List[float]:  # Returns a flat list of summed costs for each WWTP site
    """
    Extracts and sums specified cost components from the detailed treatment module results.
    Input `treatment_module_results_list` is a list (for all WWTP sites), where each element
    is a dictionary (the output of `get_best_train`) or None.
    """
    arrayed_summed_costs: List[float] = []

    for site_result_dict in treatment_module_results_list:
        summed_cost_for_site = 0.0
        if site_result_dict is not None:
            # Costs are nested under 'all_costs_details_pv_and_annual'
            constituent_costs_dict = site_result_dict.get('all_costs_details_pv_and_annual')
            if isinstance(constituent_costs_dict, dict):
                for cost_key_to_extract in which_costs_keys:
                    cost_value = constituent_costs_dict.get(cost_key_to_extract)
                    if cost_value is None:
                        # dprint(f"WARN: Cost key '{cost_key_to_extract}' not found in constituent_costs for a site. Assuming 0.")
                        cost_value = 0.0
                    summed_cost_for_site += cost_value
            # else:
            # dprint("WARN: 'all_costs_details_pv_and_annual' not found or not a dict for a site. Assuming 0 cost.")
        # else: (site_result_dict is None, meaning no WWTP or no train found)
        # summed_cost_for_site remains 0.0

        arrayed_summed_costs.append(summed_cost_for_site)

    return arrayed_summed_costs


def normalize_v2_zero_flows(  # This function seems less relevant if costs are already 0 for no-flow
        reference_summation: List[float],  # Not used in current logic
        treatment_costs: Union[None, List[float]],
        land_costs: Union[None, List[float]],
) -> Tuple[List[float], List[float]]:
    """
    Ensures cost arrays are not None and have a default (e.g., zeros) if empty.
    The length for zeros should ideally match the number of WWTP sites.
    This function might be redundant if the cost extraction correctly returns 0 for inactive sites.
    """
    num_sites = len(reference_summation)  # Assuming reference_summation indicates number of sites

    if treatment_costs is None or len(treatment_costs) != num_sites:
        # dprint(f"Normalizing treatment_costs (was None or wrong length) to zeros of length {num_sites}")
        treatment_costs = [0.0] * num_sites

    if land_costs is None or len(land_costs) != num_sites:
        # dprint(f"Normalizing land_costs (was None or wrong length) to zeros of length {num_sites}")
        land_costs = [0.0] * num_sites

    return treatment_costs, land_costs


if __name__ == "__main__":
    # This main block is for standalone testing of operwa_TT_module.py
    # It needs TT_knowledgebase_model.py to be importable and its functions callable.

    # 1. Initialize economic parameters (simulating what operwa_library_Alice would do)
    # These would typically come from Alice's usin.py
    mock_n_years = 20
    mock_dr = 0.05
    mock_unit_energy_cost = 0.595  # ILS/kWh
    mock_exchange_rate = 4.494  # Example

    # Need to import initialize_economic_parameters from TT_knowledgebase_model
    # For standalone test, ensure TT_knowledgebase_model.py is in PYTHONPATH
    try:
        from TT_knowledgebase_model import initialize_economic_parameters as standalone_init_econ
        from TT_knowledgebase_model import load_technology_data as standalone_load_tech_data

        standalone_init_econ(mock_n_years, mock_dr, mock_unit_energy_cost, mock_exchange_rate)

        # 2. Load technology data (provide path to JSON)

        try:
            standalone_load_tech_data(JSON_TP_TRAINS_PATH)
            print("Standalone Test: Technology data loaded.")
        except Exception as e:
            print(f"Standalone Test: FAILED to load technology data from {JSON_TP_TRAINS_PATH}. Error: {e}")
            print(
                "Please set 'JSON_TP_TRAINS_PATH' correctly in the __main__ block of operwa_TT_module.py for testing.")
            exit()

    except ImportError:
        print("Standalone Test: Could not import from TT_knowledgebase_model. Ensure it's in PYTHONPATH.")
        exit()

    # 3. Example usage: Generate trains for a specific scenario
    test_q_inf = 150.0  # m3/day
    test_reuse_standard = "Urban reuse standard"  # Must be in VALID_RE_USE_STANDARDS
    test_unit_land_cost = 150.0  # ILS/m2

    run_integration(np.array(test_q_inf), np.array(test_unit_land_cost),[test_reuse_standard])

    print(
        f"\nStandalone Test: Generating trains for Q={test_q_inf}, Reuse='{test_reuse_standard}', LandCost={test_unit_land_cost}")
    generate_trains_with(test_q_inf, test_reuse_standard, test_unit_land_cost)

    # 4. Retrieve the best train for that scenario
    found, display_name, best_train_details_dict = get_best_train(test_q_inf, test_reuse_standard)

    if found and best_train_details_dict:
        print(f"\nStandalone Test: Best train found: {display_name}")
        print("Details:")
        print(json.dumps(best_train_details_dict, indent=2, default=str))  # Use default=str for non-serializable

        # Example of using to_v1_cost_array
        # Let's say we have a list containing just this one best_train_details_dict
        mock_results_list = [best_train_details_dict]
        capital_costs = to_v1_cost_array(mock_results_list, ["capital_cost"])
        print(f"\nExtracted Capital Cost (ILS, Investment): {capital_costs}")

        op_and_energy_pv_costs = to_v1_cost_array(mock_results_list, ["operational_cost", "energy_cost"])
        print(f"Extracted O&M_PV + Energy_PV Costs (ILS, PV): {op_and_energy_pv_costs}")

    else:
        print(f"\nStandalone Test: No best train found for Q={test_q_inf}, Reuse='{test_reuse_standard}'.")

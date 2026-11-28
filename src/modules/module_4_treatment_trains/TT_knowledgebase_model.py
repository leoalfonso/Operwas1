"""Core knowledge-base definitions for treatment-train screening and compatibility checks."""

import json
from typing import Dict, Optional  # Added Optional


class Technology:
    id: str
    level: str
    name: str
    abbreviation: str
    removal_efficiencies: Dict[str, float]
    # evaluation_scores: Dict[str, int] # This seems to be split into technical, env, eco
    assembly_rules: Dict[str, int]
    capital_cost_coefficients: Dict[str, float]
    technical_evaluation_scores: Dict[str, int]
    environmental_evaluation_scores: Dict[str, int]
    economic_evaluation_scores: Dict[str, int]
    om_coefficients: Dict[str, float]
    energy_requirement_coefficient: Dict[str, float]
    land_requirement_coefficient: Dict[str, float]
    centralization_type: str


class Pollutant:
    id: str
    name: str
    abbreviation: str
    unit: str
    c_inf: int  # Assuming c_inf is an int as per original, could be float


class CostData:
    no_of_years: float = 0.0
    discount_rate: float = 0.0
    exchange_rate: Optional[float] = None  # Made Optional if not always present
    unit_cost_of_land: float = 0.0
    unit_cost_of_energy: float = 0.0
    # pr: float # 'pr' was in the class def but not used, can be removed or kept if intended for future
    crf: float = 0.0
    annuity_factor: float = 0.0


TECHNOLOGIES: Dict[str, Dict[str, Dict[str, Technology]]] = {}  # Adjusted type hint for multi-level dict
CENTRALIZATION_KEYED_TECHNOLOGY_DATA: Dict[str, Dict[str, Technology]] = {}
POLLUTANTS: Dict[str, Pollutant] = {}
RE_USE_STANDARDS: Dict[str, Dict[str, float]] = {}  # Assuming the inner dict value is float
RAW_COST_DATA_FROM_JSON: Dict = {}  # Store the raw cost data from JSON
CONFIG_LOADED: bool = False

# Global variables to store economic parameters from Alice's usin
# These will be set by initialize_economic_parameters
GLOBAL_NO_OF_YEARS: float = 20.0  # Default, to be overridden
GLOBAL_DISCOUNT_RATE: float = 0.05  # Default, to be overridden
GLOBAL_UNIT_COST_OF_ENERGY: float = 0.595  # Default, to be overridden (e.g. usin.price_average_kwh)
GLOBAL_EXCHANGE_RATE: Optional[float] = None  # Default, to be overridden


def initialize_economic_parameters(
        n_years: float,
        dr: float,
        unit_energy_cost: float,
        exchange_rate_val: Optional[float] = None
):
    """
    Initializes global economic parameters from Alice's settings (usin.py).
    This function should be called once by operwa_library_Alice.py.
    """
    global GLOBAL_NO_OF_YEARS, GLOBAL_DISCOUNT_RATE, GLOBAL_UNIT_COST_OF_ENERGY, GLOBAL_EXCHANGE_RATE
    GLOBAL_NO_OF_YEARS = n_years
    GLOBAL_DISCOUNT_RATE = dr
    GLOBAL_UNIT_COST_OF_ENERGY = unit_energy_cost
    GLOBAL_EXCHANGE_RATE = exchange_rate_val
    # print(f"DEBUG TT_knowledgebase: Economic params initialized: N={GLOBAL_NO_OF_YEARS}, DR={GLOBAL_DISCOUNT_RATE}, EnergyCost={GLOBAL_UNIT_COST_OF_ENERGY}, ExRate={GLOBAL_EXCHANGE_RATE}")


def load_technology_data(knowledge_base_file_path: str = "TT_module_knowledgebase.json"):
    """
    Load JSON file with technologies knowledge base data.
    The file path is now a parameter.
    """
    global CONFIG_LOADED, TECHNOLOGIES, CENTRALIZATION_KEYED_TECHNOLOGY_DATA, POLLUTANTS, RE_USE_STANDARDS, RAW_COST_DATA_FROM_JSON
    if CONFIG_LOADED:
        return

    try:
        with open(knowledge_base_file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"ERROR: Knowledge base file not found at {knowledge_base_file_path}")
        print("Please ensure the path to 'TT_module_knowledgebase.json' is correct.")
        # Optionally, raise an exception or exit if the file is critical
        raise
    except json.JSONDecodeError:
        print(f"ERROR: Could not decode JSON from {knowledge_base_file_path}")
        raise

    # Parse technology data
    knowledge_base_technologies: dict = data.get("technologies", {})
    for centralization_type, system_data in knowledge_base_technologies.items():
        current_centralization_data: Dict[str, Technology] = {}
        for level_name, level_data in system_data.items():
            current_level_technologies: Dict[str, Technology] = {}
            for tech_id, tech_data_json in level_data.items():
                tech = Technology()
                tech.id = tech_id
                tech.level = level_name
                tech.name = tech_data_json.get("name", "")
                tech.abbreviation = tech_data_json.get("abbreviation", "")
                tech.removal_efficiencies = tech_data_json.get("removal_efficiencies", {})
                tech.assembly_rules = tech_data_json.get("assembly_rule", {})
                tech.capital_cost_coefficients = tech_data_json.get("capital_cost_coefficients", {})
                tech.technical_evaluation_scores = tech_data_json.get("Technical_evaluation_scores", {})
                tech.environmental_evaluation_scores = tech_data_json.get("Environmental_evaluation_scores", {})
                tech.economic_evaluation_scores = tech_data_json.get("Economic_evaluation_scores", {})
                tech.om_coefficients = tech_data_json.get("OM_coefficient", {})
                tech.energy_requirement_coefficient = tech_data_json.get("energy_requirement_coefficient", {})
                tech.land_requirement_coefficient = tech_data_json.get("land_requirement_coefficient", {})
                tech.centralization_type = centralization_type

                current_level_technologies[tech_id] = tech
                current_centralization_data[tech_id] = tech

            # Store by level within the main TECHNOLOGIES dict if needed for other purposes
            if level_name not in TECHNOLOGIES:
                TECHNOLOGIES[level_name] = {}  # Initialize if level_name is new
            TECHNOLOGIES[level_name].update(current_level_technologies)

        CENTRALIZATION_KEYED_TECHNOLOGY_DATA[centralization_type] = current_centralization_data

    # Extract pollutant data
    pollutants_json: dict = data.get("pollutants", {})
    for pollutant_id, pollutant_data_json in pollutants_json.items():
        pollutant = Pollutant()
        pollutant.id = pollutant_id
        pollutant.name = pollutant_data_json.get("name", "")
        pollutant.unit = pollutant_data_json.get("unit", "")
        pollutant.c_inf = pollutant_data_json.get("c_inf", 0)
        POLLUTANTS[pollutant_id] = pollutant

    # Extract re-use standards
    re_use_standards_json: dict = data.get("reuse", {})
    if not re_use_standards_json:
        print("Warning: No re-use standards found in knowledge base file.")
    else:
        for re_use_standard_id, re_use_standard_data_json in re_use_standards_json.items():
            RE_USE_STANDARDS[re_use_standard_id] = re_use_standard_data_json

    # Store raw cost data from JSON; specific parameters will be overridden by globals
    raw_cost_data_json: dict = data.get("cost data", {})
    if not raw_cost_data_json:
        print("Warning: No 'cost data' section found in knowledge base file.")
    RAW_COST_DATA_FROM_JSON = raw_cost_data_json

    CONFIG_LOADED = True


def get_cost_data(unit_land_cost: float) -> CostData:
    """
    Return the CostData object, prioritizing globally set economic parameters
    (from Alice's usin.py via initialize_economic_parameters)
    over values from the JSON knowledge base for n, DR, and unit energy cost.
    """
    cost_data = CostData()

    # Use globally set parameters (from Alice's usin.py)
    cost_data.no_of_years = GLOBAL_NO_OF_YEARS
    cost_data.discount_rate = GLOBAL_DISCOUNT_RATE
    cost_data.unit_cost_of_energy = GLOBAL_UNIT_COST_OF_ENERGY

    # Exchange rate: use global if set, otherwise from JSON, else None
    if GLOBAL_EXCHANGE_RATE is not None:
        cost_data.exchange_rate = GLOBAL_EXCHANGE_RATE
    elif RAW_COST_DATA_FROM_JSON:
        cost_data.exchange_rate = RAW_COST_DATA_FROM_JSON.get("Exchange rate")
    else:
        cost_data.exchange_rate = None  # Default if not in JSON and not set globally

    # Unit land cost is passed as a parameter
    cost_data.unit_cost_of_land = unit_land_cost

    # Calculate CRF and Annuity Factor using the (potentially overridden) DR and N
    if cost_data.discount_rate > 0 and cost_data.no_of_years > 0:  # Ensure DR and N are valid
        try:
            cost_data.crf = (cost_data.discount_rate * (1 + cost_data.discount_rate) ** cost_data.no_of_years) / \
                            ((1 + cost_data.discount_rate) ** cost_data.no_of_years - 1)
            cost_data.annuity_factor = ((1 + cost_data.discount_rate) ** cost_data.no_of_years - 1) / \
                                       (cost_data.discount_rate * (
                                               1 + cost_data.discount_rate) ** cost_data.no_of_years)
        except ZeroDivisionError:  # Should be caught by DR > 0, but as a safeguard
            print(
                f"Warning: ZeroDivisionError while calculating CRF/Annuity. DR={cost_data.discount_rate}, N={cost_data.no_of_years}")
            cost_data.crf = float('inf')  # Or some other indicator of error
            cost_data.annuity_factor = 0
    elif cost_data.discount_rate == 0 and cost_data.no_of_years > 0:  # Special case for DR = 0
        cost_data.crf = 1 / cost_data.no_of_years
        cost_data.annuity_factor = cost_data.no_of_years
    else:
        print(
            f"Warning: Invalid discount rate ({cost_data.discount_rate}) or number of years ({cost_data.no_of_years}) for CRF/Annuity calculation.")
        cost_data.crf = float('inf')  # Or handle as error
        cost_data.annuity_factor = 0

    # dprint(f"DEBUG getCostData: N={cost_data.no_of_years}, DR={cost_data.discount_rate}, CRF={cost_data.crf}, AnnuityF={cost_data.annuity_factor}, EnergyC={cost_data.unit_cost_of_energy}")
    return cost_data

"""Central configuration for Operwas runtime paths and optimizer defaults.

This module keeps the current project layout intact while making path resolution
more robust for local runs, cleaned repositories, and future packaging work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def _first_existing_path(*candidates: Path) -> Path:
    """Return the first existing path, or the first candidate if none exist."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
CASE_DIR = ROOT_DIR / "examples" / "synthetic_case"
INPUTS_DIR = CASE_DIR / "inputs"

OUTLETS_FILE_PATH = str(INPUTS_DIR / "wwtp_locations_many.csv")
ELEVATION_FILE_PATH = str(
    _first_existing_path(
        INPUTS_DIR / "DEM_study_area.tif",
        INPUTS_DIR / "DEM_filled.tif",
    )
)
JSON_TP_TRAINS_PATH = str(INPUTS_DIR / "tt_knowledge_base" / "TT_module_knowledgebase.json")

SCRIBBLE_RESULTS_BASE_DIR = str(ROOT_DIR / "scribble_results")
RUN_RESULTS_DIR = str(
    _first_existing_path(
        ROOT_DIR / "optimization_results",
        ROOT_DIR / "optimisation_results",
    )
)
RUN_RESULTS_ARCHIVE_DIR = str(
    _first_existing_path(
        ROOT_DIR / "optimization_results_archive",
        ROOT_DIR / "optimisation_results_archive",
    )
)
EXP_RESULTS_BASE_DIR_PATH = str(CASE_DIR / "generated_databases" / "module_1")

EXP_SUBCATCHMENTS_RESULTS_DIR_PATH = str(Path(EXP_RESULTS_BASE_DIR_PATH) / "subcatchments")
EXP_SUBCATCHMENTS_RESULTS_FILE_PREFIX = "subcatchment"
GRAPH_DATA_FILE_PATH = str(Path(EXP_SUBCATCHMENTS_RESULTS_DIR_PATH) / "subcatchment_all.csv")

EXP_NETWORKLENGTH_RESULTS_DIR_PATH = str(Path(EXP_RESULTS_BASE_DIR_PATH) / "reuse_network_length")
EXP_NETWORKLENGTH_RESULTS_FILE_PREFIX = "reuse_network_length"
EXP_NETWORKLENGTH_RADIUS_MAX = 1e3
EXP_NETWORKLENGTH_N_SAMPLES = 200

EXP_AREA_RESULTS_DIR_PATH = str(Path(EXP_RESULTS_BASE_DIR_PATH) / "area_per_reuse")
EXP_AREA_RESULTS_FILE_PREFIX = "area_per_reuse"
EXP_AREA_RADIUS_MAX = 1e3
EXP_AREA_N_SAMPLES = 200

EXP_POPULATION_RESULTS_DIR_PATH = str(Path(EXP_RESULTS_BASE_DIR_PATH) / "population_per_town")
EXP_POPULATION_RESULTS_FILE_PREFIX = "population_per_town"
EXP_POPULATION_RADIUS_MAX = 1e3
EXP_POPULATION_N_SAMPLES = 200

EXP_PUMPING_RESULTS_DIR_PATH = str(Path(EXP_RESULTS_BASE_DIR_PATH) / "pumping")
EXP_PUMPING_HEIGHT_FILE_PATH = str(Path(EXP_PUMPING_RESULTS_DIR_PATH) / "pumping_height.npy")
EXP_PUMPING_LENGTH_PUMP_FILE_PATH = str(Path(EXP_PUMPING_RESULTS_DIR_PATH) / "pumping_length_pump.npy")
EXP_PUMPING_LENGTH_GRAV_FILE_PATH = str(Path(EXP_PUMPING_RESULTS_DIR_PATH) / "pumping_length_grav.npy")

NETWORK_COST_SWIMM_FILE_PATH = str(ROOT_DIR / "swimm_networks_costs")

PUMPING_HEIGHT_MIN: float = 0.0
PUMPING_HEIGHT_MAX: float = 40.0
PUMPING_LENGTH_PUMP_MIN: float = 0.0
PUMPING_LENGTH_PUMP_MAX: float = 1e3
PUMPING_LENGTH_GRAV_MIN: float = 0.0
PUMPING_LENGTH_GRAV_MAX: float = 1e3
PUMPING_LENGTH_TOTAL_MIN: float = 0.0
PUMPING_LENGTH_TOTAL_MAX: float = 2e3
PUMPING_SIMPLE_PATH_LENGTH_MAX: int = 1

WEIGHT_NODE_TYPE_NOTHING: float = 1.0
WEIGHT_NODE_TYPE_WWTP: float = 1.0
WEIGHT_NODE_TYPE_WWPS: float = 1.0
MUTATION_PROBABILITY: float = 0.1
CROSSOVER_PROBABILITY: float = 0.2

OPT_NUM_GENERATIONS: int = 10
OPT_POPULATION_SIZE: int = 10
NUM_WWTPS: int = 4

RUN_RESULTS_STORE_RESULTS_SOLUTIONS_INTERVAL: Optional[int] = 1
RUN_RESULTS_STORE_RESULTS_TOTAL_INTERVAL: Optional[int] = 1
RUN_RESULTS_STORE_RESULTS_NODES_INTERVAL: Optional[int] = None
RUN_RESULTS_STORE_RESULTS_NODES_SUMMARY_INTERVAL: Optional[int] = None

USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT: bool = False

USE_SEWER_NETWORK_COST_REFINEMENT: bool = True
SEWER_NETWORK_COST_SUMMARY_CSV_PATH = str(
    CASE_DIR / "generated_databases" / "module_3" / "output" / "subnetworks" / "sewer_network_cost_summary_with_candidate_ids.csv"
)
SEWER_NETWORK_COST_LOOKUP_MODE: str = "option3"
SEWER_NETWORK_COST_LOOKUP_PREFER_EXACT: bool = True
SEWER_NETWORK_COST_LOOKUP_FALLBACK_TO_APPROXIMATE: bool = True

DEFAULT_WATER_CONSUMPTION = [0.06]
DEFAULT_DR: float = 0.05
DEFAULT_N_YEARS: int = 20
DEFAULT_PRICE_AVERAGE_KWH: float = 0.595

PATH_RUN_RESULTS_FOLDER = RUN_RESULTS_DIR


def describe_runtime_paths() -> dict[str, str]:
    """Return the main resolved runtime paths for debugging or logging."""
    return {
        "ROOT_DIR": str(ROOT_DIR),
        "SRC_DIR": str(SRC_DIR),
        "INPUTS_DIR": str(INPUTS_DIR),
        "OUTLETS_FILE_PATH": OUTLETS_FILE_PATH,
        "ELEVATION_FILE_PATH": ELEVATION_FILE_PATH,
        "JSON_TP_TRAINS_PATH": JSON_TP_TRAINS_PATH,
        "PATH_RUN_RESULTS_FOLDER": PATH_RUN_RESULTS_FOLDER,
    }

# Optional screening-level intermittent WWPS model. OFF by default.
# The historical construction/maintenance prices have NOT been recalibrated.
PUMPING_COST_MODEL: str = "legacy"  # or "intermittent_v1"
PUMPING_ZERO_PRESSURE_POLICY: str = "indicative"  # change to "reject" for strict experiments
PUMPING_MIN_PRESSURE_DIAMETER_MM: float = 100.0
PUMPING_MIN_GRAVITY_DIAMETER_MM: float = 200.0
PUMPING_MIN_PRESSURE_VELOCITY_M_S: float = 0.6

# Optional intermittent-pumping economics. These are explicit *uncalibrated* B1
# sensitivity assumptions, NOT locally validated prices or recommended defaults.
# They take effect only when PUMPING_COST_MODEL='intermittent_v2'.
PUMPING_V2_STATION_CAPEX_FACTOR: float = 1.0
PUMPING_V2_PRESSURE_PIPE_CAPEX_FACTOR: float = 1.0
PUMPING_V2_GRAVITY_PIPE_CAPEX_FACTOR: float = 1.0
PUMPING_V2_MAINTENANCE_RATE_STATION_CAPEX: float = 0.05  # illustrative 5%/yr
PUMPING_V2_REPLACEMENT_FRACTION_STATION_CAPEX: float = 0.30  # illustrative 30%
PUMPING_V2_REPLACEMENT_YEAR: int = 10  # illustrative year

# Post-processing only; does not change optimisation or cost calculations.
PLOT_PARETO_COST_COMPOSITION: bool = True
PARETO_COST_DONUT_CRITERIA = ("max_bcr", "compromise")
PARETO_COST_MARKER_CRITERIA = ("max_bcr", "compromise", "coverage_80", "coverage_90")
PARETO_COST_THRESHOLDS = (0.8, 0.9)
PARETO_COST_FIGSIZE = (10, 7)
PARETO_COST_XLIM = None  # e.g. (0.6, 1.0); None selects limits automatically
PARETO_COST_YLIM = None  # e.g. (0.5, 1.5)
PARETO_COST_DIAMETER = 1.03  # maximum donut diameter in inches

# Optional layout output; no objective changes.
PLOT_PARETO_LAYOUTS = True
PARETO_LAYOUT_CRITERIA = ("compromise",)
PARETO_LAYOUT_POPULATION_BACKGROUND = None
PARETO_LAYOUT_GRAVITY_ARROWS = False

import json
import os
import random
import string
from datetime import datetime
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from src.modules import config


def parse_config_to_dict() -> dict[str, Any]:
    vars = [x for x in dir(config) if x.upper() == x and not x.startswith("_")]
    return {var: getattr(config, var) for var in vars}


def parse_config_to_json() -> str:
    return json.dumps(parse_config_to_dict(), indent=4, default=str)


def random_code(length: int) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return ''.join(random.choices(alphabet, k=length))


def create_dir_with_unique_suffix(parent_dir: str, prefix: str) -> tuple[str, str]:
    now_str = datetime.now().strftime(r"%Y-%m-%d-%H-%M-%S-%f")[:-3]
    unique_suffix = now_str
    while os.path.exists(os.path.join(parent_dir, f"{prefix}_{unique_suffix}")):
        # Results dir already exists, need to create a unique name
        unique_suffix = f"{now_str}-{random_code(8)}"
    results_dir_path = os.path.join(parent_dir, f"{prefix}_{unique_suffix}")
    os.makedirs(results_dir_path)
    return results_dir_path, unique_suffix


def _safe_user_input_summary() -> dict[str, Any]:
    """Return a compact selection of scenario inputs loaded from ``src.user_inputs``.

    The import is wrapped in a try/except so that a missing or temporarily broken
    Excel input file does not prevent the optimisation from starting.
    """
    try:
        import src.user_inputs as usin
    except Exception as exc:
        return {"status": f"unavailable ({exc})"}

    keys = [
        "path_user_inputs",
        "num_locations",
        "total_population",
        "population_catchment",
        "water_consumption",
        "losses_infiltration",
        "coef_peak",
        "inhabit_per_household",
        "discount_rate",
        "no_of_years",
        "price_average_kwh",
        "exchange_rate",
    ]
    summary = {}
    for key in keys:
        if hasattr(usin, key):
            summary[key] = getattr(usin, key)
    return summary


def build_run_summary_dict(
        script_name: str,
        results_dir_path: str,
        unique_suffix: str,
        n_vars: Optional[int] = None,
        n_objectives: Optional[int] = None,
) -> dict[str, Any]:
    """Build a compact, user-facing summary of the active Operwas run settings.

    The summary combines key configuration flags, selected input paths and a small
    subset of user inputs so each run folder becomes self-describing.
    """
    cfg = parse_config_to_dict()
    summary: dict[str, Any] = {
        "script_name": script_name,
        "run_id": unique_suffix,
        "results_dir_path": results_dir_path,
        "n_variables": n_vars,
        "n_objectives": n_objectives,
        "root_dir": cfg.get("ROOT_DIR"),
        "outlets_file_path": cfg.get("OUTLETS_FILE_PATH"),
        "elevation_file_path": cfg.get("ELEVATION_FILE_PATH"),
        "graph_data_file_path": cfg.get("GRAPH_DATA_FILE_PATH"),
        "treatment_trains_json_path": cfg.get("JSON_TP_TRAINS_PATH"),
        "run_results_folder": cfg.get("PATH_RUN_RESULTS_FOLDER"),
        "opt_num_generations": cfg.get("OPT_NUM_GENERATIONS"),
        "opt_population_size": cfg.get("OPT_POPULATION_SIZE"),
        "num_wwtps": cfg.get("NUM_WWTPS"),
        "use_treatment_trains_for_cost_refinement": cfg.get("USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT"),
        "use_sewer_network_cost_refinement": cfg.get("USE_SEWER_NETWORK_COST_REFINEMENT"),
        "sewer_network_cost_summary_csv_path": cfg.get("SEWER_NETWORK_COST_SUMMARY_CSV_PATH"),
        "sewer_network_cost_lookup_mode": cfg.get("SEWER_NETWORK_COST_LOOKUP_MODE"),
        "solutions_store_interval": cfg.get("RUN_RESULTS_STORE_RESULTS_SOLUTIONS_INTERVAL"),
        "results_total_store_interval": cfg.get("RUN_RESULTS_STORE_RESULTS_TOTAL_INTERVAL"),
        "results_nodes_store_interval": cfg.get("RUN_RESULTS_STORE_RESULTS_NODES_INTERVAL"),
        "results_nodes_summary_store_interval": cfg.get("RUN_RESULTS_STORE_RESULTS_NODES_SUMMARY_INTERVAL"),
        "user_inputs": _safe_user_input_summary(),
    }

    if isinstance(summary["opt_num_generations"], int) and isinstance(summary["opt_population_size"], int):
        summary["planned_total_evaluations"] = summary["opt_num_generations"] * summary["opt_population_size"]
    else:
        summary["planned_total_evaluations"] = None

    return summary


def format_run_summary_text(summary: dict[str, Any]) -> str:
    """Format a readable text summary for console output and run logs."""
    user_inputs = summary.get("user_inputs", {}) or {}
    lines = [
        "=" * 80,
        "OPERWAS RUN SUMMARY",
        "=" * 80,
        f"Planning option: {summary.get('script_name')}",
        f"Run ID: {summary.get('run_id')}",
        f"Results directory: {summary.get('results_dir_path')}",
        "",
        "Optimization settings:",
        f"  - Decision variables: {summary.get('n_variables')}",
        f"  - Objectives: {summary.get('n_objectives')}",
        f"  - Generations: {summary.get('opt_num_generations')}",
        f"  - Population size: {summary.get('opt_population_size')}",
        f"  - Planned evaluations: {summary.get('planned_total_evaluations')}",
        f"  - Fixed number of WWTPs (if applicable): {summary.get('num_wwtps')}",
        "",
        "Refinement options:",
        f"  - Treatment trains cost refinement: {summary.get('use_treatment_trains_for_cost_refinement')}",
        f"  - Sewer network cost refinement: {summary.get('use_sewer_network_cost_refinement')}",
        f"  - Sewer lookup mode: {summary.get('sewer_network_cost_lookup_mode')}",
        "",
        "Key paths:",
        f"  - Root directory: {summary.get('root_dir')}",
        f"  - Outlets file: {summary.get('outlets_file_path')}",
        f"  - Elevation file: {summary.get('elevation_file_path')}",
        f"  - Graph data file: {summary.get('graph_data_file_path')}",
        f"  - Treatment train JSON: {summary.get('treatment_trains_json_path')}",
        f"  - Run results folder: {summary.get('run_results_folder')}",
        f"  - Sewer cost summary CSV: {summary.get('sewer_network_cost_summary_csv_path')}",
        "",
        "Storage intervals:",
        f"  - solutions: {summary.get('solutions_store_interval')}",
        f"  - results_total: {summary.get('results_total_store_interval')}",
        f"  - results_nodes: {summary.get('results_nodes_store_interval')}",
        f"  - results_nodes_summary: {summary.get('results_nodes_summary_store_interval')}",
        "",
        "Selected user inputs:",
        f"  - Workbook: {user_inputs.get('path_user_inputs')}",
        f"  - Number of candidate locations: {user_inputs.get('num_locations')}",
        f"  - Total population: {user_inputs.get('total_population')}",
        f"  - Population catchment: {user_inputs.get('population_catchment')}",
        f"  - Water consumption: {user_inputs.get('water_consumption')}",
        f"  - Losses / infiltration: {user_inputs.get('losses_infiltration')}",
        f"  - Peak coefficient: {user_inputs.get('coef_peak')}",
        f"  - Inhabitants per household: {user_inputs.get('inhabit_per_household')}",
        f"  - Discount rate: {user_inputs.get('discount_rate')}",
        f"  - Number of years: {user_inputs.get('no_of_years')}",
        f"  - Average electricity price: {user_inputs.get('price_average_kwh')}",
        f"  - Exchange rate: {user_inputs.get('exchange_rate')}",
        "=" * 80,
    ]
    return "\n".join(lines)


def write_run_summary_files(results_dir_path: str, unique_suffix: str, summary: dict[str, Any]) -> tuple[str, str]:
    """Write the run summary to JSON and text files inside the run folder."""
    json_path = os.path.join(results_dir_path, f"run_summary_{unique_suffix}.json")
    txt_path = os.path.join(results_dir_path, f"run_summary_{unique_suffix}.txt")
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, default=str)
    with open(txt_path, "w", encoding="utf-8") as file:
        file.write(format_run_summary_text(summary))
    return json_path, txt_path


def print_and_save_run_summary(
        script_name: str,
        results_dir_path: str,
        unique_suffix: str,
        n_vars: Optional[int] = None,
        n_objectives: Optional[int] = None,
) -> dict[str, Any]:
    """Print a concise startup summary and save it in the run folder."""
    summary = build_run_summary_dict(
        script_name=script_name,
        results_dir_path=results_dir_path,
        unique_suffix=unique_suffix,
        n_vars=n_vars,
        n_objectives=n_objectives,
    )
    print(format_run_summary_text(summary))
    json_path, txt_path = write_run_summary_files(results_dir_path, unique_suffix, summary)
    print(f"Run summary written to: {json_path}")
    print(f"Readable run summary written to: {txt_path}")
    return summary


def sort_by_x(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx_sorted = np.argsort(xs)
    return xs[idx_sorted], ys[idx_sorted]


def remove_duplicates_in_x(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diffs = np.diff(xs)
    is_non_dup = np.full(xs.shape, False)
    # Always keep the first item
    is_non_dup[0] = True
    is_non_dup[1:] = diffs != 0.0
    return xs[is_non_dup], ys[is_non_dup]


def describe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df_describe = df.describe()
    data_dict = dict()
    for colname, values in df_describe.items():
        for valname, value in values.items():
            data_dict[f"{colname}_{valname}"] = value
    return pd.DataFrame(data=data_dict, index=[0])


def describe_column(xs: np.ndarray) -> dict[str, Union[int, float]]:
    return {
        "count": xs.shape[0],
        "mean": xs.mean(),
        "std": xs.std(),
        "min": xs.min(),
        "max": xs.max(),
        "p25": np.percentile(xs, 25),
        "p50": np.median(xs),
        "p75": np.percentile(xs, 75),
        "count_zero": (xs == 0).sum(),
    }


def describe_data_dict(data_dict: dict[str, np.ndarray], keys: Optional[list[str]] = None) -> dict[str, Union[
    int, float]]:
    accepted_dtypes = [
        np.dtype('float64'),
        np.dtype('int64'),
    ]

    if keys is None:
        keys = list(data_dict.keys())

    data_dict_summary = dict()
    for key in keys:
        if data_dict[key].dtype in accepted_dtypes:
            value_dict_summary = describe_column(data_dict[key])
            data_dict_summary.update({
                f"{key}_{valname}": val for valname, val in value_dict_summary.items()})

    return data_dict_summary


def get_generation_from_evaluations(idx_evaluations: np.ndarray, population_size: int) -> np.ndarray:
    return idx_evaluations // population_size


def get_generation_from_evaluation(idx_evaluations: int, population_size: int) -> int:
    return idx_evaluations // population_size

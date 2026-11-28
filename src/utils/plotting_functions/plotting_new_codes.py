"""Paper-ready plotting helpers for Operwas result folders.

This module is batch-safe: it never opens GUI windows and always writes figures
straight to disk. It is designed for post-processing after optimization runs.

Provides CSV parsing, Pareto and map figures, combined figures, and candidate
frequency heatmaps. Style constants control appearance.
"""

from __future__ import annotations

import csv
import glob
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

try:
    import geopandas as gpd
except Exception:  # pragma: no cover
    gpd = None

from src.modules.config import OUTLETS_FILE_PATH

try:
    from src.inputs import path_population as DEFAULT_POPULATION_LAYER_PATH
except Exception:  # pragma: no cover
    DEFAULT_POPULATION_LAYER_PATH = None


# ============================================================================
# STYLE DEFAULTS: edit these to change figure appearance globally
# ============================================================================
PARETO_FIGSIZE = (8.0, 6.2)
MAP_FIGSIZE = (8.6, 11.6)
COMBINED_FIGSIZE = (17.0, 7.2)
HEATMAP_FIGSIZE = (10.5, 12.0)
HEATMAP_FIGSIZE_GENETIC = (18.0, 9.6)

TITLE_FONT_SIZE = 12
AXIS_LABEL_FONT_SIZE = 11
LEGEND_FONT_SIZE = 10
TEXTBOX_FONT_SIZE = 9.5
PANEL_LABEL_FONT_SIZE = 13
HEATMAP_COLORBAR_FONT_SIZE = 12

ALL_SOLUTIONS_SIZE = 18
PARETO_POINT_SIZE = 38
COMPROMISE_SIZE = 170
COMPROMISE_EDGE_WIDTH = 1.0

PARETO_CMAP_NAME = "plasma"
PARETO_COLORBAR_LABEL = "Centralization degree Huang"
PARETO_ALL_POINTS_ALPHA = 0.75
PARETO_FRONT_POINT_ALPHA = 0.95
PARETO_SELECTED_ALPHA = 1.0
PARETO_FRONT_LINE_COLOR = "black"
PARETO_FRONT_LINE_WIDTH = 1.2
PARETO_FRONT_LINE_ALPHA = 0.45

CANDIDATE_NODE_SIZE = 250
WWTP_NODE_SIZE = 350
WWPS_NODE_SIZE = 350
CANDIDATE_LABEL_SIZE = 10
SELECTED_LABEL_SIZE = 12

MAP_CONNECTION_COLOR = "black"
MAP_CONNECTION_LINE_WIDTH = 0.5
MAP_CONNECTION_LINE_ALPHA = 0.75
MAP_CONNECTION_ARROW_STYLE = "-|>"
MAP_CONNECTION_ARROW_SCALE = 16

MAP_PUMPING_COLOR = "blue"
MAP_PUMPING_LINE_WIDTH = 2.0
MAP_PUMPING_LINE_ALPHA = 0.95
MAP_PUMPING_ARROW_STYLE = "-|>"
MAP_PUMPING_ARROW_SCALE = 22

MAP_CANDIDATE_NODE_COLOR = "black"
MAP_CANDIDATE_NODE_EDGE_COLOR = "black"
MAP_CANDIDATE_NODE_EDGE_WIDTH = 0.10
MAP_CANDIDATE_NODE_ALPHA = 0.88
MAP_WWTP_NODE_COLOR = "red"
MAP_WWPS_NODE_COLOR = "tab:blue"
MAP_SELECTED_NODE_EDGE_COLOR = "black"
MAP_SELECTED_NODE_EDGE_WIDTH = 0.55

# Per your latest preference:
CANDIDATE_LABEL_COLOR = "white"
WWTP_LABEL_COLOR = "white"
WWPS_LABEL_COLOR = "white"
CANDIDATE_LABEL_WEIGHT = "normal"
SELECTED_LABEL_WEIGHT = "bold"

SUMMARY_BOX_FACE_COLOR = "white"
SUMMARY_BOX_EDGE_COLOR = "0.55"
SUMMARY_BOX_ALPHA = 0.96
SUMMARY_BOX_PAD = 0.35

HEATMAP_NEVER_SELECTED_COLOR = "0.70"
HEATMAP_CMAP_COLORS = ["#ffd54f", "#d32f2f"]
HEATMAP_NODE_EDGE_COLOR = "black"
HEATMAP_NODE_EDGE_WIDTH = 0.85
HEATMAP_NODE_SIZE = 350
HEATMAP_LABEL_SIZE = 12

# Add run-annotation text boxes by default. Set to False if you want cleaner figures.
SHOW_RUN_ANNOTATION_TEXTBOX = False


@dataclass(frozen=True)
class SolutionSelection:
    """Parsed information needed to draw one Operwas solution."""

    wwtp_nodes: list[int]
    wwps_nodes: list[int]
    candidate_nodes: list[int]
    wwps_edges: list[tuple[int, int]]


@dataclass(frozen=True)
class RunAnnotation:
    tp_mode_text: str
    active_modules_text: str


@dataclass(frozen=True)
class ParetoSelection:
    """Data needed to render a Pareto plot consistently across figure layouts."""

    x: np.ndarray
    y: np.ndarray
    centralization: np.ndarray
    pareto_x: np.ndarray
    pareto_y: np.ndarray
    pareto_centralization: np.ndarray
    selected_x: float
    selected_y: float
    selected_centralization: float
    best_original_idx: int
    x_col: str
    y_col: str
    centralization_col: str


# ============================================================================
# IO helpers
# ============================================================================

def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert columns to numeric when possible, leave text columns unchanged."""
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df


def _read_csv_truncate_extra_fields(path: str) -> pd.DataFrame:
    """Generic fallback reader for CSVs with too many / too few fields.

    Extra trailing fields are truncated; short rows are padded.
    This is safe when malformed content appears only at the end of rows.
    """
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        return pd.DataFrame()

    header = rows[0]
    n_cols = len(header)
    cleaned_rows: list[list[str]] = []

    for i, row in enumerate(rows[1:], start=2):
        if len(row) > n_cols:
            print(
                f"Warning: truncating extra fields in {path} at line {i}: "
                f"expected {n_cols}, saw {len(row)}"
            )
            row = row[:n_cols]
        elif len(row) < n_cols:
            row = row + [""] * (n_cols - len(row))
        cleaned_rows.append(row)

    df = pd.DataFrame(cleaned_rows, columns=header)
    return _coerce_numeric_columns(df)


def _read_results_total_csv(path: str) -> pd.DataFrame:
    """Read an Operwas ``results_total_*.csv`` robustly.

    Some refined-cost runs write the candidate-ID tuple without CSV quoting,
    for example ``(1, 2, 4, 6, 10)``. That splits one logical field into many
    columns in the middle of the row. This reader reconstructs that field.
    """
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        return pd.DataFrame()

    header = rows[0]
    n_cols = len(header)

    try:
        candidate_ids_idx = header.index("Sewer network cost lookup candidate IDs")
        lookup_error_idx = header.index("Sewer network cost lookup error")
    except ValueError:
        return _read_csv_truncate_extra_fields(path)

    tail_len = n_cols - (lookup_error_idx + 1)
    cleaned_rows: list[list[str]] = []

    for i, row in enumerate(rows[1:], start=2):
        if len(row) == n_cols:
            cleaned_rows.append(row)
            continue

        if len(row) > n_cols:
            prefix = row[:candidate_ids_idx]
            tail = row[-tail_len:] if tail_len > 0 else []
            middle = row[candidate_ids_idx : len(row) - tail_len if tail_len > 0 else len(row)]

            middle_text = ",".join(part.strip() for part in middle).strip()
            candidate_ids = ""
            lookup_error = ""

            if middle_text:
                if middle_text.startswith("(") and ")" in middle_text:
                    close_idx = middle_text.find(")")
                    candidate_ids = middle_text[: close_idx + 1].strip()
                    lookup_error = middle_text[close_idx + 1 :].strip(" ,")
                else:
                    candidate_ids = middle_text

            repaired = prefix + [candidate_ids, lookup_error] + tail
            if len(repaired) == n_cols:
                cleaned_rows.append(repaired)
                continue

        if len(row) > n_cols:
            print(
                f"Warning: truncating unrepaired extra fields in {path} at line {i}: "
                f"expected {n_cols}, saw {len(row)}"
            )
            row = row[:n_cols]
        elif len(row) < n_cols:
            row = row + [""] * (n_cols - len(row))
        cleaned_rows.append(row)

    df = pd.DataFrame(cleaned_rows, columns=header)
    return _coerce_numeric_columns(df)


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _resolve_output_path(results_path: str, output_filename: str) -> str:
    if not output_filename:
        raise ValueError("An output filename must be provided.")
    return output_filename if os.path.isabs(output_filename) else os.path.join(results_path, output_filename)


def _find_latest_matching_file(results_path: str, pattern: str) -> str:
    matches = sorted(glob.glob(os.path.join(results_path, pattern)), key=os.path.getmtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No files matching '{pattern}' were found in: {results_path}")
    return matches[0]


def _load_results_table(csv_file: str) -> pd.DataFrame:
    return _read_results_total_csv(csv_file)


def _read_ragged_csv(filepath: str) -> pd.DataFrame:
    """Read solution CSVs that may have irregular headers."""
    with open(filepath, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"CSV file is empty: {filepath}")

    max_width = max(len(row) for row in rows)
    padded_rows = [row + [""] * (max_width - len(row)) for row in rows]
    header = ["idx_run"] + [f"var_{i}" for i in range(max_width - 1)]
    df = pd.DataFrame(padded_rows[1:], columns=header)
    return df.replace("", np.nan)


def _read_locations(location_fp: str = OUTLETS_FILE_PATH) -> pd.DataFrame:
    if not os.path.exists(location_fp):
        raise FileNotFoundError(f"WWTP location file not found: {location_fp}")
    locations = pd.read_csv(location_fp).copy()
    required_cols = {"id", "X", "Y"}
    missing = required_cols - set(locations.columns)
    if missing:
        raise KeyError(f"Location file is missing required columns: {sorted(missing)}")

    locations["id"] = locations["id"].astype(int)
    locations["X"] = pd.to_numeric(locations["X"], errors="coerce")
    locations["Y"] = pd.to_numeric(locations["Y"], errors="coerce")
    return locations.dropna(subset=["X", "Y"])


# ============================================================================
# Selection / mode helpers
# ============================================================================

def _infer_mode(results_path: str, solutions_df: pd.DataFrame) -> str:
    path_lower = results_path.lower()
    if "genetic_pumping" in path_lower:
        return "genetic_pumping"
    if "no_pumping_n_wwtps" in path_lower:
        return "no_pumping_n_wwtps"
    if "no_pumping" in path_lower:
        return "no_pumping"

    n_vars = len([c for c in solutions_df.columns if c.startswith("var_")])
    if n_vars <= 10:
        return "no_pumping_n_wwtps"

    sample_values = []
    if len(solutions_df):
        for value in solutions_df.iloc[0, 1:].tolist():
            if pd.isna(value):
                continue
            try:
                sample_values.append(int(float(str(value).strip())))
            except Exception:
                pass
    if any(v < 0 for v in sample_values):
        return "genetic_pumping"
    return "no_pumping"


def _infer_mode_from_path(results_path: str) -> str:
    lower = results_path.lower()
    if "genetic_pumping" in lower:
        return "genetic_pumping"
    if "no_pumping_n_wwtps" in lower:
        return "no_pumping_n_wwtps"
    if "no_pumping" in lower:
        return "no_pumping"
    return os.path.basename(os.path.dirname(results_path)).lower()


def _planning_option_label(mode: str) -> str:
    labels = {
        "no_pumping": "No pumping",
        "no_pumping_n_wwtps": "Fixed-number TP location",
        "genetic_pumping": "Pumping-enabled TP location",
    }
    return labels.get(mode, mode.replace("_", " ").title())


def _run_annotation(mode: str, config_data: Optional[dict]) -> RunAnnotation:
    """Build the explanatory textbox content used in paper figures."""
    if mode == "no_pumping_n_wwtps":
        tp_mode_text = "Results for TP location for fixed number of TPs."
    else:
        tp_mode_text = "Results for TP location for variable number of TPs."

    active_modules: list[str] = []
    if mode == "genetic_pumping":
        active_modules.append("Module 2 (Pumping)")
    if isinstance(config_data, dict) and config_data.get("USE_SEWER_NETWORK_COST_REFINEMENT") is True:
        active_modules.append("Module 3 (Refined network cost)")
    if isinstance(config_data, dict) and config_data.get("USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT") is True:
        active_modules.append("Module 4 (Refined treatment costs)")

    active_modules_text = (
        "Active modules: " + ", ".join(active_modules)
        if active_modules
        else "Active modules: base workflow only"
    )
    return RunAnnotation(tp_mode_text=tp_mode_text, active_modules_text=active_modules_text)


def _annotation_text(mode: str, config_data: Optional[dict]) -> str:
    annotation = _run_annotation(mode, config_data)
    return f"{annotation.tp_mode_text}\n{annotation.active_modules_text}"


def _build_default_map_title(results_path: str, config_data: Optional[dict] = None) -> str:
    mode = _infer_mode_from_path(results_path)
    base = _planning_option_label(mode)
    if not isinstance(config_data, dict):
        return base

    def _bool_text(value: object) -> Optional[str]:
        if isinstance(value, bool):
            return "with" if value else "without"
        if isinstance(value, str):
            v = value.strip().lower()
            if v in {"true", "1", "yes"}:
                return "with"
            if v in {"false", "0", "no"}:
                return "without"
        return None

    parts = [base]
    treatment_text = _bool_text(config_data.get("USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT"))
    sewer_text = _bool_text(config_data.get("USE_SEWER_NETWORK_COST_REFINEMENT"))

    if treatment_text:
        parts.append(f"{treatment_text} treatment-train refinement")
    if sewer_text:
        parts.append(f"{sewer_text} sewer-cost refinement")
    return ", ".join(parts)


def _numeric_solution_values(row: pd.Series) -> list[int]:
    values: list[int] = []
    for value in row.iloc[1:].tolist():
        if pd.isna(value):
            continue
        text = str(value).strip()
        if not text:
            continue
        values.append(int(float(text)))
    return values


def _selection_from_solution(
    mode: str,
    solutions_df: pd.DataFrame,
    solution_idx: int,
    locations_df: pd.DataFrame,
) -> SolutionSelection:
    if solution_idx < 0 or solution_idx >= len(solutions_df):
        raise IndexError(f"solution_idx={solution_idx} is out of bounds for {len(solutions_df)} solutions")

    candidate_ids = locations_df["id"].astype(int).tolist()
    candidate_set = set(candidate_ids)
    row = solutions_df.iloc[solution_idx]
    values = _numeric_solution_values(row)

    if mode == "genetic_pumping":
        if len(values) < len(candidate_ids):
            raise ValueError(
                f"Genetic solution row contains {len(values)} values, but {len(candidate_ids)} candidates were expected."
            )
        values = values[: len(candidate_ids)]
        wwtp_nodes: list[int] = []
        wwps_nodes: list[int] = []
        candidate_nodes: list[int] = []
        wwps_edges: list[tuple[int, int]] = []
        for node_id, value in zip(candidate_ids, values):
            if value == -1:
                wwtp_nodes.append(node_id)
            elif value == -2:
                candidate_nodes.append(node_id)
            elif value >= 0:
                wwps_nodes.append(node_id)
                if value in candidate_set:
                    wwps_edges.append((node_id, value))
            else:
                candidate_nodes.append(node_id)
        return SolutionSelection(wwtp_nodes, wwps_nodes, candidate_nodes, wwps_edges)

    if mode == "no_pumping_n_wwtps":
        wwtp_nodes = [value for value in values if value in candidate_set]
        candidate_nodes = [node for node in candidate_ids if node not in set(wwtp_nodes)]
        return SolutionSelection(wwtp_nodes, [], candidate_nodes, [])

    if len(values) < len(candidate_ids):
        raise ValueError(
            f"Binary solution row contains {len(values)} values, but {len(candidate_ids)} candidates were expected."
        )
    values = values[: len(candidate_ids)]
    wwtp_nodes = [node_id for node_id, flag in zip(candidate_ids, values) if int(flag) == 1]
    candidate_nodes = [node for node in candidate_ids if node not in set(wwtp_nodes)]
    return SolutionSelection(wwtp_nodes, [], candidate_nodes, [])


def _positions_dict(locations_df: pd.DataFrame) -> dict[int, tuple[float, float]]:
    return {int(row["id"]): (float(row["X"]), float(row["Y"])) for _, row in locations_df.iterrows()}


def _build_candidate_segments(locations_df: pd.DataFrame) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    positions = _positions_dict(locations_df)
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if "connects_to" not in locations_df.columns:
        return segments

    for _, row in locations_df.iterrows():
        src = int(row["id"])
        conn = row["connects_to"]
        if pd.isna(conn):
            continue
        if isinstance(conn, str):
            tokens = [t.strip() for t in conn.split(";") if t.strip()]
        else:
            tokens = [str(int(conn))]
        for token in tokens:
            try:
                tgt = int(float(token))
            except ValueError:
                continue
            if src in positions and tgt in positions:
                segments.append((positions[src], positions[tgt]))
    return segments


def _first_existing_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _resolve_column_name(df: pd.DataFrame, requested: str, aliases: Optional[Sequence[str]] = None) -> str:
    aliases = list(aliases or [])
    if requested in df.columns:
        return requested
    for col in aliases:
        if col in df.columns:
            return col
    raise KeyError(f"None of these columns were found: {[requested] + aliases}")


def _resolve_centralization_column(df: pd.DataFrame) -> str:
    return _resolve_column_name(
        df,
        "Centralization degree Huang",
        aliases=[
            "Centralization degree Huang",
            "Centralisation degree Huang",
            "Centralization degree Huang et al.",
            "Centralisation degree Huang et al.",
        ],
    )


def _choose_population_field(gdf: "gpd.GeoDataFrame", requested: Optional[str] = None) -> Optional[str]:
    candidate_order: list[str] = []
    if requested:
        candidate_order.append(requested)
    candidate_order.extend(["sumInhabit", "suminhab/m", "sumPop_Tow", "count", "Total_pop"])

    seen: set[str] = set()
    for col in candidate_order:
        if not col or col in seen or col not in gdf.columns:
            continue
        seen.add(col)
        values = pd.to_numeric(gdf[col], errors="coerce")
        valid = values[np.isfinite(values)]
        if len(valid) == 0:
            continue
        if valid.nunique(dropna=True) > 1 and float(valid.max()) > 0:
            return col

    for col in candidate_order:
        if not col or col not in gdf.columns:
            continue
        values = pd.to_numeric(gdf[col], errors="coerce")
        valid = values[np.isfinite(values)]
        if len(valid) > 0:
            return col
    return None


def _format_summary_text(results_total_df: pd.DataFrame, solution_idx: int) -> Optional[str]:
    if solution_idx >= len(results_total_df):
        return None
    row = results_total_df.iloc[solution_idx]

    population_col = _first_existing_column(results_total_df, ["Total population supplied by WWTPs (inhab)"])
    benefits_col = _first_existing_column(results_total_df, ["Total benefits  (ILS PV)"])
    costs_col = _first_existing_column(results_total_df, ["Total costs (ILS PV)"])
    coverage_col = _first_existing_column(results_total_df, ["Coverage (region) by WWTPs", "Coverage (catchment) by WWTPs"])
    ratio_col = _first_existing_column(results_total_df, ["Benefits/costs ratio"])
    centralization_col = _first_existing_column(results_total_df, ["Centralization degree Huang"])

    lines: list[str] = []
    if population_col:
        lines.append(f"Population served: {float(row[population_col]):,.0f}")
    if benefits_col:
        lines.append(f"Total benefits: {float(row[benefits_col]) / 1e6:.2f} M ILS")
    if costs_col:
        costs_value = float(row[costs_col])
        lines.append(f"Total costs: {costs_value / 1e6:.2f} M ILS")
    else:
        costs_value = np.nan
    if ratio_col:
        lines.append(f"Benefit/cost ratio: {float(row[ratio_col]):.2f}")
    elif benefits_col and costs_col and costs_value > 0:
        lines.append(f"Benefit/cost ratio: {float(row[benefits_col]) / costs_value:.2f}")
    if coverage_col:
        lines.append(f"Coverage: {float(row[coverage_col]):.1%}")
    if centralization_col:
        lines.append(f"Centralization degree: {float(row[centralization_col]):.2f}")
    return "\n".join(lines) if lines else None


# ============================================================================
# Drawing helpers
# ============================================================================

def _plot_population_background(
    ax: plt.Axes,
    population_layer_path: Optional[str] = None,
    population_field: Optional[str] = None,
) -> None:
    if gpd is None:
        return

    layer_path = population_layer_path or DEFAULT_POPULATION_LAYER_PATH
    if not layer_path or not os.path.exists(layer_path):
        return

    try:
        gdf = gpd.read_file(layer_path)
    except Exception:
        return
    if gdf.empty or gdf.geometry.is_empty.all():
        return

    try:
        gdf.plot(ax=ax, color="0.94", linewidth=0.0, alpha=0.85, zorder=0)
    except Exception:
        return

    chosen_field = _choose_population_field(gdf, population_field)
    if not chosen_field:
        return

    values = pd.to_numeric(gdf[chosen_field], errors="coerce")
    valid_mask = np.isfinite(values) & (values > 0)
    if not valid_mask.any():
        return

    plot_gdf = gdf.loc[valid_mask].copy()
    plot_values = values.loc[valid_mask].astype(float)

    vmax = float(np.nanpercentile(plot_values.to_numpy(dtype=float), 97))
    vmax = vmax if vmax > 0 else float(plot_values.max())
    vmax = vmax if vmax > 0 else 1.0

    plot_gdf["_plot_pop"] = plot_values
    plot_gdf.plot(
        ax=ax,
        column="_plot_pop",
        cmap="Greys",
        linewidth=0.0,
        alpha=0.55,
        legend=False,
        vmin=0.0,
        vmax=vmax,
        zorder=0.5,
    )


def _scatter_nodes(ax: plt.Axes, positions: dict[int, tuple[float, float]], nodes: Iterable[int], **kwargs) -> None:
    nodes = [node for node in nodes if node in positions]
    if not nodes:
        return
    xy = np.array([positions[node] for node in nodes], dtype=float)
    ax.scatter(xy[:, 0], xy[:, 1], **kwargs)


def _draw_node_labels(
    ax: plt.Axes,
    positions: dict[int, tuple[float, float]],
    *,
    candidate_nodes: Iterable[int],
    selected_wwtp_nodes: Iterable[int],
    selected_wwps_nodes: Iterable[int],
    candidate_fontsize: float = CANDIDATE_LABEL_SIZE,
    selected_fontsize: float = SELECTED_LABEL_SIZE,
) -> None:
    selected_wwtp_nodes = list(selected_wwtp_nodes)
    selected_wwps_nodes = list(selected_wwps_nodes)
    selected_nodes = set(selected_wwtp_nodes) | set(selected_wwps_nodes)

    for node in candidate_nodes:
        if node in selected_nodes or node not in positions:
            continue
        x, y = positions[node]
        ax.text(
            x,
            y,
            str(node),
            fontsize=candidate_fontsize,
            fontweight=CANDIDATE_LABEL_WEIGHT,
            color=CANDIDATE_LABEL_COLOR,
            ha="center",
            va="center",
            zorder=3.3,
        )

    for node in selected_wwtp_nodes:
        if node not in positions:
            continue
        x, y = positions[node]
        ax.text(
            x,
            y,
            str(node),
            fontsize=selected_fontsize,
            fontweight=SELECTED_LABEL_WEIGHT,
            color=WWTP_LABEL_COLOR,
            ha="center",
            va="center",
            zorder=6,
        )

    for node in selected_wwps_nodes:
        if node not in positions:
            continue
        x, y = positions[node]
        ax.text(
            x,
            y,
            str(node),
            fontsize=selected_fontsize,
            fontweight=SELECTED_LABEL_WEIGHT,
            color=WWPS_LABEL_COLOR,
            ha="center",
            va="center",
            zorder=6,
        )


def _add_figure_textbox(ax: plt.Axes, text: str, *, loc: str = "lower left") -> None:
    positions = {
        "lower left": (0.02, 0.02, "left", "bottom"),
        "upper left": (0.02, 0.93, "left", "top"),
        "lower right": (0.98, 0.02, "right", "bottom"),
        "upper right": (0.98, 0.98, "right", "top"),
    }
    x, y, ha, va = positions.get(loc, positions["lower left"])
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=TEXTBOX_FONT_SIZE,
        ha=ha,
        va=va,
        bbox=dict(
            facecolor=SUMMARY_BOX_FACE_COLOR,
            edgecolor=SUMMARY_BOX_EDGE_COLOR,
            boxstyle=f"round,pad={SUMMARY_BOX_PAD}",
            alpha=SUMMARY_BOX_ALPHA,
        ),
        zorder=20,
    )


def _legend_elements(mode: str, show_candidate_nodes: bool) -> list[Line2D]:
    legend_elements = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=MAP_WWTP_NODE_COLOR, markeredgecolor="black", markersize=9, label="WWTP"),
        Line2D([0], [0], color=MAP_CONNECTION_COLOR, lw=MAP_CONNECTION_LINE_WIDTH, linestyle="-", label="Connection"),
    ]
    if mode == "genetic_pumping":
        legend_elements.append(
            Line2D([0], [0], marker="o", color="none", markerfacecolor=MAP_WWPS_NODE_COLOR, markeredgecolor="black", markersize=9, label="WWPS")
        )
        legend_elements.append(
            Line2D([0], [0], color=MAP_PUMPING_COLOR, lw=MAP_PUMPING_LINE_WIDTH, linestyle="-", label="Pumping direction")
        )
    if show_candidate_nodes:
        legend_elements.append(
            Line2D([0], [0], marker="o", color="none", markerfacecolor=MAP_CANDIDATE_NODE_COLOR, markeredgecolor=MAP_CANDIDATE_NODE_EDGE_COLOR, markeredgewidth=MAP_CANDIDATE_NODE_EDGE_WIDTH, markersize=8, label="Candidate")
        )
    return legend_elements


def _draw_map_on_axis(
    ax: plt.Axes,
    *,
    solution_idx: int,
    results_path: str,
    title: Optional[str],
    show_population_background: bool,
    population_layer_path: Optional[str],
    population_field: Optional[str],
    show_summary: bool,
    show_node_labels: bool,
    show_candidate_nodes: bool,
    config_data: Optional[dict],
) -> tuple[str, int]:
    locations_df = _read_locations()
    solutions_file = _find_latest_matching_file(results_path, "solutions_*.csv")
    solutions_df = _read_ragged_csv(solutions_file)
    mode = _infer_mode(results_path, solutions_df)
    selection = _selection_from_solution(mode, solutions_df, solution_idx, locations_df)
    positions = _positions_dict(locations_df)
    candidate_segments = _build_candidate_segments(locations_df)

    if show_population_background:
        _plot_population_background(ax, population_layer_path, population_field)

    for (x1, y1), (x2, y2) in candidate_segments:
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle=MAP_CONNECTION_ARROW_STYLE,
            mutation_scale=MAP_CONNECTION_ARROW_SCALE,
            linewidth=MAP_CONNECTION_LINE_WIDTH,
            color=MAP_CONNECTION_COLOR,
            alpha=MAP_CONNECTION_LINE_ALPHA,
            shrinkA=8,
            shrinkB=10,
            zorder=1,
        )
        ax.add_patch(arrow)

    for src, tgt in selection.wwps_edges:
        if src not in positions or tgt not in positions:
            continue
        arrow = FancyArrowPatch(
            positions[src],
            positions[tgt],
            arrowstyle=MAP_PUMPING_ARROW_STYLE,
            mutation_scale=MAP_PUMPING_ARROW_SCALE,
            linewidth=MAP_PUMPING_LINE_WIDTH,
            color=MAP_PUMPING_COLOR,
            alpha=MAP_PUMPING_LINE_ALPHA,
            shrinkA=10,
            shrinkB=10,
            zorder=4,
        )
        ax.add_patch(arrow)

    if show_candidate_nodes:
        _scatter_nodes(
            ax,
            positions,
            selection.candidate_nodes,
            s=CANDIDATE_NODE_SIZE,
            c=MAP_CANDIDATE_NODE_COLOR,
            edgecolors=MAP_CANDIDATE_NODE_EDGE_COLOR,
            linewidths=MAP_CANDIDATE_NODE_EDGE_WIDTH,
            alpha=MAP_CANDIDATE_NODE_ALPHA,
            zorder=2.2,
        )

    _scatter_nodes(
        ax,
        positions,
        selection.wwtp_nodes,
        s=WWTP_NODE_SIZE,
        c=MAP_WWTP_NODE_COLOR,
        edgecolors=MAP_SELECTED_NODE_EDGE_COLOR,
        linewidths=MAP_SELECTED_NODE_EDGE_WIDTH,
        zorder=5,
    )
    _scatter_nodes(
        ax,
        positions,
        selection.wwps_nodes,
        s=WWPS_NODE_SIZE,
        c=MAP_WWPS_NODE_COLOR,
        edgecolors=MAP_SELECTED_NODE_EDGE_COLOR,
        linewidths=MAP_SELECTED_NODE_EDGE_WIDTH,
        zorder=5,
    )

    if show_node_labels:
        _draw_node_labels(
            ax,
            positions,
            candidate_nodes=locations_df["id"].astype(int).tolist(),
            selected_wwtp_nodes=selection.wwtp_nodes,
            selected_wwps_nodes=selection.wwps_nodes,
        )

    ax.set_title(title or f"Selected compromise solution (idx {solution_idx})", fontsize=TITLE_FONT_SIZE)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()

    if SHOW_RUN_ANNOTATION_TEXTBOX:
        _add_figure_textbox(ax, _annotation_text(mode, config_data), loc="upper left")

    if show_summary:
        results_total_file = _find_latest_matching_file(results_path, "results_total_*.csv")
        results_total_df = _read_results_total_csv(results_total_file)
        summary = _format_summary_text(results_total_df, solution_idx)
        if summary:
            _add_figure_textbox(ax, summary, loc="lower left")

    ax.legend(
        handles=_legend_elements(mode, show_candidate_nodes),
        loc="upper right",
        frameon=True,
        facecolor="white",
        fontsize=LEGEND_FONT_SIZE,
        title_fontsize=LEGEND_FONT_SIZE,
    )
    return mode, solution_idx


# ============================================================================
# Public map / pareto figure functions
# ============================================================================

def plot_wwtp_solution_networkx(
    solution_idx: int,
    results_path: str,
    output_filename: str,
    *,
    title: Optional[str] = None,
    show_population_background: bool = True,
    population_layer_path: Optional[str] = None,
    population_field: Optional[str] = None,
    show_summary: bool = False,
    show_node_labels: bool = True,
    show_candidate_nodes: bool = True,
    config_data: Optional[dict] = None,
) -> str:
    """Create a paper-ready map for one Operwas solution."""
    output_path = _resolve_output_path(results_path, output_filename)
    _ensure_parent_dir(output_path)

    fig, ax = plt.subplots(figsize=MAP_FIGSIZE)
    _draw_map_on_axis(
        ax,
        solution_idx=solution_idx,
        results_path=results_path,
        title=title,
        show_population_background=show_population_background,
        population_layer_path=population_layer_path,
        population_field=population_field,
        show_summary=show_summary,
        show_node_labels=show_node_labels,
        show_candidate_nodes=show_candidate_nodes,
        config_data=config_data,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Map saved to {output_path}")
    return output_path


def _pareto_mask_maximize(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    order = np.argsort(-x)
    mask = np.zeros(len(x), dtype=bool)
    best_y = -np.inf
    for idx in order:
        if y[idx] > best_y:
            mask[idx] = True
            best_y = y[idx]
    return mask


def _prepare_pareto_selection(
    csv_file: str,
    x_col: str,
    y_col: str,
    *,
    weight_x: float = 1.0,
    weight_y: float = 1.0,
    selected_index: Optional[int] = None,
) -> ParetoSelection:
    data = _load_results_table(csv_file)
    x_col = _resolve_column_name(data, x_col, aliases=["Coverage (catchment) by WWTPs", "Coverage (region) by WWTPs"])
    y_col = _resolve_column_name(data, y_col, aliases=["Benefits/costs ratio"])
    centralization_col = _resolve_centralization_column(data)

    clean = data[[x_col, y_col, centralization_col]].apply(pd.to_numeric, errors="coerce")
    valid_mask = clean.notna().all(axis=1)
    valid = clean.loc[valid_mask].copy()
    if valid.empty:
        raise ValueError(
            f"No numeric rows were found for columns '{x_col}', '{y_col}', and '{centralization_col}'."
        )

    original_indices = valid.index.to_numpy(dtype=int)
    x = valid[x_col].to_numpy(dtype=float)
    y = valid[y_col].to_numpy(dtype=float)
    centralization = valid[centralization_col].to_numpy(dtype=float)

    pareto_mask = _pareto_mask_maximize(x, y)
    pareto_x = x[pareto_mask]
    pareto_y = y[pareto_mask]
    pareto_centralization = centralization[pareto_mask]
    pareto_original_indices = original_indices[pareto_mask]

    def _normalize(values: np.ndarray) -> np.ndarray:
        span = values.max() - values.min()
        if span == 0:
            return np.ones_like(values)
        return (values - values.min()) / span

    x_norm = _normalize(pareto_x)
    y_norm = _normalize(pareto_y)
    distances = np.sqrt((weight_x * (1.0 - x_norm)) ** 2 + (weight_y * (1.0 - y_norm)) ** 2)
    auto_local_idx = int(np.argmin(distances))
    auto_original_idx = int(pareto_original_indices[auto_local_idx])

    if selected_index is None:
        best_original_idx = auto_original_idx
        selected_x = float(pareto_x[auto_local_idx])
        selected_y = float(pareto_y[auto_local_idx])
        selected_centralization = float(pareto_centralization[auto_local_idx])
    else:
        if int(selected_index) not in data.index:
            raise IndexError(f"selected_index={selected_index} is not a valid row index in {csv_file}")
        selected_row = data.loc[int(selected_index), [x_col, y_col, centralization_col]].apply(
            pd.to_numeric,
            errors="coerce",
        )
        if selected_row.isna().any():
            raise ValueError(
                f"selected_index={selected_index} does not contain numeric values for "
                f"{x_col}, {y_col}, and {centralization_col}"
            )
        best_original_idx = int(selected_index)
        selected_x = float(selected_row[x_col])
        selected_y = float(selected_row[y_col])
        selected_centralization = float(selected_row[centralization_col])

    return ParetoSelection(
        x=x,
        y=y,
        centralization=centralization,
        pareto_x=pareto_x,
        pareto_y=pareto_y,
        pareto_centralization=pareto_centralization,
        selected_x=selected_x,
        selected_y=selected_y,
        selected_centralization=selected_centralization,
        best_original_idx=best_original_idx,
        x_col=x_col,
        y_col=y_col,
        centralization_col=centralization_col,
    )


def _draw_pareto_on_axis(
    ax: plt.Axes,
    selection: ParetoSelection,
    *,
    title: str,
    annotate_selected: bool = True,
    note_text: Optional[str] = None,
) -> None:
    cmap = plt.get_cmap(PARETO_CMAP_NAME)
    vmin = float(np.nanmin(selection.centralization))
    vmax = float(np.nanmax(selection.centralization))
    if np.isclose(vmin, vmax):
        vmin -= 1e-9
        vmax += 1e-9

    all_points_handle = ax.scatter(
        selection.x,
        selection.y,
        c=selection.centralization,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=ALL_SOLUTIONS_SIZE,
        alpha=PARETO_ALL_POINTS_ALPHA,
        edgecolors="none",
        label="All solutions",
        zorder=1,
    )

    order = np.argsort(selection.pareto_x)
    ax.plot(
        selection.pareto_x[order],
        selection.pareto_y[order],
        linestyle="--",
        linewidth=PARETO_FRONT_LINE_WIDTH,
        color=PARETO_FRONT_LINE_COLOR,
        alpha=PARETO_FRONT_LINE_ALPHA,
        zorder=2,
    )
    ax.scatter(
        selection.pareto_x,
        selection.pareto_y,
        c=selection.pareto_centralization,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=PARETO_POINT_SIZE,
        alpha=PARETO_FRONT_POINT_ALPHA,
        edgecolors="black",
        linewidths=0.35,
        label="Pareto front",
        zorder=3,
    )
    ax.scatter(
        selection.selected_x,
        selection.selected_y,
        c=[selection.selected_centralization],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=COMPROMISE_SIZE,
        alpha=PARETO_SELECTED_ALPHA,
        marker="*",
        edgecolors="black",
        linewidths=COMPROMISE_EDGE_WIDTH,
        label=f"Selected compromise (idx {selection.best_original_idx})",
        zorder=4,
    )

    if annotate_selected:
        ax.annotate(
            f"Compromise\nidx {selection.best_original_idx}",
            xy=(selection.selected_x, selection.selected_y),
            xytext=(12, 12),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=TEXTBOX_FONT_SIZE,
            bbox=dict(facecolor="white", edgecolor="0.5", boxstyle="round,pad=0.25", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="0.25", lw=1.0),
        )

    ax.set_xlabel(selection.x_col, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel(selection.y_col, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)

    if note_text and SHOW_RUN_ANNOTATION_TEXTBOX:
        _add_figure_textbox(ax, note_text, loc="upper left")

    cbar = ax.figure.colorbar(all_points_handle, ax=ax)
    cbar.ax.tick_params(labelsize=LEGEND_FONT_SIZE)
    cbar.set_label(PARETO_COLORBAR_LABEL, fontsize=LEGEND_FONT_SIZE)


def plot_pareto_front(
    pareto_solutions,
    all_solutions,
    xlabel: str,
    ylabel: str,
    title: str,
    filename: str,
) -> str:
    if not pareto_solutions:
        raise ValueError("No Pareto-optimal solutions were provided.")

    _ensure_parent_dir(filename)
    fig, ax = plt.subplots(figsize=PARETO_FIGSIZE)

    if all_solutions:
        all_x = [float(sol.objectives[1]) for sol in all_solutions]
        all_y = [float(sol.objectives[0]) for sol in all_solutions]
        ax.scatter(all_x, all_y, c="0.75", s=ALL_SOLUTIONS_SIZE, alpha=0.65, label="All solutions", zorder=1)

    pareto_x = np.array([float(sol.objectives[1]) for sol in pareto_solutions], dtype=float)
    pareto_y = np.array([float(sol.objectives[0]) for sol in pareto_solutions], dtype=float)
    order = np.argsort(pareto_x)
    ax.plot(pareto_x[order], pareto_y[order], linestyle="--", linewidth=1.4, color="tab:red", alpha=0.95, zorder=2)
    ax.scatter(pareto_x, pareto_y, c="tab:red", s=PARETO_POINT_SIZE, alpha=0.95, label="Pareto front", zorder=3)

    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=LEGEND_FONT_SIZE)

    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Pareto plot saved to {filename}")
    return filename


def plot_pareto_front_from_csv_file(
    csv_file: str,
    x_col: str,
    y_col: str,
    results_path: str,
    plot_filename: str,
    *,
    weight_x: float = 1.0,
    weight_y: float = 1.0,
    title: str = "Pareto front and selected compromise solution",
    annotate_selected: bool = True,
    selected_index: Optional[int] = None,
    config_data: Optional[dict] = None,
) -> int:
    selection = _prepare_pareto_selection(
        csv_file,
        x_col,
        y_col,
        weight_x=weight_x,
        weight_y=weight_y,
        selected_index=selected_index,
    )

    output_path = _resolve_output_path(results_path, plot_filename)
    _ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=PARETO_FIGSIZE)
    mode = _infer_mode_from_path(results_path)
    _draw_pareto_on_axis(
        ax,
        selection,
        title=title,
        annotate_selected=annotate_selected,
        note_text=_annotation_text(mode, config_data),
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Pareto plot saved to {output_path}")
    print(
        f"Selected compromise point (original index {selection.best_original_idx}): "
        f"{selection.selected_x:.6g}, {selection.selected_y:.6g}"
    )
    return selection.best_original_idx


# ============================================================================
# Combined paper figures
# ============================================================================

def combine_saved_figures_horizontally(
    left_figure_path: str,
    right_figure_path: str,
    output_filename: str,
    *,
    combined_title: Optional[str] = None,
    panel_labels: Sequence[str] = ("(a)", "(b)"),
    figsize: tuple[float, float] = COMBINED_FIGSIZE,
) -> str:
    left_path = os.path.abspath(left_figure_path)
    right_path = os.path.abspath(right_figure_path)
    if not os.path.exists(left_path):
        raise FileNotFoundError(f"Left figure not found: {left_path}")
    if not os.path.exists(right_path):
        raise FileNotFoundError(f"Right figure not found: {right_path}")

    _ensure_parent_dir(output_filename)
    left_img = plt.imread(left_path)
    right_img = plt.imread(right_path)

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    for ax, img, label in zip(axes, (left_img, right_img), panel_labels):
        ax.imshow(img)
        ax.axis("off")
        if label:
            ax.text(
                0.015,
                0.985,
                str(label),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=PANEL_LABEL_FONT_SIZE,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.7", alpha=0.9),
            )

    if combined_title:
        fig.suptitle(combined_title, fontsize=TITLE_FONT_SIZE + 1)

    fig.savefig(output_filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Combined horizontal figure saved to {output_filename}")
    return output_filename


def generate_combined_paper_figure(
    results_path: str,
    *,
    output_filename: str,
    x_col: str = "Coverage (catchment) by WWTPs",
    y_col: str = "Benefits/costs ratio",
    pareto_title: str = "Pareto front and selected compromise solution",
    map_title: Optional[str] = None,
    compromise_idx: Optional[int] = None,
    show_population_background: bool = True,
    show_summary: bool = False,
    show_node_labels: bool = True,
    show_candidate_nodes: bool = True,
    config_data: Optional[dict] = None,
) -> tuple[str, int]:
    """Render the Pareto and map panels together in one professional figure."""
    results_total_csv = _find_latest_matching_file(results_path, "results_total_*.csv")
    pareto_selection = _prepare_pareto_selection(results_total_csv, x_col, y_col, selected_index=compromise_idx)
    compromise_idx = pareto_selection.best_original_idx
    mode = _infer_mode_from_path(results_path)

    _ensure_parent_dir(output_filename)
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=COMBINED_FIGSIZE,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.25]},
    )

    _draw_pareto_on_axis(
        ax1,
        pareto_selection,
        title=pareto_title,
        annotate_selected=True,
        note_text=_annotation_text(mode, config_data),
    )
    _draw_map_on_axis(
        ax2,
        solution_idx=compromise_idx,
        results_path=results_path,
        title=map_title or _build_default_map_title(results_path, config_data),
        show_population_background=show_population_background,
        population_layer_path=None,
        population_field=None,
        show_summary=show_summary,
        show_node_labels=show_node_labels,
        show_candidate_nodes=show_candidate_nodes,
        config_data=config_data,
    )

    for ax, label in zip((ax1, ax2), ("(a)", "(b)")):
        ax.text(
            0.015,
            0.985,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=PANEL_LABEL_FONT_SIZE,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.75", alpha=0.95),
            zorder=30,
        )

    fig.savefig(output_filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Professional combined horizontal figure saved to {output_filename}")
    return output_filename, compromise_idx


def get_latest_results_folder(base_path: str) -> str:
    run_dirs = [d for d in os.listdir(base_path) if d.startswith("run_")]
    run_dirs = sorted(run_dirs, key=lambda d: os.path.getmtime(os.path.join(base_path, d)), reverse=True)
    if not run_dirs:
        raise FileNotFoundError(f"No run_* folders found under: {base_path}")
    return os.path.join(base_path, run_dirs[0])


def generate_paper_figures(
    results_path: str,
    *,
    x_col: str = "Coverage (catchment) by WWTPs",
    y_col: str = "Benefits/costs ratio",
    pareto_filename: Optional[str] = None,
    map_filename: Optional[str] = None,
    pareto_title: Optional[str] = None,
    map_title: Optional[str] = None,
    compromise_idx: Optional[int] = None,
    show_population_background: bool = True,
    show_summary: bool = False,
    show_node_labels: bool = True,
    show_candidate_nodes: bool = True,
    config_data: Optional[dict] = None,
) -> tuple[str, str, int]:
    results_total_csv = _find_latest_matching_file(results_path, "results_total_*.csv")
    if pareto_filename is None:
        pareto_filename = os.path.join(results_path, "pareto_front_compromise.png")
    if map_filename is None:
        map_filename = os.path.join(results_path, "solution_map_compromise.png")

    compromise_idx = plot_pareto_front_from_csv_file(
        results_total_csv,
        x_col=x_col,
        y_col=y_col,
        results_path=results_path,
        plot_filename=pareto_filename,
        title=pareto_title or "",
        selected_index=compromise_idx,
        config_data=config_data,
    )

    plot_wwtp_solution_networkx(
        solution_idx=compromise_idx,
        results_path=results_path,
        output_filename=map_filename,
        title=map_title or _build_default_map_title(results_path, config_data),
        show_population_background=show_population_background,
        show_summary=show_summary,
        show_node_labels=show_node_labels,
        show_candidate_nodes=show_candidate_nodes,
        config_data=config_data,
    )
    return pareto_filename, map_filename, compromise_idx


# ============================================================================
# Pareto-node frequency heatmaps
# ============================================================================

def get_pareto_solution_indices_from_run(
    results_path: str,
    *,
    x_col: str = "Coverage (catchment) by WWTPs",
    y_col: str = "Benefits/costs ratio",
) -> list[int]:
    results_total_csv = _find_latest_matching_file(results_path, "results_total_*.csv")
    data = _load_results_table(results_total_csv)

    x_col = _resolve_column_name(data, x_col, aliases=["Coverage (catchment) by WWTPs", "Coverage (region) by WWTPs"])
    y_col = _resolve_column_name(data, y_col, aliases=["Benefits/costs ratio"])

    clean = data[[x_col, y_col]].apply(pd.to_numeric, errors="coerce")
    valid_mask = clean.notna().all(axis=1)
    valid = clean.loc[valid_mask].copy()
    if valid.empty:
        raise ValueError(f"No numeric rows were found for columns '{x_col}' and '{y_col}'.")

    original_indices = valid.index.to_numpy(dtype=int)
    x = valid[x_col].to_numpy(dtype=float)
    y = valid[y_col].to_numpy(dtype=float)
    pareto_mask = _pareto_mask_maximize(x, y)
    return original_indices[pareto_mask].tolist()


def compute_pareto_node_selection_frequencies(
    results_path: str,
    *,
    x_col: str = "Coverage (catchment) by WWTPs",
    y_col: str = "Benefits/costs ratio",
) -> tuple[pd.DataFrame, str, list[int]]:
    locations_df = _read_locations().copy()
    solutions_file = _find_latest_matching_file(results_path, "solutions_*.csv")
    solutions_df = _read_ragged_csv(solutions_file)
    mode = _infer_mode(results_path, solutions_df)
    pareto_indices = get_pareto_solution_indices_from_run(results_path, x_col=x_col, y_col=y_col)

    wwtp_counts = {int(node_id): 0 for node_id in locations_df["id"].astype(int)}
    wwps_counts = {int(node_id): 0 for node_id in locations_df["id"].astype(int)}

    for solution_idx in pareto_indices:
        selection = _selection_from_solution(mode, solutions_df, int(solution_idx), locations_df)
        for node in selection.wwtp_nodes:
            wwtp_counts[int(node)] += 1
        for node in selection.wwps_nodes:
            wwps_counts[int(node)] += 1

    n_pareto = max(len(pareto_indices), 1)
    locations_df["wwtp_count"] = locations_df["id"].astype(int).map(wwtp_counts).fillna(0).astype(int)
    locations_df["wwps_count"] = locations_df["id"].astype(int).map(wwps_counts).fillna(0).astype(int)
    locations_df["wwtp_freq"] = locations_df["wwtp_count"] / n_pareto
    locations_df["wwps_freq"] = locations_df["wwps_count"] / n_pareto
    locations_df["wwtp_freq_pct"] = 100.0 * locations_df["wwtp_freq"]
    locations_df["wwps_freq_pct"] = 100.0 * locations_df["wwps_freq"]
    return locations_df, mode, pareto_indices


def _plot_frequency_panel(
    ax: plt.Axes,
    fig: plt.Figure,
    locations_df: pd.DataFrame,
    *,
    value_col: str,
    title: str,
    show_population_background: bool = True,
    population_layer_path: Optional[str] = None,
    population_field: Optional[str] = None,
    show_candidate_connections: bool = True,
    show_node_labels: bool = True,
    node_size: float = HEATMAP_NODE_SIZE,
    label_fontsize: int = HEATMAP_LABEL_SIZE,
) -> None:
    positions = _positions_dict(locations_df)
    candidate_ids = locations_df["id"].astype(int).tolist()
    candidate_segments = _build_candidate_segments(locations_df)

    if show_population_background:
        _plot_population_background(ax, population_layer_path, population_field)

    if show_candidate_connections:
        for (x1, y1), (x2, y2) in candidate_segments:
            arrow = FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle=MAP_CONNECTION_ARROW_STYLE,
                mutation_scale=MAP_CONNECTION_ARROW_SCALE,
                linewidth=MAP_CONNECTION_LINE_WIDTH,
                color=MAP_CONNECTION_COLOR,
                alpha=MAP_CONNECTION_LINE_ALPHA,
                shrinkA=10,
                shrinkB=10,
                zorder=1,
            )
            ax.add_patch(arrow)

    values = locations_df[value_col].astype(float).to_numpy()
    zero_nodes = [node for node, value in zip(candidate_ids, values) if value <= 0]
    positive_nodes = [node for node, value in zip(candidate_ids, values) if value > 0]
    positive_values = np.array([value for value in values if value > 0], dtype=float)

    _scatter_nodes(
        ax,
        positions,
        zero_nodes,
        s=node_size,
        c=HEATMAP_NEVER_SELECTED_COLOR,
        edgecolors=HEATMAP_NODE_EDGE_COLOR,
        linewidths=HEATMAP_NODE_EDGE_WIDTH,
        alpha=0.95,
        zorder=2,
    )

    heatmap_handle = None
    if len(positive_nodes):
        cmap = LinearSegmentedColormap.from_list("yellow_to_red", HEATMAP_CMAP_COLORS)
        vmin = float(positive_values.min())
        vmax = float(positive_values.max())
        if np.isclose(vmin, vmax):
            vmin = 0.0

        xy = np.array([positions[node] for node in positive_nodes if node in positions], dtype=float)
        heatmap_handle = ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=node_size,
            c=positive_values,
            cmap=cmap,
            vmin=vmin,
            vmax=max(vmax, 1e-9),
            edgecolors=HEATMAP_NODE_EDGE_COLOR,
            linewidths=HEATMAP_NODE_EDGE_WIDTH,
            alpha=0.98,
            zorder=3,
        )

    if show_node_labels:
        for _, row in locations_df.iterrows():
            node = int(row["id"])
            if node not in positions:
                continue
            x, y = positions[node]
            ax.text(
                x,
                y,
                str(node),
                fontsize=label_fontsize,
                color="black",
                fontweight="bold" if float(row[value_col]) > 0 else "normal",
                ha="center",
                va="center",
                zorder=4,
            )

    ax.set_title(title, fontsize=TITLE_FONT_SIZE + 2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()

    legend_elements = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=HEATMAP_NEVER_SELECTED_COLOR, markeredgecolor="black", markersize=9, label="Never selected"),
    ]
    if show_candidate_connections:
        legend_elements.append(
            Line2D([0], [0], color=MAP_CONNECTION_COLOR, lw=MAP_CONNECTION_LINE_WIDTH, linestyle="-", label="Connection")
        )
    ax.legend(handles=legend_elements, loc="upper right", frameon=True, facecolor="white", fontsize=LEGEND_FONT_SIZE)

    if heatmap_handle is not None:
        cbar = fig.colorbar(heatmap_handle, ax=ax, fraction=0.045, pad=0.02)
        cbar.ax.tick_params(labelsize=HEATMAP_COLORBAR_FONT_SIZE)
        cbar.set_label("Selection frequency on Pareto front (%)", rotation=90, fontsize=HEATMAP_COLORBAR_FONT_SIZE)
    else:
        _add_figure_textbox(ax, "No selected nodes on Pareto front", loc="lower left")


def plot_pareto_node_frequency_heatmap(
    results_path: str,
    output_filename: str,
    *,
    x_col: str = "Coverage (catchment) by WWTPs",
    y_col: str = "Benefits/costs ratio",
    title: Optional[str] = None,
    show_population_background: bool = True,
    population_layer_path: Optional[str] = None,
    population_field: Optional[str] = None,
    show_candidate_connections: bool = True,
    show_node_labels: bool = True,
    node_size: float = HEATMAP_NODE_SIZE,
    label_fontsize: int = HEATMAP_LABEL_SIZE,
) -> tuple[str, pd.DataFrame, list[int]]:
    output_path = _resolve_output_path(results_path, output_filename)
    _ensure_parent_dir(output_path)

    freq_df, mode, pareto_indices = compute_pareto_node_selection_frequencies(results_path, x_col=x_col, y_col=y_col)

    if mode == "genetic_pumping":
        fig, axes = plt.subplots(1, 2, figsize=HEATMAP_FIGSIZE_GENETIC)
        panel_specs = [
            ("wwtp_freq_pct", "WWTP selection frequency"),
            ("wwps_freq_pct", "WWPS selection frequency"),
        ]
        for ax, (value_col, panel_title) in zip(axes, panel_specs):
            _plot_frequency_panel(
                ax,
                fig,
                freq_df,
                value_col=value_col,
                title=panel_title,
                show_population_background=show_population_background,
                population_layer_path=population_layer_path,
                population_field=population_field,
                show_candidate_connections=show_candidate_connections,
                show_node_labels=show_node_labels,
                node_size=node_size,
                label_fontsize=label_fontsize,
            )
        if title:
            fig.suptitle(title, fontsize=TITLE_FONT_SIZE + 4, y=0.98)
    else:
        fig, ax = plt.subplots(1, 1, figsize=HEATMAP_FIGSIZE)
        _plot_frequency_panel(
            ax,
            fig,
            freq_df,
            value_col="wwtp_freq_pct",
            title=title or "WWTP selection frequency",
            show_population_background=show_population_background,
            population_layer_path=population_layer_path,
            population_field=population_field,
            show_candidate_connections=show_candidate_connections,
            show_node_labels=show_node_labels,
            node_size=node_size,
            label_fontsize=label_fontsize,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Pareto-node heatmap saved to {output_path}")
    print(f"Number of Pareto solutions used: {len(pareto_indices)}")
    return output_path, freq_df, pareto_indices


# ============================================================================
# One graph with all experiment Pareto fronts and selected tradeoffs
# ============================================================================

def plot_all_experiments_pareto_fronts(
    manifest_df: pd.DataFrame,
    output_filename: str,
    *,
    figure_manifest_df: Optional[pd.DataFrame] = None,
    x_col: str = "Coverage (catchment) by WWTPs",
    y_col: str = "Benefits/costs ratio",
    show_all_points: bool = False,
    title: str = "All Pareto fronts and selected tradeoffs",
) -> pd.DataFrame:
    """Overlay all experiment Pareto fronts and selected tradeoffs in one figure.

    Parameters
    ----------
    manifest_df:
        DataFrame with at least ``Experiment ID`` and ``Run directory`` columns.
    output_filename:
        PNG/PDF path for the combined figure.
    figure_manifest_df:
        Optional table with a ``Compromise index`` column to reuse already-chosen
        tradeoff points. If omitted, the function auto-selects them.
    """
    if "Experiment ID" not in manifest_df.columns or "Run directory" not in manifest_df.columns:
        raise KeyError("manifest_df must contain 'Experiment ID' and 'Run directory' columns")

    output_path = os.path.abspath(output_filename)
    _ensure_parent_dir(output_path)
    summary_csv = str(Path(output_path).with_suffix(".csv"))

    prepared_runs: list[dict[str, object]] = []
    all_centralization_values: list[float] = []

    for _, exp in manifest_df.iterrows():
        exp_id = str(exp["Experiment ID"])
        run_dir = str(exp.get("Run directory", "")).strip()
        if not run_dir:
            print(f"Skipping {exp_id}: empty run directory")
            continue

        run_dir_path = Path(run_dir)
        if not run_dir_path.exists():
            print(f"Skipping {exp_id}: run directory does not exist -> {run_dir_path}")
            continue

        try:
            results_total_csv = _find_latest_matching_file(str(run_dir_path), "results_total_*.csv")
            selection = _prepare_pareto_selection(results_total_csv, x_col, y_col)

            if figure_manifest_df is not None and not figure_manifest_df.empty and "Compromise index" in figure_manifest_df.columns:
                row = figure_manifest_df.loc[figure_manifest_df["Experiment ID"] == exp_id]
                if not row.empty:
                    selected_idx = int(row.iloc[0]["Compromise index"])
                    selection = _prepare_pareto_selection(results_total_csv, x_col, y_col, selected_index=selected_idx)

            prepared_runs.append(
                {
                    "Experiment ID": exp_id,
                    "Run directory": str(run_dir_path),
                    "Results CSV": str(results_total_csv),
                    "selection": selection,
                }
            )
            all_centralization_values.extend(selection.centralization.tolist())
        except Exception as exc:
            print(f"Skipping {exp_id}: {exc}")

    if not prepared_runs:
        summary_df = pd.DataFrame()
        summary_df.to_csv(summary_csv, index=False)
        print(f"Combined Pareto figure was not created because no valid runs were found.")
        print(f"Summary CSV saved to {summary_csv}")
        return summary_df

    vmin = float(np.nanmin(all_centralization_values))
    vmax = float(np.nanmax(all_centralization_values))
    if np.isclose(vmin, vmax):
        vmin -= 1e-9
        vmax += 1e-9
    cmap = plt.get_cmap(PARETO_CMAP_NAME)

    fig, ax = plt.subplots(figsize=(11, 8))
    colorbar_handle = None
    records: list[dict[str, object]] = []

    for item in prepared_runs:
        exp_id = str(item["Experiment ID"])
        run_dir_path = Path(str(item["Run directory"]))
        results_total_csv = str(item["Results CSV"])
        selection: ParetoSelection = item["selection"]  # type: ignore[assignment]

        if show_all_points:
            colorbar_handle = ax.scatter(
                selection.x,
                selection.y,
                s=ALL_SOLUTIONS_SIZE,
                alpha=0.12,
                c=selection.centralization,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                edgecolors="none",
                zorder=1,
            )

        order = np.argsort(selection.pareto_x)
        ax.plot(
            selection.pareto_x[order],
            selection.pareto_y[order],
            linewidth=2.0,
            alpha=0.45,
            color="black",
            zorder=2,
        )
        colorbar_handle = ax.scatter(
            selection.pareto_x,
            selection.pareto_y,
            s=42,
            alpha=0.95,
            c=selection.pareto_centralization,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors="black",
            linewidths=0.4,
            zorder=3,
        )

        ax.scatter(
            selection.selected_x,
            selection.selected_y,
            s=260,
            marker="*",
            c=[selection.selected_centralization],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors="black",
            linewidths=1.0,
            zorder=5,
        )
        ax.annotate(
            exp_id,
            xy=(selection.selected_x, selection.selected_y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold",
            color="black",
            bbox=dict(facecolor="white", edgecolor="0.5", alpha=0.85, pad=0.2),
            zorder=6,
        )

        records.append(
            {
                "Experiment ID": exp_id,
                "Run directory": str(run_dir_path),
                "Results CSV": str(results_total_csv),
                "X column": selection.x_col,
                "Y column": selection.y_col,
                "Centralization column": selection.centralization_col,
                "Selected compromise index": selection.best_original_idx,
                "Selected x": selection.selected_x,
                "Selected y": selection.selected_y,
                "Selected centralization": selection.selected_centralization,
                "Number of Pareto points": len(selection.pareto_x),
            }
        )

    ax.set_xlabel(x_col, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel(y_col, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE + 3)
    ax.grid(True, linestyle="--", alpha=0.4)
    if colorbar_handle is not None:
        cbar = fig.colorbar(colorbar_handle, ax=ax)
        cbar.ax.tick_params(labelsize=LEGEND_FONT_SIZE)
        cbar.set_label(PARETO_COLORBAR_LABEL, fontsize=LEGEND_FONT_SIZE)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(summary_csv, index=False)
    print(f"Combined Pareto figure saved to {output_path}")
    print(f"Summary CSV saved to {summary_csv}")
    return summary_df

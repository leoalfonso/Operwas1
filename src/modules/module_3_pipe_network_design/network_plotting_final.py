"""
network_plotting_final.py

Plot sewer subnetworks and outlet-combination networks from GIS outputs.

Features
--------
- Pipes always plotted in black
- Pipe thickness scaled by FINAL diameter from the best available SWMM INP
- Nodes colored by elevation
- Single elevation colorbar for combined plots
- Optional grey background river network
- Zoom extent limited to the plotted subnetworks
- Optional outfall highlighting and labeling with candidate IDs

Expected files
--------------
Each outlet subnetwork folder should contain:
- manholes.shp
- pipes.shp
- preferably one of:
    * *_stabilized.inp
    * *_maxiter.inp
    * original .inp
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.colors as colors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import pandas as pd


def load_outlet_to_candidate_mapping(mapping_csv: str | Path) -> dict[str, str]:
    """
    Load outlet-node ID -> candidate ID mapping from CSV.
    """
    df = pd.read_csv(mapping_csv)
    required = {"selected_outlet", "candidate_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Mapping CSV missing columns: {sorted(missing)}")

    return {
        str(int(row["selected_outlet"])): str(int(row["candidate_id"]))
        for _, row in df.iterrows()
    }


def find_best_model_file(outlet_folder: str | Path) -> Path | None:
    """
    Prefer a stabilized model, then a max-iteration model, then the original INP.
    """
    outlet_folder = Path(outlet_folder)

    stabilized = sorted(outlet_folder.glob("*_stabilized.inp"))
    if stabilized:
        return stabilized[0]

    maxiter = sorted(outlet_folder.glob("*_maxiter.inp"))
    if maxiter:
        return maxiter[0]

    original = [
        p for p in sorted(outlet_folder.glob("*.inp"))
        if "_working" not in p.stem
        and "_resize_" not in p.stem
        and "_stabilized" not in p.stem
        and "_maxiter" not in p.stem
    ]
    return original[0] if original else None


def parse_final_diameters_from_inp(inp_path: str | Path) -> dict[str, float]:
    """
    Read final pipe diameters from the [XSECTIONS] section of a SWMM INP file.

    Returns
    -------
    dict[str, float]
        Mapping: Link -> diameter in metres
    """
    inp_path = Path(inp_path)
    diameters: dict[str, float] = {}
    in_xsections = False

    with inp_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()

            if not line:
                continue

            if line.startswith("[XSECTIONS]"):
                in_xsections = True
                continue

            if in_xsections and line.startswith("[") and line != "[XSECTIONS]":
                break

            if in_xsections and not line.startswith(";;"):
                parts = line.split()
                if len(parts) >= 3:
                    link = parts[0]
                    diam_m = float(parts[2])
                    diameters[link] = diam_m

    return diameters


def _get_node_elevation_column(manholes: gpd.GeoDataFrame) -> str:
    if "BottomElev" in manholes.columns:
        return "BottomElev"
    if "Elevation" in manholes.columns:
        return "Elevation"
    raise ValueError("manholes.shp must contain 'BottomElev' or 'Elevation'.")


def _normalize_link_id(x) -> str:
    """
    Normalize link IDs so shapefile and INP keys match reliably.
    """
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def apply_final_inp_diameters_to_pipes(
    pipes: gpd.GeoDataFrame,
    outlet_folder: str | Path,
) -> gpd.GeoDataFrame:
    """
    Replace pipe diameters from shapefile with final diameters from the best INP file.
    """
    pipes = pipes.copy()
    model_file = find_best_model_file(outlet_folder)

    if model_file is None:
        if "Diameter_mm" in pipes.columns:
            pipes["_diam_m"] = pd.to_numeric(pipes["Diameter_mm"], errors="coerce") / 1000.0
        else:
            pipes["_diam_m"] = 0.2
        pipes["_diam_m"] = pipes["_diam_m"].fillna(0.2)
        return pipes

    final_diams = parse_final_diameters_from_inp(model_file)

    if "Link" not in pipes.columns:
        raise ValueError("pipes.shp must contain a 'Link' column to map final diameters.")

    # Normalize both sides before matching
    pipes["_link_key"] = pipes["Link"].apply(_normalize_link_id)
    final_diams_norm = {_normalize_link_id(k): v for k, v in final_diams.items()}

    pipes["_diam_m"] = pipes["_link_key"].map(final_diams_norm)

    if "Diameter_mm" in pipes.columns:
        fallback = pd.to_numeric(pipes["Diameter_mm"], errors="coerce") / 1000.0
        pipes["_diam_m"] = pipes["_diam_m"].fillna(fallback)

    pipes["_diam_m"] = pipes["_diam_m"].fillna(0.2)

    matched = pipes["_link_key"].isin(final_diams_norm.keys()).sum()
    print(f"Mapped final diameters for {matched}/{len(pipes)} pipes from {model_file.name}")
    print("Unique plotted diameters:", sorted(pipes["_diam_m"].dropna().unique()))

    return pipes


def _add_pipe_linewidths(
    pipes: gpd.GeoDataFrame,
    base_linewidth: float,
    linewidth_scale: float,
) -> gpd.GeoDataFrame:
    pipes = pipes.copy()
    dmin = pipes["_diam_m"].min()
    dmax = pipes["_diam_m"].max()

    if dmax > dmin:
        pipes["_lw"] = base_linewidth + linewidth_scale * (
            (pipes["_diam_m"] - dmin) / (dmax - dmin)
        )
    else:
        pipes["_lw"] = base_linewidth + linewidth_scale * 0.5
    return pipes


def _plot_background_network(
    ax: plt.Axes,
    river_network_path: str | Path | None,
    target_crs,
) -> None:
    if river_network_path is None:
        return

    river_network = gpd.read_file(river_network_path)
    if river_network.crs != target_crs:
        river_network = river_network.to_crs(target_crs)

    river_network.plot(
        ax=ax,
        color="lightgrey",
        linewidth=0.6,
        alpha=0.8,
        zorder=0,
    )


def _plot_pipes_black(
    pipes: gpd.GeoDataFrame,
    ax: plt.Axes,
    edge_alpha: float,
) -> None:
    for _, row in pipes.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        gpd.GeoSeries([geom], crs=pipes.crs).plot(
            ax=ax,
            color="black",
            linewidth=float(row["_lw"]),
            alpha=edge_alpha,
            zorder=1,
        )


def _plot_nodes_colored(
    manholes: gpd.GeoDataFrame,
    ax: plt.Axes,
    elev_col: str,
    cmap: str,
    node_size: int,
) -> None:
    manholes.plot(
        ax=ax,
        column=elev_col,
        cmap=cmap,
        markersize=node_size,
        edgecolor="black",
        linewidth=0.2,
        zorder=3,
    )


def _plot_outfalls(
    manholes: gpd.GeoDataFrame,
    ax: plt.Axes,
    node_size: int,
) -> None:
    if "IsOutfall" not in manholes.columns:
        return

    outfalls = manholes[manholes["IsOutfall"].astype(str).str.upper() == "YES"]
    if not outfalls.empty:
        outfalls.plot(
            ax=ax,
            color="red",
            markersize=node_size * 2.2,
            marker="s",
            edgecolor="black",
            linewidth=0.5,
            zorder=4,
        )


def _plot_labels(
    manholes: gpd.GeoDataFrame,
    ax: plt.Axes,
) -> None:
    for _, row in manholes.iterrows():
        x = row.geometry.x
        y = row.geometry.y
        ax.text(x, y, str(row["Name"]), fontsize=7, zorder=5)


def _label_outfalls(
    manholes: gpd.GeoDataFrame,
    ax: plt.Axes,
    outlet_to_candidate: dict[str, str] | None = None,
    fontsize: int = 12,
    dx: float = 5,
    dy: float = 5,
) -> None:
    """
    Label outfalls with candidate IDs if a mapping is provided,
    otherwise fall back to the outfall node Name.
    """
    if "IsOutfall" not in manholes.columns:
        return

    outfalls = manholes[manholes["IsOutfall"].astype(str).str.upper() == "YES"]
    for _, row in outfalls.iterrows():
        outlet_name = str(row["Name"])
        label = outlet_to_candidate.get(outlet_name, outlet_name) if outlet_to_candidate else outlet_name

        x = row.geometry.x
        y = row.geometry.y
        ax.text(
            x + dx,
            y + dy,
            label,
            fontsize=fontsize,
            fontweight="bold",
            color="darkred",
            zorder=6,
        )


def _add_diameter_legend(
    ax: plt.Axes,
    pipes: gpd.GeoDataFrame,
    base_linewidth: float,
    linewidth_scale: float,
) -> None:
    unique_diams = sorted(pipes["_diam_m"].dropna().unique())
    legend_diams = unique_diams

    if len(unique_diams) > 5:
        idx = pd.Series(range(len(unique_diams)))
        pick = idx.iloc[[0, len(idx) // 4, len(idx) // 2, 3 * len(idx) // 4, len(idx) - 1]].unique()
        legend_diams = [unique_diams[i] for i in pick]

    dmin = pipes["_diam_m"].min()
    dmax = pipes["_diam_m"].max()

    legend_lines = []
    for d in legend_diams:
        if dmax > dmin:
            lw = base_linewidth + linewidth_scale * ((d - dmin) / (dmax - dmin))
        else:
            lw = base_linewidth + linewidth_scale * 0.5

        legend_lines.append(
            mlines.Line2D([], [], color="black", linewidth=lw, label=f"{d:.2f} m")
        )

    if legend_lines:
        ax.legend(
            handles=legend_lines,
            title="Pipe diameter",
            loc="upper right",
            frameon=True,
        )


def _set_zoom_to_subnetworks(
    ax: plt.Axes,
    all_geoms: gpd.GeoDataFrame,
    pad_fraction: float = 0.05,
) -> None:
    xmin, ymin, xmax, ymax = all_geoms.total_bounds
    dx = xmax - xmin
    dy = ymax - ymin

    padx = dx * pad_fraction if dx > 0 else 10
    pady = dy * pad_fraction if dy > 0 else 10

    ax.set_xlim(xmin - padx, xmax + padx)
    ax.set_ylim(ymin - pady, ymax + pady)


def plot_subnetwork_map(
    subnetwork_folder: str | Path,
    river_network_path: str | Path | None = None,
    mapping_csv: str | Path | None = None,
    ax: Optional[plt.Axes] = None,
    figsize: tuple[int, int] = (10, 8),
    node_size: int = 35,
    cmap: str = "terrain",
    edge_alpha: float = 0.9,
    base_linewidth: float = 0.5,
    linewidth_scale: float = 3.0,
    show_outfalls: bool = True,
    label_outfalls: bool = True,
    show_labels: bool = False,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Axes:
    """
    Plot one extracted sewer subnetwork.

    Uses shapefiles for geometry and the best available INP for final pipe diameters.
    """
    subnetwork_folder = Path(subnetwork_folder)
    manholes = gpd.read_file(subnetwork_folder / "manholes.shp")
    pipes = gpd.read_file(subnetwork_folder / "pipes.shp")

    elev_col = _get_node_elevation_column(manholes)
    pipes = apply_final_inp_diameters_to_pipes(pipes, subnetwork_folder)
    print("Unique plotted diameters:", sorted(pipes["_diam_m"].dropna().unique()))
    pipes = _add_pipe_linewidths(pipes, base_linewidth, linewidth_scale)

    outlet_to_candidate = None
    if mapping_csv is not None:
        outlet_to_candidate = load_outlet_to_candidate_mapping(mapping_csv)

    created_fig = False
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
        created_fig = True

    _plot_background_network(ax, river_network_path, pipes.crs)
    _plot_pipes_black(pipes, ax, edge_alpha)
    _plot_nodes_colored(manholes, ax, elev_col, cmap, node_size)

    if show_outfalls:
        _plot_outfalls(manholes, ax, node_size)

    if label_outfalls:
        _label_outfalls(manholes, ax, outlet_to_candidate=outlet_to_candidate)

    if show_labels:
        _plot_labels(manholes, ax)

    elev = pd.to_numeric(manholes[elev_col], errors="coerce")
    norm = colors.Normalize(vmin=elev.min(), vmax=elev.max())
    sm = cm.ScalarMappable(norm=norm, cmap=plt.colormaps[cmap])
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(f"Node elevation ({elev_col})")

    _add_diameter_legend(ax, pipes, base_linewidth, linewidth_scale)
    _set_zoom_to_subnetworks(ax, pipes)

    if title is None:
        title = subnetwork_folder.name
    ax.set_title(title)
    ax.set_axis_off()
    ax.set_aspect("equal")

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if created_fig:
        plt.tight_layout()

    return ax


def plot_combination_map(
    combination_folder: str | Path,
    river_network_path: str | Path | None = None,
    mapping_csv: str | Path | None = None,
    figsize: tuple[int, int] = (12, 10),
    cmap: str = "terrain",
    node_size: int = 35,
    edge_alpha: float = 0.9,
    base_linewidth: float = 0.5,
    linewidth_scale: float = 3.0,
    show_outfalls: bool = True,
    label_outfalls: bool = True,
    show_labels: bool = False,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Axes:
    """
    Plot all outlet subnetworks inside one combination folder on the same axes.

    Uses shapefiles for geometry and final INPs for pipe diameters.
    """
    combination_folder = Path(combination_folder)
    outlet_folders = sorted([p for p in combination_folder.iterdir() if p.is_dir()])

    if not outlet_folders:
        raise ValueError(f"No outlet folders found in {combination_folder}")

    all_manholes = []
    all_pipes = []

    for outlet_folder in outlet_folders:
        manholes = gpd.read_file(outlet_folder / "manholes.shp")
        pipes = gpd.read_file(outlet_folder / "pipes.shp")
        pipes = apply_final_inp_diameters_to_pipes(pipes, outlet_folder)

        all_manholes.append(manholes)
        all_pipes.append(pipes)

    manholes_all = gpd.GeoDataFrame(
        pd.concat(all_manholes, ignore_index=True),
        crs=all_manholes[0].crs,
    )
    pipes_all = gpd.GeoDataFrame(
        pd.concat(all_pipes, ignore_index=True),
        crs=all_pipes[0].crs,
    )

    elev_col = _get_node_elevation_column(manholes_all)
    pipes_all = _add_pipe_linewidths(pipes_all, base_linewidth, linewidth_scale)

    outlet_to_candidate = None
    if mapping_csv is not None:
        outlet_to_candidate = load_outlet_to_candidate_mapping(mapping_csv)

    _, ax = plt.subplots(figsize=figsize)

    _plot_background_network(ax, river_network_path, pipes_all.crs)
    _plot_pipes_black(pipes_all, ax, edge_alpha)
    _plot_nodes_colored(manholes_all, ax, elev_col, cmap, node_size)

    if show_outfalls:
        _plot_outfalls(manholes_all, ax, node_size)

    if label_outfalls:
        _label_outfalls(manholes_all, ax, outlet_to_candidate=outlet_to_candidate)

    if show_labels:
        _plot_labels(manholes_all, ax)

    elev = pd.to_numeric(manholes_all[elev_col], errors="coerce")
    norm = colors.Normalize(vmin=elev.min(), vmax=elev.max())
    sm = cm.ScalarMappable(norm=norm, cmap=plt.colormaps[cmap])
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(f"Node elevation ({elev_col})")

    _add_diameter_legend(ax, pipes_all, base_linewidth, linewidth_scale)
    _set_zoom_to_subnetworks(ax, pipes_all)

    if title is None:
        title = combination_folder.name
    ax.set_title(title)
    ax.set_axis_off()
    ax.set_aspect("equal")

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.tight_layout()
    return ax


if __name__ == "__main__":
    import argparse
    from src.modules.config import INPUTS_DIR
    parser = argparse.ArgumentParser(description="Plot one prepared sewer subnetwork or combination")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(river_network_path=INPUTS_DIR / "river_network.shp",
                  mapping_csv=INPUTS_DIR / "outlet_to_candidate_id_mapping.csv",
                  save_path=args.output)
    if (args.folder / "pipes.shp").is_file():
        plot_subnetwork_map(args.folder, **kwargs)
    else:
        plot_combination_map(args.folder, **kwargs)

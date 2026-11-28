"""
inflow_allocator.py

Estimate sanitary inflows at manholes from a population grid.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


DEFAULT_RADIUS_M = 200.0
DEFAULT_GROWTH_RATE = 0.025
DEFAULT_DESIGN_YEARS = 50
DEFAULT_WASTEWATER_LPCD = 150.0

REQUIRED_GRID_FIELDS = {"sumInhabit", "geometry"}
REQUIRED_MANHOLE_FIELDS = {"Name", "geometry"}


def _validate_columns(gdf: gpd.GeoDataFrame, required: set[str], label: str) -> None:
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def _ensure_same_crs(
    left: gpd.GeoDataFrame, right: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    if left.crs is not None and right.crs is not None and left.crs != right.crs:
        right = right.to_crs(left.crs)
    return left, right


def _future_population(
    present_population: pd.Series,
    annual_growth_rate: float,
    design_years: int,
) -> pd.Series:
    return present_population.astype(float) * (1.0 + annual_growth_rate) ** design_years


def _population_to_flow_m3s(
    population: pd.Series,
    wastewater_lpcd: float,
) -> pd.Series:
    return population.astype(float) * wastewater_lpcd / 1000.0 / 86400.0


def allocate_population_to_manholes(
    manholes_gdf: gpd.GeoDataFrame,
    grid_gdf: gpd.GeoDataFrame,
    search_radius_m: float = DEFAULT_RADIUS_M,
    annual_growth_rate: float = DEFAULT_GROWTH_RATE,
    design_years: int = DEFAULT_DESIGN_YEARS,
    wastewater_lpcd: float = DEFAULT_WASTEWATER_LPCD,
    allow_multiple_assignment: bool = False,
) -> gpd.GeoDataFrame:
    """Allocate population-grid values to manholes and compute DWF."""
    manholes = manholes_gdf.copy()
    grid = grid_gdf.copy()

    _validate_columns(manholes, REQUIRED_MANHOLE_FIELDS, "Manholes layer")
    _validate_columns(grid, REQUIRED_GRID_FIELDS, "Population grid")

    manholes, grid = _ensure_same_crs(manholes, grid)

    if manholes.crs is None:
        raise ValueError("Manholes layer has no CRS.")

    grid["sumInhabit"] = pd.to_numeric(grid["sumInhabit"], errors="coerce").fillna(0.0)
    grid = grid[grid["sumInhabit"] > 0].copy()

    if grid.empty:
        manholes["PopCurrent"] = 0.0
        manholes["PopFuture"] = 0.0
        manholes["DWF_M3S"] = 0.0
        return manholes

    grid["cell_id"] = np.arange(len(grid))
    grid["geometry"] = grid.geometry.centroid

    manholes["manhole_id"] = np.arange(len(manholes))
    buffers = manholes[["manhole_id", "Name", "geometry"]].copy()
    buffers["geometry"] = buffers.geometry.buffer(search_radius_m)

    joined = gpd.sjoin(
        grid[["cell_id", "sumInhabit", "geometry"]],
        buffers[["manhole_id", "Name", "geometry"]],
        how="inner",
        predicate="within",
    )

    if joined.empty:
        manholes["PopCurrent"] = 0.0
        manholes["PopFuture"] = 0.0
        manholes["DWF_M3S"] = 0.0
        return manholes

    if not allow_multiple_assignment:
        grid_points = grid.set_index("cell_id")
        manhole_points = manholes.set_index("manhole_id")

        distances = []
        for _, row in joined.iterrows():
            cell_geom = grid_points.loc[row["cell_id"], "geometry"]
            mh_geom = manhole_points.loc[row["manhole_id"], "geometry"]
            distances.append(cell_geom.distance(mh_geom))

        joined = joined.copy()
        joined["distance_to_manhole"] = distances
        joined = (
            joined.sort_values(["cell_id", "distance_to_manhole"])
            .drop_duplicates("cell_id", keep="first")
        )

    population_by_manhole = (
        joined.groupby(["manhole_id", "Name"], as_index=False)["sumInhabit"]
        .sum()
        .rename(columns={"sumInhabit": "PopCurrent"})
    )

    manholes = manholes.merge(population_by_manhole, on=["manhole_id", "Name"], how="left")
    manholes["PopCurrent"] = manholes["PopCurrent"].fillna(0.0)
    manholes["PopFuture"] = _future_population(
        manholes["PopCurrent"], annual_growth_rate, design_years
    )
    manholes["DWF_M3S"] = _population_to_flow_m3s(
        manholes["PopFuture"], wastewater_lpcd
    )

    return manholes


def add_inflows_to_manhole_shapefile(
    manholes_path: Path,
    grid_path: Path,
    output_path: Path | None = None,
    search_radius_m: float = DEFAULT_RADIUS_M,
    annual_growth_rate: float = DEFAULT_GROWTH_RATE,
    design_years: int = DEFAULT_DESIGN_YEARS,
    wastewater_lpcd: float = DEFAULT_WASTEWATER_LPCD,
    allow_multiple_assignment: bool = False,
) -> gpd.GeoDataFrame:
    """Read, allocate, and optionally save updated manholes."""
    manholes = gpd.read_file(manholes_path)
    grid = gpd.read_file(grid_path)

    updated = allocate_population_to_manholes(
        manholes_gdf=manholes,
        grid_gdf=grid,
        search_radius_m=search_radius_m,
        annual_growth_rate=annual_growth_rate,
        design_years=design_years,
        wastewater_lpcd=wastewater_lpcd,
        allow_multiple_assignment=allow_multiple_assignment,
    )

    if output_path is not None:
        updated.to_file(output_path)

    return updated

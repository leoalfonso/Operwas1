"""
shapefile_writer.py

Write SWMM .inp files from extracted GIS subnetworks.

This version enforces an outfall connection rule:
- exactly one designated outfall per model
- only one pipe may discharge directly to that outfall
- if multiple pipes end at the outfall, only the shortest one keeps the outfall
  as downstream node
- all other incoming pipes are redirected to the immediate upstream node of the
  retained shortest pipe
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import geopandas as gpd
import pandas as pd

from inflow_allocator import allocate_population_to_manholes


DEFAULT_ROUGHNESS = 0.013
DEFAULT_MAX_DEPTH = 3.0
DEFAULT_INIT_DEPTH = 0.0
DEFAULT_SUR_DEPTH = 0.0
DEFAULT_APONDED = 0.0
DEFAULT_FLOW_UNITS = "CMS"
DEFAULT_INFILTRATION = "HORTON"
DEFAULT_ROUTING = "DYNWAVE"
DEFAULT_START_DATE = "01/01/2020"
DEFAULT_END_DATE = "01/02/2020"
DEFAULT_START_TIME = "00:00:00"
DEFAULT_END_TIME = "00:00:00"
DEFAULT_REPORT_STEP = "00:05:00"
DEFAULT_WET_STEP = "00:05:00"
DEFAULT_DRY_STEP = "01:00:00"
DEFAULT_ROUTE_STEP = "00:00:30"

DEFAULT_SEARCH_RADIUS_M = 200.0
DEFAULT_GROWTH_RATE = 0.025
DEFAULT_DESIGN_YEARS = 50
DEFAULT_WASTEWATER_LPCD = 150.0


def _validate_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def _clean_value(value, default):
    return default if pd.isna(value) else value


def _fmt_num(value, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _options_section() -> list[str]:
    return [
        "[OPTIONS]",
        ";;Option\t\tValue",
        f"FLOW_UNITS\t{DEFAULT_FLOW_UNITS}",
        f"INFILTRATION\t{DEFAULT_INFILTRATION}",
        f"FLOW_ROUTING\t{DEFAULT_ROUTING}",
        "LINK_OFFSETS\tDEPTH",
        "MIN_SLOPE\t0",
        "ALLOW_PONDING\tNO",
        "SKIP_STEADY_STATE\tNO",
        "IGNORE_RAINFALL\tYES",
        "IGNORE_RDII\tYES",
        f"START_DATE\t{DEFAULT_START_DATE}",
        f"START_TIME\t{DEFAULT_START_TIME}",
        f"REPORT_START_DATE\t{DEFAULT_START_DATE}",
        f"REPORT_START_TIME\t{DEFAULT_START_TIME}",
        f"END_DATE\t{DEFAULT_END_DATE}",
        f"END_TIME\t{DEFAULT_END_TIME}",
        "SWEEP_START\t1/1",
        "SWEEP_END\t12/31",
        "DRY_DAYS\t0",
        f"REPORT_STEP\t{DEFAULT_REPORT_STEP}",
        f"WET_STEP\t{DEFAULT_WET_STEP}",
        f"DRY_STEP\t{DEFAULT_DRY_STEP}",
        f"ROUTING_STEP\t{DEFAULT_ROUTE_STEP}",
        "RULE_STEP\t00:00:00",
        "INERTIAL_DAMPING\tPARTIAL",
        "NORMAL_FLOW_LIMITED\tBOTH",
        "FORCE_MAIN_EQUATION\tH-W",
        "VARIABLE_STEP\t0.75",
        "LENGTHENING_STEP\t0",
        "MIN_SURFAREA\t0",
        "MAX_TRIALS\t0",
        "HEAD_TOLERANCE\t0",
        "SYS_FLOW_TOL\t5",
        "LAT_FLOW_TOL\t5",
        "MINIMUM_STEP\t0.5",
        "",
    ]


def _report_section() -> list[str]:
    return [
        "[REPORT]",
        "INPUT\tNO",
        "CONTROLS\tNO",
        "SUBCATCHMENTS\tNONE",
        "NODES\tALL",
        "LINKS\tALL",
        "",
    ]


def _enforce_single_incoming_pipe_to_outfall(
    pipes: gpd.GeoDataFrame,
    manholes: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Ensure the designated outfall has only one incoming pipe.

    Rule:
    - keep only the shortest incoming pipe connected directly to the outfall
    - redirect all other incoming pipes to the upstream node of that retained pipe
    """
    outfalls = manholes[manholes["IsOutfall"].astype(str).str.upper() == "YES"].copy()
    if len(outfalls) != 1:
        raise ValueError(
            f"Each subnetwork model must contain exactly one outfall. Found {len(outfalls)}."
        )

    outfall_name = outfalls.iloc[0]["Name"]
    updated_pipes = pipes.copy()

    incoming_mask = updated_pipes["To Node"] == outfall_name
    incoming = updated_pipes.loc[incoming_mask].copy()

    if len(incoming) <= 1:
        return updated_pipes, manholes

    if "Length" not in incoming.columns:
        incoming["Length"] = incoming.geometry.length

    incoming["Length"] = pd.to_numeric(incoming["Length"], errors="coerce")
    incoming = incoming.dropna(subset=["Length"])
    retained_idx = incoming["Length"].idxmin()
    retained_pipe = incoming.loc[retained_idx]
    redirect_target = retained_pipe["From Node"]

    extra_mask = incoming.index != retained_idx
    extra_indices = incoming.loc[extra_mask].index

    updated_pipes.loc[extra_indices, "To Node"] = redirect_target
    return updated_pipes, manholes


def _iter_junction_rows(manholes: gpd.GeoDataFrame) -> Iterable[str]:
    junctions = manholes[manholes["IsOutfall"].astype(str).str.upper() != "YES"].copy()
    for _, row in junctions.iterrows():
        invert = _clean_value(row.get("BottomElev"), row.get("Elevation", 0.0))
        yield (
            f"{row['Name']}\t"
            f"{_fmt_num(invert)}\t"
            f"{_fmt_num(_clean_value(row.get('MaxDepth'), DEFAULT_MAX_DEPTH))}\t"
            f"{_fmt_num(_clean_value(row.get('InitDepth'), DEFAULT_INIT_DEPTH))}\t"
            f"{_fmt_num(_clean_value(row.get('SurDepth'), DEFAULT_SUR_DEPTH))}\t"
            f"{_fmt_num(_clean_value(row.get('Aponded'), DEFAULT_APONDED))}"
        )


def _iter_outfall_rows(manholes: gpd.GeoDataFrame) -> Iterable[str]:
    outfalls = manholes[manholes["IsOutfall"].astype(str).str.upper() == "YES"].copy()
    for _, row in outfalls.iterrows():
        invert = _clean_value(row.get("BottomElev"), row.get("Elevation", 0.0))
        yield f"{row['Name']}\t{_fmt_num(invert)}\tFREE\t\tNO"


def _iter_conduit_rows(pipes: gpd.GeoDataFrame) -> Iterable[str]:
    for _, row in pipes.iterrows():
        roughness = _clean_value(row.get("Roughness"), DEFAULT_ROUGHNESS)
        length = _clean_value(row.get("Length"), row.geometry.length)
        yield (
            f"{row['Link']}\t"
            f"{row['From Node']}\t"
            f"{row['To Node']}\t"
            f"{_fmt_num(length)}\t"
            f"{_fmt_num(roughness)}\t0\t0\t0\t0"
        )


def _iter_xsection_rows(pipes: gpd.GeoDataFrame) -> Iterable[str]:
    for _, row in pipes.iterrows():
        diameter_m = float(_clean_value(row.get("Diameter_mm"), 200.0)) / 1000.0
        yield f"{row['Link']}\tCIRCULAR\t{_fmt_num(diameter_m)}\t0\t0\t0\t1"


def _iter_dwf_rows(manholes: gpd.GeoDataFrame) -> Iterable[str]:
    inflow_nodes = manholes[manholes["DWF_M3S"].fillna(0.0) > 0].copy()
    for _, row in inflow_nodes.iterrows():
        yield f"{row['Name']}\tFLOW\t{_fmt_num(row['DWF_M3S'], 6)}\t\t\t"


def _iter_coordinate_rows(nodes: gpd.GeoDataFrame) -> Iterable[str]:
    for _, row in nodes.iterrows():
        yield f"{row['Name']}\t{_fmt_num(row.geometry.x)}\t{_fmt_num(row.geometry.y)}"


def _iter_vertex_rows(pipes: gpd.GeoDataFrame) -> Iterable[str]:
    """
    Yield intermediate vertices for each link using only X and Y coordinates.

    Some shapefiles store 3D or 4D coordinates. SWMM [VERTICES] only needs X and Y.
    """
    for _, row in pipes.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        coords = list(geom.coords)
        if len(coords) <= 2:
            continue
        for coord in coords[1:-1]:
            x = coord[0]
            y = coord[1]
            yield f"{row['Link']}\t{_fmt_num(x)}\t{_fmt_num(y)}"


def make_inp_file(
    output_path: Path,
    manholes_shp: Path,
    pipes_shp: Path,
    grid_shp: Path | None = None,
    grid_gdf: gpd.GeoDataFrame | None = None,
    search_radius_m: float = DEFAULT_SEARCH_RADIUS_M,
    annual_growth_rate: float = DEFAULT_GROWTH_RATE,
    design_years: int = DEFAULT_DESIGN_YEARS,
    wastewater_lpcd: float = DEFAULT_WASTEWATER_LPCD,
    allow_multiple_assignment: bool = False,
) -> None:
    """
    Write one SWMM .inp file from one manholes shapefile and one pipes shapefile.

    If grid_shp or grid_gdf is provided, DWF is estimated from the population grid.
    """
    manholes = gpd.read_file(manholes_shp)
    pipes = gpd.read_file(pipes_shp)

    _validate_columns(manholes, {"Name", "IsOutfall", "geometry"}, "Manholes shapefile")
    _validate_columns(pipes, {"Link", "From Node", "To Node", "geometry"}, "Pipes shapefile")

    if "BottomElev" not in manholes.columns and "Elevation" not in manholes.columns:
        raise ValueError("Manholes shapefile must contain 'BottomElev' or 'Elevation'.")

    if grid_gdf is not None:
        grid = grid_gdf
        manholes = allocate_population_to_manholes(
            manholes_gdf=manholes,
            grid_gdf=grid,
            search_radius_m=search_radius_m,
            annual_growth_rate=annual_growth_rate,
            design_years=design_years,
            wastewater_lpcd=wastewater_lpcd,
            allow_multiple_assignment=allow_multiple_assignment,
        )
    elif grid_shp is not None:
        grid = gpd.read_file(grid_shp)
        manholes = allocate_population_to_manholes(
            manholes_gdf=manholes,
            grid_gdf=grid,
            search_radius_m=search_radius_m,
            annual_growth_rate=annual_growth_rate,
            design_years=design_years,
            wastewater_lpcd=wastewater_lpcd,
            allow_multiple_assignment=allow_multiple_assignment,
        )
    elif "DWF_M3S" not in manholes.columns:
        manholes["DWF_M3S"] = 0.0

    pipes, manholes = _enforce_single_incoming_pipe_to_outfall(pipes, manholes)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("[TITLE]\n")
        f.write("Generated from GIS subnetworks\n\n")

        for line in _options_section():
            f.write(line + "\n")
        #for line in _times_section():
        #    f.write(line + "\n")
        for line in _report_section():
            f.write(line + "\n")

        f.write("[JUNCTIONS]\n")
        f.write(";;Name\tInvertElev\tMaxDepth\tInitDepth\tSurDepth\tAponded\n")
        for line in _iter_junction_rows(manholes):
            f.write(line + "\n")
        f.write("\n")

        f.write("[OUTFALLS]\n")
        f.write(";;Name\tInvertElev\tType\tStage Data\tGated\n")
        for line in _iter_outfall_rows(manholes):
            f.write(line + "\n")
        f.write("\n")

        f.write("[CONDUITS]\n")
        f.write(";;Name\tFrom Node\tTo Node\tLength\tRoughness\tInOffset\tOutOffset\tInitFlow\tMaxFlow\n")
        for line in _iter_conduit_rows(pipes):
            f.write(line + "\n")
        f.write("\n")

        f.write("[XSECTIONS]\n")
        f.write(";;Link\tShape\tGeom1\tGeom2\tGeom3\tGeom4\tBarrels\n")
        for line in _iter_xsection_rows(pipes):
            f.write(line + "\n")
        f.write("\n")

        f.write("[DWF]\n")
        f.write(";;Node\tParameter\tBaseline\tPatterns\n")
        for line in _iter_dwf_rows(manholes):
            f.write(line + "\n")
        f.write("\n")

        f.write("[COORDINATES]\n")
        f.write(";;Node\tX-Coord\tY-Coord\n")
        for line in _iter_coordinate_rows(manholes):
            f.write(line + "\n")
        f.write("\n")

        f.write("[VERTICES]\n")
        f.write(";;Link\tX-Coord\tY-Coord\n")
        for line in _iter_vertex_rows(pipes):
            f.write(line + "\n")
        f.write("\n")


def write_inp_for_subnetwork_folder(
    subnetwork_folder: Path,
    output_inp_path: Path | None = None,
    grid_shp: Path | None = None,
    grid_gdf: gpd.GeoDataFrame | None = None,
    search_radius_m: float = DEFAULT_SEARCH_RADIUS_M,
    annual_growth_rate: float = DEFAULT_GROWTH_RATE,
    design_years: int = DEFAULT_DESIGN_YEARS,
    wastewater_lpcd: float = DEFAULT_WASTEWATER_LPCD,
    allow_multiple_assignment: bool = False,
) -> Path:
    """
    Write one .inp file for a folder containing pipes.shp and manholes.shp.
    """
    manholes_shp = subnetwork_folder / "manholes.shp"
    pipes_shp = subnetwork_folder / "pipes.shp"

    if output_inp_path is None:
        output_inp_path = subnetwork_folder / f"{subnetwork_folder.name}.inp"

    print(f"Writing INP: {output_inp_path}")

    make_inp_file(
        output_path=output_inp_path,
        manholes_shp=manholes_shp,
        pipes_shp=pipes_shp,
        grid_shp=grid_shp,
        grid_gdf=grid_gdf,
        search_radius_m=search_radius_m,
        annual_growth_rate=annual_growth_rate,
        design_years=design_years,
        wastewater_lpcd=wastewater_lpcd,
        allow_multiple_assignment=allow_multiple_assignment,
    )
    return output_inp_path


def write_inp_for_all_subnetworks(
    output_root: Path,
    grid_shp: Path | None = None,
    search_radius_m: float = DEFAULT_SEARCH_RADIUS_M,
    annual_growth_rate: float = DEFAULT_GROWTH_RATE,
    design_years: int = DEFAULT_DESIGN_YEARS,
    wastewater_lpcd: float = DEFAULT_WASTEWATER_LPCD,
    allow_multiple_assignment: bool = False,
) -> list[Path]:
    """Write .inp files for all valid subnetwork folders below output_root."""
    inp_paths: list[Path] = []

    grid_gdf = None
    if grid_shp is not None:
        print(f"Loading population grid once: {grid_shp}")
        grid_gdf = gpd.read_file(grid_shp)

    for manholes_shp in sorted(output_root.rglob("manholes.shp")):
        subfolder = manholes_shp.parent
        pipes_shp = subfolder / "pipes.shp"
        if not pipes_shp.exists():
            continue

        inp_path = write_inp_for_subnetwork_folder(
            subnetwork_folder=subfolder,
            grid_shp=None,
            grid_gdf=grid_gdf,
            search_radius_m=search_radius_m,
            annual_growth_rate=annual_growth_rate,
            design_years=design_years,
            wastewater_lpcd=wastewater_lpcd,
            allow_multiple_assignment=allow_multiple_assignment,
        )
        inp_paths.append(inp_path)

    return inp_paths


if __name__ == "__main__":
    SUBNETWORK_ROOT = Path("module_3_generated_data/output/subnetworks")
    GRID_SHP = Path("examples/synthetic_case/inputs/grid_data.shp")

    created = write_inp_for_all_subnetworks(
        output_root=SUBNETWORK_ROOT,
        grid_shp=GRID_SHP,
        search_radius_m=200.0,
        annual_growth_rate=0.025,
        design_years=50,
        wastewater_lpcd=150.0,
        allow_multiple_assignment=False,
    )

    print(f"Created {len(created)} SWMM input files.")

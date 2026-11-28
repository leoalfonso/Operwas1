
"""
run_pipeline.py

End-to-end pipeline for:
1. Extracting subnetworks from the master channel/drainage shapefile
2. Writing SWMM models with DEM-based node elevations and population-based DWF
3. Running SWMM and resizing surcharged conduits until stable
4. Estimating network costs and writing the cost summary with candidate IDs

Expected inputs
---------------
- Master drainage/channel shapefile
- Candidate WWTP point shapefile
- DEM raster
- Population grid shapefile with a 'sumInhabit' field
- outlet_to_candidate_id_mapping.csv

Main output
-----------
A folder tree containing, for each WWTP combination:
- pipes.shp
- manholes.shp
- metadata.json
- .inp model(s)
- final stabilized or max-iteration model(s)
- sewer_network_cost_summary.csv
- sewer_network_cost_summary_with_candidate_ids.csv

Notes
-----
- Confirm the network flow direction before large runs.
- The default field map assumes:
      NODE_A -> From Node
      NODE_B -> To Node
- You can skip steps if outputs already exist.
"""

from __future__ import annotations

from pathlib import Path

from gis_processing import NetworkFieldMap, generate_subnetworks_from_wwtps
# from shapefile_writer import write_inp_for_all_subnetworks
from swmm_runner import simulate_models_with_cache

from network_costs_from_models_to_csv import write_cost_summary_csv
from network_cost_summary_with_candidate_ids import write_cost_summary_with_candidate_ids

from shapefile_writer import write_inp_for_subnetwork_folder

# ---------------------- USER SETTINGS ----------------------
from src.modules import config
INPUTS = config.INPUTS_DIR
NETWORK_PATH = INPUTS / "river_network.shp"
WWTP_PATH = INPUTS / "candidates.shp"
DEM_PATH = INPUTS / "DEM_filled.tif"
GRID_PATH = INPUTS / "grid_data.shp"
CANDIDATES_DBF = INPUTS / "candidates.dbf"
OUTPUT_ROOT = config.ROOT_DIR / "outputs" / "sewer_generation" / "subnetworks"
MAPPING_CSV = INPUTS / "outlet_to_candidate_id_mapping.csv"

TURN = 1
SEARCH_RADIUS_M = 200.0
ANNUAL_GROWTH_RATE = 0.025
DESIGN_YEARS = 50
WASTEWATER_LPCD = 150.0
ALLOW_MULTIPLE_ASSIGNMENT = False
MAX_RESIZE_ITERATIONS = 20

# Step toggles
RUN_STEP_1 = False   # Extract subnetworks
RUN_STEP_2 = False   # Write INP files
RUN_STEP_3 = False    # Run SWMM + resize
RUN_STEP_4 = True    # Estimate costs + map candidate IDs

# Resume point for step 3. Use None to process all combinations.
RESUME_FROM_COMBINATION = None  # Folder name e.g: RESUME_FROM_COMBINATION = "combination_0007_0019_0030"

COST_SUMMARY_CSV = OUTPUT_ROOT / "sewer_network_cost_summary.csv"
OUTLET_TO_CANDIDATE_MAPPING_CSV = OUTPUT_ROOT / "outlet_to_candidate_id_mapping.csv"
COST_SUMMARY_WITH_CANDIDATE_IDS_CSV = OUTPUT_ROOT / "sewer_network_cost_summary_with_candidate_ids.csv"

FIELD_MAP = NetworkFieldMap(
    link_id="SEGMENT_ID",
    from_node="NODE_A",
    to_node="NODE_B",
    length="LENGTH",
    basin="BASIN",
    stream_order="ORDER",
)


def find_original_model_paths(output_root: Path) -> list[Path]:
    """
    Return original .inp model paths only.

    Excludes generated variants such as:
    - *_working.inp
    - *_resize_*.inp
    - *_stabilized.inp
    - *_maxiter.inp
    """
    return sorted(
        p for p in output_root.rglob("*.inp")
        if "_working" not in p.stem
        and "_resize_" not in p.stem
        and "_stabilized" not in p.stem
        and "_maxiter" not in p.stem
    )


def filter_subnetwork_folders_from_combination(
    output_root: Path,
    start_from_combination: str | None,
) -> list[Path]:
    """
    Return outlet subnetwork folders, optionally starting from a given combination.
    """
    outlet_folders = []

    for manholes_shp in sorted(output_root.rglob("manholes.shp")):
        subfolder = manholes_shp.parent

        combo_name = None
        for part in subfolder.parts:
            if part.startswith("combination_"):
                combo_name = part
                break

        if combo_name is None:
            continue

        if start_from_combination is None or combo_name >= start_from_combination:
            if (subfolder / "pipes.shp").exists():
                outlet_folders.append(subfolder)

    return outlet_folders


def original_inp_exists(subnetwork_folder: Path) -> bool:
    """
    Check whether the original INP already exists in the outlet folder.
    Excludes generated variants.
    """
    expected_inp = subnetwork_folder / f"{subnetwork_folder.name}.inp"
    return expected_inp.exists()


def write_inp_for_selected_subnetworks(
    subnetwork_folders: list[Path],
    grid_shp: Path,
    search_radius_m: float,
    annual_growth_rate: float,
    design_years: int,
    wastewater_lpcd: float,
    allow_multiple_assignment: bool,
    skip_existing: bool = True,
) -> list[Path]:
    """
    Write INP files only for selected subnetwork folders.
    Loads the population grid once and reuses it.
    """
    import geopandas as gpd

    model_paths = []
    grid_gdf = gpd.read_file(grid_shp)

    for subfolder in subnetwork_folders:
        output_inp = subfolder / f"{subfolder.name}.inp"

        if skip_existing and output_inp.exists():
            print(f"Skipping existing INP: {output_inp}")
            model_paths.append(output_inp)
            continue

        print(f"Generating INP: {output_inp}")

        inp_path = write_inp_for_subnetwork_folder(
            subnetwork_folder=subfolder,
            output_inp_path=output_inp,
            grid_shp=None,
            grid_gdf=grid_gdf,
            search_radius_m=search_radius_m,
            annual_growth_rate=annual_growth_rate,
            design_years=design_years,
            wastewater_lpcd=wastewater_lpcd,
            allow_multiple_assignment=allow_multiple_assignment,
        )
        model_paths.append(inp_path)

    return model_paths


# ---------------------- PIPELINE ----------------------
def run_pipeline() -> tuple[list[Path], Path | None]:
    """
    Run the full sewer-network generation pipeline.

    Returns
    -------
    tuple[list[Path], Path]
        - Paths to the final stabilized SWMM models
        - Path to the final cost-summary CSV with candidate IDs
    """
    if RUN_STEP_1:
        print("Step 1/4 - Extracting GIS subnetworks...")
        generate_subnetworks_from_wwtps(
            network_path=NETWORK_PATH,
            wwtp_path=WWTP_PATH,
            dem_path=DEM_PATH,
            output_root=OUTPUT_ROOT,
            turn=TURN,
            field_map=FIELD_MAP,
        )
    else:
        print("Step 1/4 - Skipped (using existing subnetworks).")

    if RUN_STEP_2:
        print("Step 2/4 - Writing SWMM input files...")

        selected_subnetworks = filter_subnetwork_folders_from_combination(
            output_root=OUTPUT_ROOT,
            start_from_combination=RESUME_FROM_COMBINATION,
        )

        model_paths = write_inp_for_selected_subnetworks(
            subnetwork_folders=selected_subnetworks,
            grid_shp=GRID_PATH,
            search_radius_m=SEARCH_RADIUS_M,
            annual_growth_rate=ANNUAL_GROWTH_RATE,
            design_years=DESIGN_YEARS,
            wastewater_lpcd=WASTEWATER_LPCD,
            allow_multiple_assignment=ALLOW_MULTIPLE_ASSIGNMENT,
            skip_existing=True,
        )

        print(f"Prepared {len(model_paths)} SWMM input files.")
    else:
        print("Step 2/4 - Skipped (using existing INP files).")
        model_paths = find_original_model_paths(OUTPUT_ROOT)
        print(f"Found {len(model_paths)} existing original SWMM input files.")

    if RUN_STEP_3:
        print("Step 3/4 - Running SWMM with cache-aware deduplication...")
        final_models = simulate_models_with_cache(
            inp_paths=model_paths,
            output_root=OUTPUT_ROOT,
            max_iterations=MAX_RESIZE_ITERATIONS,
            start_from_combination=RESUME_FROM_COMBINATION,
        )
        print(f"Recovered or simulated {len(final_models)} SWMM models.")
    else:
        print("Step 3/4 - Skipped.")
        final_models = []

    final_cost_csv: Path | None = None
    if RUN_STEP_4:
        print("Step 4/4 - Estimating costs and mapping candidate IDs...")
        write_cost_summary_csv(
            output_root=OUTPUT_ROOT,
            output_csv=COST_SUMMARY_CSV,
        )
        write_cost_summary_with_candidate_ids(
            cost_summary_csv=COST_SUMMARY_CSV,
            mapping_csv=MAPPING_CSV,
            output_csv=COST_SUMMARY_WITH_CANDIDATE_IDS_CSV,
        )
        final_cost_csv = COST_SUMMARY_WITH_CANDIDATE_IDS_CSV
        print(f"Wrote cost summary: {final_cost_csv}")
    else:
        print("Step 4/4 - Skipped.")

    return final_models, final_cost_csv


if __name__ == "__main__":
    final_models, final_cost_csv = run_pipeline()

    if final_models:
        print("\nFinal models:")
        for model_path in final_models:
            print(model_path)

    if final_cost_csv is not None:
        print("\nFinal cost summary with candidate IDs:")
        print(final_cost_csv)
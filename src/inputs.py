"""Shared file and folder paths used by legacy GIS-heavy Operwas modules.

The newer optimization code mostly reads configuration from
``src.modules.config``, while some GIS preprocessing scripts still import the
variables defined here. The aliases at the bottom keep those older imports
working without changing the current folder layout.
"""

from __future__ import annotations

import os
import sys

_CURRENT_SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(_CURRENT_SCRIPT_DIRECTORY, ".."))
# Final backward-compatible aliases for legacy code.
root = ROOT_DIR
SRC_DIR = os.path.abspath(os.path.join(ROOT_DIR, "src"))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

PATH_PRIMARY_INPUT_DATA_DIR = os.path.join(ROOT_DIR, "examples", "synthetic_case", "inputs")

path_user_inputs = os.path.join(PATH_PRIMARY_INPUT_DATA_DIR, "operwas_user_input_synthetic.xlsx")
path_knowledge_base = os.path.join(
    PATH_PRIMARY_INPUT_DATA_DIR,
    "tt_knowledge_base",
    "TT_module_knowledgebase.json",
)

path_filled = os.path.join(PATH_PRIMARY_INPUT_DATA_DIR, "DEM_filled.tif")
path_population = os.path.join(PATH_PRIMARY_INPUT_DATA_DIR, "grid_data.shp")
path_channel = os.path.join(PATH_PRIMARY_INPUT_DATA_DIR, "river_network.shp")

path_results = os.path.join(ROOT_DIR, "results")
path_temp = os.path.join(ROOT_DIR, "working_temp")
path_outputs_from_temp = os.path.join(path_temp, "outputs")

file_with_results = os.path.join(path_results, "list_of_results.csv")
file_all_generations = os.path.join(path_results, "all_generations.csv")
file_with_last_population = os.path.join(path_results, "organized_results.csv")
path_partial_results = os.path.join(path_results, "partial_results.csv")
path_total_results = os.path.join(path_results, "total_results.csv")

path_pour_points_dir = os.path.join(path_temp, "pourpoints")
path_pour_points_shp = os.path.join(path_pour_points_dir, "pour_points.shp")

path_watershed_gpkg = os.path.join(path_temp, "watershed.gpkg")
path_watershed_shapefile_dir = os.path.join(path_temp, "watershed")
path_watershed_shp = os.path.join(path_watershed_shapefile_dir, "watersheds.shp")
path_watershed_dem = os.path.join(path_temp, "watershed_dem.tif")

path_temp_outlet_shx = os.path.join(path_temp, "outlet.shx")
path_outputBufferfn_shp = os.path.join(path_temp, "temporary_buffer_area.shp")
path_stream_tif = os.path.join(path_temp, "stream.tif")

path_subcatchments_shp = os.path.join(path_outputs_from_temp, "polygonized.shp")
path_ordered_outlets_shp = os.path.join(path_outputs_from_temp, "outlet_ordered.shp")
path_buffer_areas_shp = os.path.join(path_outputs_from_temp, "buffer_area.shp")

# Backward-compatible aliases used by the older GIS preprocessing modules.
path_outputBufferfn = path_outputBufferfn_shp
path_subcatchments = path_subcatchments_shp
path_ordered_outlets = path_ordered_outlets_shp
path_buffer_areas = path_buffer_areas_shp

# Additional backward-compatible aliases used by older GIS preprocessing code.
path_outputs = path_outputs_from_temp
path_pour_points = path_pour_points_dir
path_watershed = path_watershed_gpkg
path_watershed_folder = path_watershed_shapefile_dir

for _folder in (
        path_results,
        path_temp,
        path_outputs_from_temp,
        path_pour_points_dir,
        path_watershed_shapefile_dir,
):
    os.makedirs(_folder, exist_ok=True)

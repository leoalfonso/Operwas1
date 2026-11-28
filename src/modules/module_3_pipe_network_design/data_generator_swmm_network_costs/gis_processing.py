"""
gis_processing.py

Extract upstream subnetworks from a single master drainage/channel shapefile
based on candidate WWTP locations.

This version partitions each WWTP combination into dedicated subnetworks:
- one subnetwork per selected outlet
- if a selected outlet is upstream of another selected outlet, the downstream
  subnetwork excludes that upstream outlet and everything above it

Outputs
-------
output_root/
    combination_0001_0004/
        outlet_1234/
            pipes.shp
            manholes.shp
            metadata.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Sequence

import geopandas as gpd
import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point

try:
    import rasterio
except ImportError:  # pragma: no cover
    rasterio = None


DEFAULT_PIPE_DIAMETER_MM = 200.0
DEFAULT_ROUGHNESS = 0.013
DEFAULT_MAX_DEPTH = 3.0
DEFAULT_INIT_DEPTH = 0.0
DEFAULT_SUR_DEPTH = 0.0
DEFAULT_APONDED = 0.0


@dataclass(frozen=True)
class NetworkFieldMap:
    """Map field names from the master network shapefile to internal names."""

    link_id: str = "SEGMENT_ID"
    from_node: str = "NODE_A"
    to_node: str = "NODE_B"
    length: str | None = "LENGTH"
    basin: str | None = "BASIN"
    stream_order: str | None = "ORDER"


def _validate_columns(gdf: gpd.GeoDataFrame, required: set[str], label: str) -> None:
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def _ensure_projected(gdf: gpd.GeoDataFrame, label: str) -> None:
    if gdf.crs is None:
        raise ValueError(f"{label} has no CRS.")
    if gdf.crs.is_geographic:
        raise ValueError(
            f"{label} is in a geographic CRS ({gdf.crs}). Reproject to a projected CRS in metres first."
        )


def load_inputs(network_path: Path, wwtp_path: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    network_gdf = gpd.read_file(network_path)
    wwtp_gdf = gpd.read_file(wwtp_path)

    _validate_columns(network_gdf, {"geometry"}, "Network shapefile")
    _validate_columns(wwtp_gdf, {"geometry"}, "WWTP shapefile")
    _ensure_projected(network_gdf, "Network shapefile")

    if wwtp_gdf.crs != network_gdf.crs:
        wwtp_gdf = wwtp_gdf.to_crs(network_gdf.crs)

    return network_gdf, wwtp_gdf


def prepare_master_network(
    network_gdf: gpd.GeoDataFrame,
    field_map: NetworkFieldMap = NetworkFieldMap(),
) -> gpd.GeoDataFrame:
    """Standardize the master network schema."""
    gdf = network_gdf.copy()

    rename_map: dict[str, str] = {
        field_map.link_id: "Link",
        field_map.from_node: "From Node",
        field_map.to_node: "To Node",
    }
    if field_map.length and field_map.length in gdf.columns:
        rename_map[field_map.length] = "Length"

    gdf = gdf.rename(columns=rename_map)

    _validate_columns(
        gdf,
        {"Link", "From Node", "To Node", "geometry"},
        "Prepared network shapefile",
    )

    if "Length" not in gdf.columns:
        gdf["Length"] = gdf.geometry.length

    gdf["Length"] = gdf["Length"].astype(float)
    gdf["Diameter_mm"] = DEFAULT_PIPE_DIAMETER_MM
    gdf["Roughness"] = DEFAULT_ROUGHNESS

    if field_map.basin and field_map.basin in network_gdf.columns:
        gdf["Basin"] = network_gdf[field_map.basin]
    if field_map.stream_order and field_map.stream_order in network_gdf.columns:
        gdf["StreamOrder"] = network_gdf[field_map.stream_order]

    return gdf


def build_node_table_from_links(network_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Build a point node layer from line endpoints."""
    _validate_columns(network_gdf, {"From Node", "To Node", "geometry"}, "Network links")

    node_records: dict[object, dict] = {}

    for _, row in network_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        if geom.geom_type != "LineString":
            geom = LineString(geom.coords)

        start_point = Point(geom.coords[0])
        end_point = Point(geom.coords[-1])

        from_node = row["From Node"]
        to_node = row["To Node"]

        if from_node not in node_records:
            node_records[from_node] = {"Name": from_node, "geometry": start_point}
        if to_node not in node_records:
            node_records[to_node] = {"Name": to_node, "geometry": end_point}

    nodes_gdf = gpd.GeoDataFrame(list(node_records.values()), crs=network_gdf.crs)
    nodes_gdf["IsOutfall"] = "NO"
    nodes_gdf["Elevation"] = np.nan
    nodes_gdf["BottomElev"] = np.nan
    nodes_gdf["MaxDepth"] = DEFAULT_MAX_DEPTH
    nodes_gdf["InitDepth"] = DEFAULT_INIT_DEPTH
    nodes_gdf["SurDepth"] = DEFAULT_SUR_DEPTH
    nodes_gdf["Aponded"] = DEFAULT_APONDED
    return nodes_gdf


def sample_dem_to_nodes(nodes_gdf: gpd.GeoDataFrame, dem_path: Path) -> gpd.GeoDataFrame:
    """Sample DEM values at each node location."""
    if rasterio is None:
        raise ImportError("rasterio is required to sample DEM elevations.")

    gdf = nodes_gdf.copy()

    with rasterio.open(dem_path) as src:
        original_crs = gdf.crs
        if src.crs is not None and gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)

        coords = [(geom.x, geom.y) for geom in gdf.geometry]
        sampled = list(src.sample(coords))
        values = [float(v[0]) if len(v) else np.nan for v in sampled]

        if src.nodata is not None:
            nodata = src.nodata
            values = [np.nan if np.isclose(v, nodata) else v for v in values]

        gdf["Elevation"] = values
        gdf["BottomElev"] = values

        if src.crs is not None and original_crs != src.crs:
            gdf = gdf.to_crs(original_crs)

    return gdf


def build_directed_graph(network_gdf: gpd.GeoDataFrame) -> nx.DiGraph:
    """Build a directed graph using From Node -> To Node."""
    _validate_columns(network_gdf, {"Link", "From Node", "To Node"}, "Network links")

    graph = nx.DiGraph()
    for _, row in network_gdf.iterrows():
        graph.add_edge(
            row["From Node"],
            row["To Node"],
            link_id=row["Link"],
        )
    return graph


def snap_wwtps_to_nearest_node(wwtp_gdf: gpd.GeoDataFrame, nodes_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Snap WWTP points to nearest network node."""
    _ensure_projected(nodes_gdf, "Node layer")

    result = wwtp_gdf.copy()
    result["WWTP_ID"] = result.index.astype(int)

    outlet_nodes: list[object] = []
    snap_distances: list[float] = []

    node_geoms = nodes_gdf.geometry.reset_index(drop=True)
    node_names = nodes_gdf["Name"].reset_index(drop=True)

    for _, row in result.iterrows():
        distances = node_geoms.distance(row.geometry)
        nearest_idx = int(distances.idxmin())
        outlet_nodes.append(node_names.loc[nearest_idx])
        snap_distances.append(float(distances.loc[nearest_idx]))

    result["OutletNode"] = outlet_nodes
    result["SnapDistance"] = snap_distances
    return result


def upstream_nodes_for_outlets(graph: nx.DiGraph, outlet_nodes: Sequence[object]) -> set[object]:
    """Return all upstream nodes draining to one or more outlet nodes."""
    visited: set[object] = set()
    stack = list(outlet_nodes)

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        stack.extend(graph.predecessors(node))

    return visited


def ancestors_inclusive(graph: nx.DiGraph, node: object) -> set[object]:
    """Return node and all nodes upstream of it."""
    result = {node}
    stack = [node]
    while stack:
        current = stack.pop()
        for pred in graph.predecessors(current):
            if pred not in result:
                result.add(pred)
                stack.append(pred)
    return result


def dedicated_nodes_for_outlet(
    graph: nx.DiGraph,
    selected_outlet: object,
    all_selected_outlets: Sequence[object],
) -> set[object]:
    """
    Return nodes belonging only to the selected outlet.

    Start from the full upstream set of `selected_outlet`, then remove any other
    selected outlet that lies upstream of it, together with everything upstream
    of that other outlet.
    """
    nodes = ancestors_inclusive(graph, selected_outlet)

    for other in all_selected_outlets:
        if other == selected_outlet:
            continue
        if other in nodes:
            nodes -= ancestors_inclusive(graph, other)

    return nodes


def extract_dedicated_subnetwork(
    network_gdf: gpd.GeoDataFrame,
    nodes_gdf: gpd.GeoDataFrame,
    graph: nx.DiGraph,
    selected_outlet: object,
    all_selected_outlets: Sequence[object],
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Extract one dedicated subnetwork for a selected outlet."""
    dedicated_nodes = dedicated_nodes_for_outlet(graph, selected_outlet, all_selected_outlets)

    pipe_mask = (
        network_gdf["From Node"].isin(dedicated_nodes)
        & network_gdf["To Node"].isin(dedicated_nodes)
    )
    pipes_gdf = network_gdf.loc[pipe_mask].copy()

    manholes_gdf = nodes_gdf[nodes_gdf["Name"].isin(dedicated_nodes)].copy()
    manholes_gdf["IsOutfall"] = np.where(
        manholes_gdf["Name"] == selected_outlet, "YES", "NO"
    )

    return pipes_gdf, manholes_gdf


def export_subnetwork(
    pipes_gdf: gpd.GeoDataFrame,
    manholes_gdf: gpd.GeoDataFrame,
    output_folder: Path,
    metadata: dict,
) -> None:
    """Write pipes, manholes, and metadata for one extracted subnetwork."""
    output_folder.mkdir(parents=True, exist_ok=True)
    pipes_gdf.to_file(output_folder / "pipes.shp")
    manholes_gdf.to_file(output_folder / "manholes.shp")

    with (output_folder / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)


def generate_subnetworks_from_wwtps(
    network_path: Path,
    wwtp_path: Path,
    dem_path: Path,
    output_root: Path,
    turn: int,
    field_map: NetworkFieldMap = NetworkFieldMap(),
) -> None:
    """
    Main GIS entry point.

    For each WWTP combination, export one dedicated subnetwork per selected outlet.
    """
    network_raw, wwtp_gdf = load_inputs(network_path, wwtp_path)
    network_gdf = prepare_master_network(network_raw, field_map=field_map)
    nodes_gdf = build_node_table_from_links(network_gdf)
    nodes_gdf = sample_dem_to_nodes(nodes_gdf, dem_path)
    graph = build_directed_graph(network_gdf)
    snapped_wwtps = snap_wwtps_to_nearest_node(wwtp_gdf, nodes_gdf)

    for combo in combinations(snapped_wwtps.index.tolist(), turn):
        combo_wwtps = snapped_wwtps.loc[list(combo)].copy()
        outlet_nodes = combo_wwtps["OutletNode"].tolist()
        combo_name = "_".join(f"{int(i):04d}" for i in combo)
        combo_root = output_root / f"combination_{combo_name}"

        for selected_outlet in outlet_nodes:
            pipes_gdf, manholes_gdf = extract_dedicated_subnetwork(
                network_gdf=network_gdf,
                nodes_gdf=nodes_gdf,
                graph=graph,
                selected_outlet=selected_outlet,
                all_selected_outlets=outlet_nodes,
            )

            output_folder = combo_root / f"outlet_{selected_outlet}"
            metadata = {
                "wwtp_indices": [int(i) for i in combo],
                "all_selected_outlets": [str(x) for x in outlet_nodes],
                "selected_outlet": str(selected_outlet),
                "n_pipes": int(len(pipes_gdf)),
                "n_manholes": int(len(manholes_gdf)),
                "default_diameter_mm": DEFAULT_PIPE_DIAMETER_MM,
                "network_path": str(network_path),
                "wwtp_path": str(wwtp_path),
                "dem_path": str(dem_path),
            }

            export_subnetwork(
                pipes_gdf=pipes_gdf,
                manholes_gdf=manholes_gdf,
                output_folder=output_folder,
                metadata=metadata,
            )

            print(
                f"Saved {output_folder}: "
                f"{len(pipes_gdf)} pipes, {len(manholes_gdf)} manholes, "
                f"outfall={selected_outlet}"
            )


if __name__ == "__main__":
    NETWORK_PATH = Path("../../../inputs/river_network.shp")
    WWTP_PATH = Path("../../../inputs/candidates.shp.shp")
    DEM_PATH = Path("../../../inputs/DEM_filled.tif")
    OUTPUT_ROOT = Path("../../../../module_3_generated_data/output/subnetworks")
    TURN = 3

    generate_subnetworks_from_wwtps(
        network_path=NETWORK_PATH,
        wwtp_path=WWTP_PATH,
        dem_path=DEM_PATH,
        output_root=OUTPUT_ROOT,
        turn=TURN,
        field_map=NetworkFieldMap(
            link_id="SEGMENT_ID",
            from_node="NODE_A",
            to_node="NODE_B",
            length="LENGTH",
            basin="BASIN",
            stream_order="ORDER",
        ),
    )

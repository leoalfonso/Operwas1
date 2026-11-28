"""Graph construction and feasibility checks for Operwas candidate networks."""

import networkx as nx
import numpy as np
import pandas as pd

from src.modules import config
from src.utils.custom_typing import Connection, Coordinate
from src.utils.node_types import NodeType


def read_outlet_locations(csv_path: str) -> tuple[list[Coordinate], list[Connection]]:
    """Read outlet coordinates and downstream connections from the input CSV."""
    df = pd.read_csv(csv_path)
    coordinates = [(float(x), float(y)) for x, y in zip(df["X"], df["Y"])]
    connections = [
        (int(node_id), int(conn_to), 1.0)
        for node_id, conn_to in zip(df["id"], df["connects_to"])
        if pd.notna(conn_to)
    ]
    return coordinates, connections


def graph_to_df(graph: nx.DiGraph) -> pd.DataFrame:
    """Convert a graph's node attributes to a DataFrame ordered by node index."""
    if not graph.nodes():
        return pd.DataFrame()
    idx_nodes_sorted = sorted(graph.nodes())
    node_datas = [graph.nodes[idx_node] for idx_node in idx_nodes_sorted]
    return pd.DataFrame(data=node_datas)


def parse_coordinate_string(coordinate_str: str) -> Coordinate:
    """Parse a coordinate stored as '(x, y)' text into a tuple of floats."""
    x_str, y_str = coordinate_str.strip('()').split(',')
    return float(x_str), float(y_str)


def get_data(file_path: str) -> pd.DataFrame:
    """Read node data and normalize serialized coordinates when needed."""
    df = pd.read_csv(file_path)
    if df.empty:
        return df
    if isinstance(df["coordinates"].iloc[0], str):
        df["coordinates"] = list(map(parse_coordinate_string, df["coordinates"]))
    return df


def create_graph_from_data_and_connections(
    subcatchment_data: pd.DataFrame,
    connections: list[Connection],
) -> nx.DiGraph:
    """Create the base directed graph used by all planning options."""
    if subcatchment_data.index.name == 'idx_node':
        subcatchment_data = subcatchment_data.reset_index()

    if "idx_node" not in subcatchment_data.columns:
        raise KeyError("The subcatchment data CSV must contain an 'idx_node' column.")

    graph = nx.DiGraph()
    for _, row in subcatchment_data.iterrows():
        node_id = int(row['idx_node'])
        node_attributes = row.to_dict()
        node_attributes['node_type'] = NodeType.NOTHING
        graph.add_node(node_id, **node_attributes)

    graph.add_weighted_edges_from(connections)
    return graph


def create_graph() -> nx.DiGraph:
    """Build the full candidate-location graph from generated subcatchment data."""
    subcatchment_data = get_data(config.GRAPH_DATA_FILE_PATH)
    _, connections = read_outlet_locations(config.OUTLETS_FILE_PATH)
    return create_graph_from_data_and_connections(subcatchment_data, connections)


GRAPH_DF = graph_to_df(create_graph())
POPULATION_SERVED_MAX = GRAPH_DF["population_served"].sum() if "population_served" in GRAPH_DF.columns else 0
NETWORK_LENGTH_MAX = GRAPH_DF["network_length"].sum() if "network_length" in GRAPH_DF.columns else 0


def feasibility_check(data_dict: dict[str, np.ndarray], full_graph: nx.DiGraph) -> None:
    """Validate that a solution does not double count served area or network length."""
    epsilon = 1e-1

    if "node_type" not in data_dict or "idx_node" not in data_dict:
        return

    active_wwtp_indices = data_dict["idx_node"][data_dict["node_type"] == NodeType.WWTP]

    if active_wwtp_indices.size > 0:
        all_served_nodes_indices = set()
        for wwtp_idx in active_wwtp_indices:
            ancestors = nx.ancestors(full_graph, wwtp_idx)
            all_served_nodes_indices.update(ancestors)
            all_served_nodes_indices.add(wwtp_idx)

        if 'idx_node' not in GRAPH_DF.columns:
            raise KeyError("'idx_node' column not found in the global GRAPH_DF. Check graph creation.")

        total_population_served_in_solution = GRAPH_DF[
            GRAPH_DF['idx_node'].isin(list(all_served_nodes_indices))
        ]['population_served'].sum()
        if total_population_served_in_solution > POPULATION_SERVED_MAX + epsilon:
            raise AssertionError(
                f"Population served ({total_population_served_in_solution}) exceeds maximum ({POPULATION_SERVED_MAX})."
            )

        total_network_length_in_solution = GRAPH_DF[
            GRAPH_DF['idx_node'].isin(list(all_served_nodes_indices))
        ]['network_length'].sum()
        if total_network_length_in_solution > NETWORK_LENGTH_MAX + epsilon:
            raise AssertionError(
                f"Network length ({total_network_length_in_solution}) exceeds maximum ({NETWORK_LENGTH_MAX})."
            )

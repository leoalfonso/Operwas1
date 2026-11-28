"""Utilities for loading and screening feasible pumping connections."""

from __future__ import annotations

from typing import Generator, Iterable, Optional

import networkx as nx
import numpy as np

from src.modules import config


class PumpingInfo:
    """Container for precomputed pumping head and pipeline-length matrices."""

    def __init__(self, pumping_height, pumping_lengths_pump, pumping_lengths_grav):
        self._pumping_height = pumping_height
        self._pumping_lengths_pump = pumping_lengths_pump
        self._pumping_lengths_grav = pumping_lengths_grav

    def get_pumping_height(self, i_start, i_end):
        """Return the pumping head required between two candidate nodes."""
        return self._pumping_height[i_start, i_end]

    def get_pumping_length_pump(self, i_start, i_end):
        """Return the pressurized pipe length between two candidate nodes."""
        return self._pumping_lengths_pump[i_start, i_end]

    def get_pumping_length_grav(self, i_start, i_end):
        """Return the gravity-flow pipe length after the pumping segment."""
        return self._pumping_lengths_grav[i_start, i_end]


def get_pumping_info() -> PumpingInfo:
    """Load the precomputed pumping arrays stored by module 1."""
    pumping_height = np.load(config.EXP_PUMPING_HEIGHT_FILE_PATH)
    pumping_lengths_pump = np.load(config.EXP_PUMPING_LENGTH_PUMP_FILE_PATH)
    pumping_lengths_grav = np.load(config.EXP_PUMPING_LENGTH_GRAV_FILE_PATH)
    return PumpingInfo(pumping_height, pumping_lengths_pump, pumping_lengths_grav)


def check_if_feasible_pumping_connection(
    idx_node_start: int,
    idx_node_end: int,
    graph: nx.DiGraph,
    pumping_info: PumpingInfo,
) -> bool:
    """Return whether a pumping link satisfies graph and hydraulic constraints."""
    if idx_node_start == idx_node_end:
        return False
    simple_paths = nx.all_simple_paths(graph, idx_node_start, idx_node_end)
    if next(simple_paths, False):
        return False
    pumping_height = pumping_info.get_pumping_height(idx_node_start, idx_node_end)
    if not (config.PUMPING_HEIGHT_MIN <= pumping_height <= config.PUMPING_HEIGHT_MAX):
        return False
    pumping_length_pump = pumping_info.get_pumping_length_pump(idx_node_start, idx_node_end)
    # Strict pumping experiments must not select a station with no pressure main.
    # 'indicative' retains the legacy feasibility rules for retrospective analysis.
    if (getattr(config, "PUMPING_ZERO_PRESSURE_POLICY", "indicative") == "reject"
            and pumping_length_pump <= 0.0):
        return False
    if not (config.PUMPING_LENGTH_PUMP_MIN <= pumping_length_pump <= config.PUMPING_LENGTH_PUMP_MAX):
        return False
    pumping_length_grav = pumping_info.get_pumping_length_grav(idx_node_start, idx_node_end)
    if not (config.PUMPING_LENGTH_GRAV_MIN <= pumping_length_grav <= config.PUMPING_LENGTH_GRAV_MAX):
        return False
    pumping_length_total = pumping_length_pump + pumping_length_grav
    if not (config.PUMPING_LENGTH_TOTAL_MIN <= pumping_length_total <= config.PUMPING_LENGTH_TOTAL_MAX):
        return False
    return True


def get_feasible_pumping_connections(graph: nx.DiGraph, pumping_info: PumpingInfo) -> list[tuple[int, int]]:
    """List all candidate-to-candidate pumping connections that remain feasible."""
    feasible_connections = []
    for idx_start in graph.nodes():
        for idx_end in graph.nodes():
            if check_if_feasible_pumping_connection(idx_start, idx_end, graph, pumping_info):
                feasible_connections.append((idx_start, idx_end))
    return feasible_connections


def check_if_simple_path_exists(idx_node_start: int, idx_node_end: int, graph: nx.DiGraph) -> bool:
    """Return whether a simple directed path exists between two nodes."""
    simple_paths = nx.all_simple_paths(graph, idx_node_start, idx_node_end)
    if next(simple_paths, False):
        return True
    return False


def check_if_simple_path_exists_along_path(path: Iterable[int], graph: nx.DiGraph) -> bool:
    """Check if a directed simple path exists between non-adjacent nodes on a path."""
    path = list(path)
    for i_start in range(len(path)):
        for i_end in range(i_start + 2, len(path)):
            if check_if_simple_path_exists(path[i_start], path[i_end], graph):
                return True
    return False


def all_feasible_simple_pumping_paths(
    idx_node_start: int,
    idx_node_end: int,
    graph: nx.DiGraph,
    pumping_info: PumpingInfo,
    max_path_length: Optional[int] = None,
) -> Generator[list[int], None, None]:
    """Yield simple pumping paths whose individual links remain feasible."""
    graph_feasible_pumping = get_feasible_pumping_graph(graph, pumping_info)
    all_simple_paths = nx.all_simple_paths(
        graph_feasible_pumping,
        idx_node_start,
        idx_node_end,
        cutoff=max_path_length,
    )
    for simple_path in all_simple_paths:
        if len(simple_path) <= 2 or (not check_if_simple_path_exists_along_path(simple_path, graph)):
            yield simple_path


def get_feasible_pumping_graph(graph: nx.DiGraph, pumping_info: PumpingInfo) -> nx.DiGraph:
    """Build a graph containing only the feasible pumping connections."""
    feasible_connections = get_feasible_pumping_connections(graph, pumping_info)
    graph_feasible_pumping = nx.DiGraph()
    graph_feasible_pumping.add_nodes_from(graph.nodes(data=True))
    graph_feasible_pumping.add_edges_from(feasible_connections)
    return graph_feasible_pumping

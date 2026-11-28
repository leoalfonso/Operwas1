"""Helpers that convert optimizer decision variables into Join_Calcul inputs."""

from __future__ import annotations

from typing import Dict, List

import networkx as nx
import numpy as np

from src.modules.accumulate import calc_networklength_accum_nodes, calc_pop_accum_nodes
from src.utils.node_types import NodeType
from src.utils.pumping_info import PumpingInfo


def prepare_data_for_join_calcul(
    solution_variables: List,
    graph_full: nx.DiGraph,
    data_dict_base_all_nodes: Dict[str, np.ndarray],
    pumping_info: PumpingInfo,
) -> Dict[str, np.ndarray]:
    """Prepare a node-level data dictionary for ``Join_Calcul``.

    The same helper is used by the three planning modes:
    no pumping, fixed-number WWTP selection, and graph-based pumping.
    The function normalizes their decision-variable formats into a common
    dictionary describing the active nodes and their accumulated attributes.
    """
    data_dict_all_candidates = {key: val.copy() for key, val in data_dict_base_all_nodes.items()}
    num_total_candidates = graph_full.number_of_nodes()

    if isinstance(solution_variables[0], nx.DiGraph):
        graph_for_accumulation = solution_variables[0]
        for node_idx, node_attrs in graph_for_accumulation.nodes(data=True):
            node_type = node_attrs.get("node_type", NodeType.NOTHING)
            data_dict_all_candidates["node_type"][node_idx] = node_type
            if node_type in [NodeType.WWTP, NodeType.WWPS]:
                successors = list(graph_for_accumulation.successors(node_idx))
                data_dict_all_candidates["connects_to"][node_idx] = successors[0] if successors else -1
            else:
                data_dict_all_candidates["connects_to"][node_idx] = -2
    else:
        graph_for_accumulation = graph_full.copy()
        if isinstance(solution_variables[0], list) and isinstance(solution_variables[0][0], NodeType):
            node_types_selected = [vs[0] for vs in solution_variables]
        elif isinstance(solution_variables[0], int):
            chosen_candidate_indices = solution_variables
            node_types_selected = [NodeType.NOTHING] * num_total_candidates
            for candidate_idx in chosen_candidate_indices:
                if 0 <= candidate_idx < num_total_candidates:
                    node_types_selected[candidate_idx] = NodeType.WWTP
        else:
            raise TypeError(
                f"Unsupported solution variable type for data preparation: {type(solution_variables[0])}"
            )

        data_dict_all_candidates["node_type"] = np.array(node_types_selected, dtype=NodeType)
        for i, node_type in enumerate(node_types_selected):
            graph_for_accumulation.nodes[i]["node_type"] = node_type
            data_dict_all_candidates["connects_to"][i] = -1 if node_type == NodeType.WWTP else -2

    # A PS's destination is a decision variable. Use that selected directed
    # connection to retrieve the hydraulic parameters from the precomputed
    # origin/destination matrices. Do not leave the initial zero defaults.
    for node_idx in graph_for_accumulation.nodes():
        if data_dict_all_candidates["node_type"][node_idx] != NodeType.WWPS:
            continue
        successors = list(graph_for_accumulation.successors(node_idx))
        if len(successors) != 1:
            raise ValueError(f"WWPS {node_idx} must have exactly one destination: {successors}")
        dest_idx = successors[0]
        pump_len = float(pumping_info.get_pumping_length_pump(node_idx, dest_idx))
        grav_len = float(pumping_info.get_pumping_length_grav(node_idx, dest_idx))
        height = float(pumping_info.get_pumping_height(node_idx, dest_idx))
        if not np.all(np.isfinite([pump_len, grav_len, height])) or pump_len + grav_len <= 0:
            raise ValueError(f"Invalid precomputed pumping parameters for {node_idx} -> {dest_idx}")
        data_dict_all_candidates["pumping_length_pump"][node_idx] = pump_len
        data_dict_all_candidates["pumping_length_grav"][node_idx] = grav_len
        data_dict_all_candidates["pumping_height"][node_idx] = height

    activated_mask = np.array(
        [nt != NodeType.NOTHING for nt in data_dict_all_candidates["node_type"]],
        dtype=bool,
    )
    data_dict_all_candidates["activated"] = activated_mask
    data_dict_active_nodes = {key: val[activated_mask] for key, val in data_dict_all_candidates.items()}

    if not np.any(activated_mask):
        return data_dict_active_nodes

    for i in range(num_total_candidates):
        for key in data_dict_all_candidates:
            if key.startswith("population_served__town_"):
                graph_for_accumulation.nodes[i][key] = data_dict_all_candidates[key][i]

    # Every active TP and PS is an interception point for gravity collection.
    # A downstream PS must pump the wastewater accumulated from upstream PSs.
    active_outlet_indices = data_dict_active_nodes["idx_node"]
    population_served_per_outlet = calc_pop_accum_nodes(graph_for_accumulation, active_outlet_indices)
    network_length_per_outlet = calc_networklength_accum_nodes(graph_for_accumulation, active_outlet_indices)

    map_original_idx_to_active_idx = {
        orig_idx: i for i, orig_idx in enumerate(data_dict_active_nodes["idx_node"])
    }

    for original_wwtp_idx, pop_data in population_served_per_outlet.items():
        if original_wwtp_idx in map_original_idx_to_active_idx:
            active_idx = map_original_idx_to_active_idx[original_wwtp_idx]
            pop_served_total_for_node = 0.0
            for town_col_name, pop_served_town in pop_data.items():
                if town_col_name in data_dict_active_nodes:
                    data_dict_active_nodes[town_col_name][active_idx] = pop_served_town
                pop_served_total_for_node += pop_served_town
            data_dict_active_nodes["population_served"][active_idx] = pop_served_total_for_node

    for original_wwtp_idx, net_len in network_length_per_outlet.items():
        if original_wwtp_idx in map_original_idx_to_active_idx:
            active_idx = map_original_idx_to_active_idx[original_wwtp_idx]
            data_dict_active_nodes["network_length"][active_idx] = net_len

    return data_dict_active_nodes

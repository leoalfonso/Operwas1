"""Run the Operwas optimizer with both WWTPs and pumping stations."""

import copy
import os
import pathlib

import networkx as nx
import numpy as np
from platypus import NSGAII, Problem, Solution, nondominated

from src.modules import config
from src.modules.base import OperwaFastBase, store_results_archive
from src.modules.config import JSON_TP_TRAINS_PATH as path_knowledge_base
from src.modules.custom_platypus import (
    PumpingGraphType,
    PumpingGraphVariator,
    check_graph_correctness,
)
from src.modules.data_preparation import prepare_data_for_join_calcul
from src.modules.operwa_library_options import Join_Calcul
from src.utils.graph_and_check import feasibility_check
from src.utils.node_types import NodeType

SCRIPT_NAME = pathlib.Path(__file__).stem


class OperwaFastGeneticPumping(OperwaFastBase):
    """Multi-objective problem whose single decision variable is a directed graph."""

    def __init__(self):
        n_objectives = 2
        n_vars = 1
        super().__init__(n_vars, n_objectives, SCRIPT_NAME)

        self.types[0] = PumpingGraphType(
            copy.deepcopy(self._graph_base),
            self._feasible_pump_conns_list,
            w_nt_nothing=config.WEIGHT_NODE_TYPE_NOTHING,
            w_nt_wwtp=config.WEIGHT_NODE_TYPE_WWTP,
            w_nt_wwps=config.WEIGHT_NODE_TYPE_WWPS,
        )

        self.directions[0] = Problem.MAXIMIZE
        self.directions[1] = Problem.MAXIMIZE
        self._idx_evaluation = -1

    def evaluate(self, solution: Solution):
        """Evaluate one graph-based pumping configuration."""
        self._idx_evaluation += 1
        if self._idx_evaluation % 100 == 0:
            print(f"Evaluation #{self._idx_evaluation} for {SCRIPT_NAME}")

        current_graph_config: nx.DiGraph = solution.variables[0]

        if not check_graph_correctness(current_graph_config):
            solution.objectives[:] = (-float('inf'), -float('inf'))
            solution.feasible = False
            return

        data_dict_for_active_nodes = prepare_data_for_join_calcul(
            solution.variables,
            self._graph,
            self._data_dict_base,
            self._pumping_info,
        )

        try:
            feasibility_check(data_dict_for_active_nodes, self._graph)
        except AssertionError:
            solution.objectives[:] = (-float('inf'), -float('inf'))
            solution.feasible = False
            return

        do_store_total_results = (
            config.RUN_RESULTS_STORE_RESULTS_TOTAL_INTERVAL is not None
            and self._idx_evaluation % config.RUN_RESULTS_STORE_RESULTS_TOTAL_INTERVAL == 0
        )
        do_store_nodes_results = (
            config.RUN_RESULTS_STORE_RESULTS_NODES_INTERVAL is not None
            and self._idx_evaluation % config.RUN_RESULTS_STORE_RESULTS_NODES_INTERVAL == 0
        )

        benf_cost_ratio, coverage, results_total, results_nodes = Join_Calcul(
            data_dict_for_active_nodes,
            self._interpolators,
            store_total_results=do_store_total_results,
            store_node_results=do_store_nodes_results,
            knowledge_base_path=path_knowledge_base,
        )

        solution.objectives[:] = (benf_cost_ratio, coverage)
        solution.feasible = True
        solution._idx_evaluation = self._idx_evaluation

        solution_vars_for_storage = None
        if (
            config.RUN_RESULTS_STORE_RESULTS_SOLUTIONS_INTERVAL is not None
            and self._idx_evaluation % config.RUN_RESULTS_STORE_RESULTS_SOLUTIONS_INTERVAL == 0
        ):
            solution_vars_for_storage = self._data_dict_base["connects_to"].copy()
            for node_idx, node_attrs in current_graph_config.nodes(data=True):
                node_type = node_attrs.get("node_type", NodeType.NOTHING)
                if node_type == NodeType.WWTP:
                    solution_vars_for_storage[node_idx] = -1
                elif node_type == NodeType.WWPS:
                    successors = list(current_graph_config.successors(node_idx))
                    solution_vars_for_storage[node_idx] = successors[0] if successors else -2
                else:
                    solution_vars_for_storage[node_idx] = -2

        if results_nodes is not None:
            if "idx_node" in data_dict_for_active_nodes and data_dict_for_active_nodes["idx_node"].shape[0] > 0:
                results_nodes["idx_evaluation"] = np.full(
                    (data_dict_for_active_nodes["idx_node"].shape[0],),
                    self._idx_evaluation,
                )
            else:
                results_nodes["idx_evaluation"] = np.array([self._idx_evaluation])

        if results_total is not None:
            results_total["idx_evaluation"] = self._idx_evaluation

        self.store_results(solution_vars_for_storage, results_total, results_nodes)


def run_operwa_fast_genetic_pumping(n_generations: int, population_size: int):
    """Run NSGA-II for the pumping-enabled planning mode."""
    n_total_evaluations = n_generations * population_size
    if n_total_evaluations <= 0:
        print("Error: Number of evaluations must be > 0.")
        return
    problem = OperwaFastGeneticPumping()
    variator = PumpingGraphVariator(
        copy.deepcopy(problem._graph_base),
        problem._feasible_pump_conns_list,
        mutation_rate=config.MUTATION_PROBABILITY,
        w_nt_nothing=config.WEIGHT_NODE_TYPE_NOTHING,
        w_nt_wwtp=config.WEIGHT_NODE_TYPE_WWTP,
        w_nt_wwps=config.WEIGHT_NODE_TYPE_WWPS,
        prob_crossover=config.CROSSOVER_PROBABILITY,
    )
    algorithm = NSGAII(problem, population_size=population_size, variator=variator, archive=[])
    print(f"Running NSGA-II for {SCRIPT_NAME}: {n_total_evaluations} evaluations...")
    algorithm.run(n_total_evaluations)
    print(f"Optimization run completed for {SCRIPT_NAME}.")
    store_results_archive(algorithm, SCRIPT_NAME)
    # Main decision-support output: post-process the recorded evaluations.
    from src.utils.plotting_functions.pareto_cost_composition import write_run_output
    write_run_output(algorithm, config, SCRIPT_NAME)
    from src.utils.plotting_functions.pareto_layouts import write_run_layout
    write_run_layout(algorithm, config, SCRIPT_NAME)
    if algorithm.result:
        pareto_front_solutions = nondominated(algorithm.result)
        print(f"Found {len(pareto_front_solutions)} solutions on the Pareto front.")
    else:
        print("No solutions found in the algorithm result to plot.")



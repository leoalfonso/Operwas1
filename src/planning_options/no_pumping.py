"""Run the Operwas optimizer without wastewater pumping stations."""

import os
import pathlib

import numpy as np
from platypus import NSGAII, Problem, Solution, Subset, nondominated

from src.modules import config
from src.modules.base import OperwaFastBase, store_results_archive
from src.modules.config import JSON_TP_TRAINS_PATH as path_knowledge_base
from src.modules.data_preparation import prepare_data_for_join_calcul
from src.modules.operwa_library_options import Join_Calcul
from src.utils.graph_and_check import create_graph, feasibility_check
from src.utils.node_types import NodeType

SCRIPT_NAME = pathlib.Path(__file__).stem
THERE_IS_INITIAL_SEED = False


class OperwaFast(OperwaFastBase):
    """Multi-objective problem that chooses any number of WWTP candidates."""

    def __init__(self):
        n_objectives = 2
        self._graph_full = create_graph()
        n_vars = self._graph_full.number_of_nodes()
        super().__init__(n_vars, n_objectives, SCRIPT_NAME)
        for i in range(len(self.types)):
            self.types[i] = Subset([NodeType.NOTHING, NodeType.WWTP], 1)
        self.directions[0] = Problem.MAXIMIZE
        self.directions[1] = Problem.MAXIMIZE
        self._idx_evaluation = -1

    def evaluate(self, solution: Solution):
        """Evaluate one no-pumping solution on benefit/cost and coverage."""
        self._idx_evaluation += 1
        if self._idx_evaluation % 100 == 0:
            print(f"Evaluation #{self._idx_evaluation} for {SCRIPT_NAME}")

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
            solution_vars_for_storage = [v[0].value for v in solution.variables]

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


def run_operwa_fast(n_generations: int, population_size: int):
    """Run NSGA-II for the no-pumping planning mode."""
    n_total_evaluations = n_generations * population_size
    if n_total_evaluations <= 0:
        return
    problem = OperwaFast()
    algorithm = NSGAII(problem, population_size=population_size, archive=[])
    print(f"Running NSGA-II for {n_total_evaluations} evaluations...")
    algorithm.run(n_total_evaluations)
    print("Optimization run completed.")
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



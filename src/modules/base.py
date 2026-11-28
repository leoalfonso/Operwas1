import csv
import copy
import os
import pathlib
from typing import Optional, List, Union, Dict

import numpy as np
import pandas as pd
import networkx as nx
from platypus import Algorithm, Problem, Solution

from src.modules import config
from src.utils.custom_typing import Scalar
from src.utils.graph_and_check import create_graph, graph_to_df
from src.utils.interpolation import get_all_interpolators_combined
from src.utils.pumping_info import (get_feasible_pumping_connections,
                                    get_pumping_info)
from src.utils.utils import (create_dir_with_unique_suffix,
                             describe_data_dict,
                             get_generation_from_evaluations,
                             parse_config_to_json,
                             print_and_save_run_summary)
from src.utils.node_types import NodeType


class OperwaFastBase(Problem):
    def __init__(self, n_vars: int, n_objectives: int, script_name: str):
        super().__init__(n_vars, n_objectives)

        self._graph_base = create_graph()
        if not self._graph_base.nodes():
            raise ValueError("OperwaFastBase Error: create_graph() returned an empty graph.")
        self._graph = copy.deepcopy(self._graph_base)

        df = graph_to_df(self._graph_base)
        self._data_dict_base = {str(col_name): values.to_numpy() for col_name, values in df.items()}

        num_nodes = self._graph_base.number_of_nodes()
        if "idx_node" not in self._data_dict_base:
            self._data_dict_base["idx_node"] = np.array(list(self._graph_base.nodes()))

        required_cols = {
            "activated": False, "connects_to": -2, "node_type": NodeType.NOTHING,
            "land_cost": 0.0, "idx_town": -1,
            "pumping_height": 0.0, "pumping_length_pump": 0.0, "pumping_length_grav": 0.0
        }
        for col, default_val in required_cols.items():
            if col not in self._data_dict_base:
                if isinstance(default_val, NodeType):
                    self._data_dict_base[col] = np.full(num_nodes, default_val, dtype=NodeType)
                else:
                    self._data_dict_base[col] = np.full(num_nodes, default_val)

        self._interpolators = get_all_interpolators_combined()
        self._pumping_info = get_pumping_info()

        # This creates the list of lists that custom_platypus.py expects
        feasible_pumping_conns_flat = list(
            get_feasible_pumping_connections(self._graph_base, self._pumping_info))

        self._feasible_pump_conns_list = [[j for i2, j in feasible_pumping_conns_flat if i == i2]
                                          for i in self._graph_base.nodes()]

        self._idx_evaluation = -1

        results_dir_path, unique_suffix = create_dir_with_unique_suffix(
            os.path.join(config.PATH_RUN_RESULTS_FOLDER, script_name), "run")

        configuration_file_path = os.path.join(results_dir_path, f"config_{unique_suffix}.json")
        try:
            with open(configuration_file_path, "w") as file:
                file.write(parse_config_to_json())
        except Exception as e:
            print(f"Warning: Could not write configuration file: {e}")

        try:
            self._run_summary = print_and_save_run_summary(
                script_name=script_name,
                results_dir_path=results_dir_path,
                unique_suffix=unique_suffix,
                n_vars=n_vars,
                n_objectives=n_objectives,
            )
        except Exception as e:
            print(f"Warning: Could not print/save run summary: {e}")
            self._run_summary = None

        # The pumping optimiser has one *graph* decision variable, but stores
        # one flattened node assignment per candidate in solutions_*.csv.
        n_solution_columns = (
            self._graph_base.number_of_nodes() if script_name == "genetic_pumping" else n_vars
        )
        self._solutions_file_headers = ["idx_run"] + [f"var_{i}" for i in range(n_solution_columns)]
        solutions_file_path = os.path.join(results_dir_path, f"solutions_{unique_suffix}.csv")
        self._solutions_file_path = solutions_file_path
        try:
            with open(self._solutions_file_path, 'w') as file:
                file.write(','.join(self._solutions_file_headers) + '\n')
        except Exception as e:
            print(f"Warning: Could not write headers to solutions file: {e}")

        self._results_nodes_file_path = os.path.join(results_dir_path, f"results_nodes_{unique_suffix}.csv")
        self._results_nodes_summary_file_path = os.path.join(results_dir_path,
                                                             f"results_nodes_summary_{unique_suffix}.csv")
        self._results_total_file_path = os.path.join(results_dir_path, f"results_total_{unique_suffix}.csv")
        self._results_archive_file_path = os.path.join(results_dir_path, f"results_archive_{unique_suffix}.csv")

    def evaluate(self, solution: Solution) -> None:
        raise NotImplementedError("The 'evaluate' method must be implemented by subclasses.")

    def store_results(self,
                      solution_variables: Optional[Union[np.ndarray, List]],
                      results_total: Optional[Dict[str, Scalar]],
                      results_nodes: Optional[Dict[str, np.ndarray]]) -> None:

        if solution_variables is not None:
            try:
                # Convert solution variables to a standard Python list
                # This handles platypus.types.FixedLengthArray and other list-like objects.
                flat_solution_vars = list(solution_variables)

                vals_to_write = [self._idx_evaluation] + flat_solution_vars
                string_to_write = ','.join(map(str, vals_to_write))
                with open(self._solutions_file_path, 'a') as file:
                    file.write(string_to_write + '\n')
            except Exception as e:
                print(f"Warning: Could not write to solutions file: {e}")

        if results_total is not None:
            try:
                file_exists = os.path.exists(self._results_total_file_path) and os.path.getsize(
                    self._results_total_file_path) > 0
                with open(self._results_total_file_path, 'a', newline='', encoding='utf-8') as file:
                    writer = csv.writer(file)
                    if not file_exists:
                        writer.writerow(results_total.keys())
                    writer.writerow(results_total.values())
            except Exception as e:
                print(f"Warning: Could not write to results_total file: {e}")

        if results_nodes is not None:
            try:
                df_results_nodes = pd.DataFrame(data=results_nodes)
                file_exists = os.path.exists(self._results_nodes_file_path) and os.path.getsize(
                    self._results_nodes_file_path) > 0
                df_results_nodes.to_csv(self._results_nodes_file_path, mode='a', header=not file_exists, index=False)
            except Exception as e:
                print(f"Warning: Could not write to results_nodes file: {e}")

            if config.RUN_RESULTS_STORE_RESULTS_NODES_SUMMARY_INTERVAL is not None:
                if self._idx_evaluation % config.RUN_RESULTS_STORE_RESULTS_NODES_SUMMARY_INTERVAL == 0:
                    try:
                        results_nodes_summary = describe_data_dict(results_nodes)
                        results_nodes_summary["idx_evaluation"] = self._idx_evaluation
                        file_exists_summary = os.path.exists(self._results_nodes_summary_file_path) and os.path.getsize(
                            self._results_nodes_summary_file_path) > 0
                        with open(self._results_nodes_summary_file_path, 'a') as file:
                            if not file_exists_summary:
                                file.write(','.join(map(str, results_nodes_summary.keys())) + '\n')
                            file.write(','.join(map(str, results_nodes_summary.values())) + '\n')
                    except Exception as e:
                        print(f"Warning: Could not write to results_nodes_summary file: {e}")


def store_results_archive(algorithm: Algorithm, script_name_for_file: str) -> None:
    if not algorithm.archive:
        print(f"No solutions in archive to store for {script_name_for_file}.")
        return

    archive_file_path = getattr(algorithm.problem, '_results_archive_file_path', None)
    if archive_file_path is None:
        print("Warning: _results_archive_file_path not found on algorithm.problem. Cannot save archive.")
        return

    try:
        population_size = algorithm.population_size if hasattr(algorithm,
                                                               'population_size') and algorithm.population_size > 0 else 1

        archive_data = []
        for s in algorithm.archive:
            solution_data = {
                "idx_evaluation_birth": getattr(s, '_idx_evaluation', -1),
                "idx_generation_birth": get_generation_from_evaluations(getattr(s, '_idx_evaluation', -1),
                                                                        population_size)
            }
            for i, obj in enumerate(s.objectives):
                solution_data[f"objective_{i}"] = obj

            # Robustly handle different variable structures from each planning option
            if isinstance(s.variables[0], nx.Graph):
                solution_data[
                    "variable_0"] = f"graph_nodes_{s.variables[0].number_of_nodes()}_edges_{s.variables[0].number_of_edges()}"
            else:
                # This handles both list-of-lists from Subset and FixedLengthArray from Integer
                flat_vars = []
                for var_item in s.variables:
                    if isinstance(var_item, list):  # Handles Subset like [[NodeType.WWTP]]
                        flat_vars.append(var_item[0])
                    else:  # Handles Integer like 10
                        flat_vars.append(var_item)

                for i, var in enumerate(flat_vars):
                    solution_data[f"variable_{i}"] = var.value if isinstance(var, NodeType) else var
            archive_data.append(solution_data)

        df_archive = pd.DataFrame(archive_data)
        df_archive.to_csv(archive_file_path, index_label="idx_archive")
        print(f"Algorithm archive stored in: {archive_file_path}")

    except Exception as e:
        print(f"Error storing results archive for {script_name_for_file}: {e}")
        import traceback
        traceback.print_exc()

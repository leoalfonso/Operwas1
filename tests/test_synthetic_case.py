"""Read-only integration tests on the packaged 100x100 synthetic case.

Tests do not validate hydraulic sizing, licensing, or full NSGA-II execution.
"""
from __future__ import annotations
import hashlib, json, unittest
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

ROOT=Path(__file__).resolve().parents[1]
CASE=ROOT/'examples/synthetic_case'

class SyntheticCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CASE.exists(): raise unittest.SkipTest('Synthetic example not installed')

    def test_population_grid_and_dem(self):
        import rasterio
        p=CASE/'inputs'
        with rasterio.open(p/'DEM_filled.tif') as d, rasterio.open(p/'population.tif') as pop:
            self.assertEqual((d.width,d.height),(100,100))
            self.assertEqual((pop.width,pop.height),(100,100))
            self.assertAlmostEqual(abs(d.transform.a),30.0)
            self.assertAlmostEqual(abs(d.transform.e),30.0)
            self.assertEqual(d.crs,pop.crs)
            self.assertEqual(pop.crs.is_projected,True)
            self.assertAlmostEqual(float(pop.read(1).sum()),15000.0,places=3)

    def test_graph_and_population_tables(self):
        p=CASE/'inputs/wwtp_locations_many.csv'
        f=pd.read_csv(p);self.assertEqual(len(f),9)
        self.assertListEqual(f.id.tolist(),list(range(9)))
        g=nx.DiGraph();g.add_nodes_from(range(9))
        g.add_edges_from((int(r.id),int(r.connects_to)) for r in f.itertuples() if pd.notna(r.connects_to))
        self.assertTrue(nx.is_directed_acyclic_graph(g))
        m=pd.read_csv(CASE/'generated_databases/module_1/subcatchments/subcatchment_all.csv')
        self.assertEqual(len(m),9)
        self.assertAlmostEqual(m.population_served.sum(),15000.0,places=3)

    def test_workbook_and_onsite_costs(self):
        from src.inputs import path_user_inputs
        installed=Path(path_user_inputs).resolve()
        original=CASE/'inputs/operwas_user_input_synthetic.xlsx'
        self.assertEqual(installed,original.resolve())
        self.assertEqual(hashlib.sha256(installed.read_bytes()).digest(),hashlib.sha256(original.read_bytes()).digest())
        v=json.loads((CASE/'config/onsite.json').read_text())
        self.assertEqual(v['onsite_construct_cost_ils_unit'],2550)
        self.assertEqual(v['onsite_empty_cost_ils'],450)
        self.assertIn('from openpyxl import load_workbook',(ROOT/'src/user_inputs.py').read_text())

    def test_reference_histories_and_decisions(self):
        from src.utils.plotting_functions.pareto_cost_composition import load_results, pareto_front, select_points, ID, X, Y, TOTAL, WW, COSTS
        from src.utils.plotting_functions.pareto_layouts import selected_layout
        from src.utils.plotting_functions.pareto_convergence import load_objectives
        ref=CASE/'reference_results'
        for scenario in ('A0','A1','A2','B0','B1','B2'):
            with self.subTest(scenario=scenario):
                d=ref/scenario
                raw=pd.read_csv(d/'results_total_reference.csv')
                sol=pd.read_csv(d/'solutions_reference.csv')
                self.assertEqual(len(raw),10000)
                self.assertEqual(len(sol),10000)
                self.assertEqual(set(raw[ID]),set(sol.idx_run))
                self.assertEqual(len(load_objectives(d)),10000)
                self.assertTrue(np.allclose(raw[Y],raw['Total benefits  (ILS PV)']/raw[TOTAL],rtol=0,atol=1e-12))
                self.assertTrue(np.allclose(raw[TOTAL],raw[WW]+sum(raw[c] for c in list(COSTS.values())[2:]),rtol=0,atol=1e-6))
                front=pareto_front(load_results(d)); chosen=select_points(front)['compromise']
                layout=selected_layout(d,'genetic_pumping' if scenario.startswith('B') else 'no_pumping',9)
                self.assertEqual(int(chosen[ID]),layout['idx_evaluation'])
                self.assertAlmostEqual(chosen[X],layout['coverage'])
                self.assertAlmostEqual(chosen[Y],layout['bcr'])
                self.assertTrue(len(layout['TP'])>0)
                self.assertTrue(np.allclose(raw[X],raw['Total population supplied by WWTPs (inhab)']/15000,rtol=0,atol=1e-12))
                if scenario.startswith('B'):
                    self.assertGreater(len(layout['PS']),0)
                    self.assertGreater(len(layout['pumping']),0)

    def test_frozen_data_checksums(self):
        manifest=json.loads((CASE/'data_checksums.json').read_text())
        for path, digest in manifest.items():
            self.assertEqual(hashlib.sha256((CASE/path).read_bytes()).hexdigest(),digest,path)

    def test_onsite_cost_algebra(self):
        import src.user_inputs as usin
        from src.modules.operwa_library_options import onsite_treat_costs
        from unittest.mock import patch
        overrides=json.loads((CASE/'config/onsite.json').read_text())
        with patch.multiple(usin, create=True, **overrides):
            construction, annual, population=onsite_treat_costs(24.8,0)
        self.assertAlmostEqual(construction,2550)
        self.assertAlmostEqual(annual,900)
        self.assertAlmostEqual(population,24.8)

    def test_refined_lookup_combinations(self):
        from src.modules.module_3_pipe_network_design.sewer_cost_lookup import SewerCostLookup
        from src.modules import config
        from itertools import combinations
        path=Path(config.SEWER_NETWORK_COST_SUMMARY_CSV_PATH)
        lookup=SewerCostLookup.from_csv(path)
        for k, table in [(1,lookup.singles),(2,lookup.pairs),(3,lookup.triples)]:
            self.assertEqual(set(table),set(combinations(range(9),k)))
            for ids,cost in table.items():
                self.assertAlmostEqual(lookup.estimate_cost(ids,mode='option3'),cost)
        self.assertTrue(np.isfinite(lookup.estimate_cost([0,1,2,3],mode='option3')))

    def test_swmm_input_structure(self):
        paths=list((CASE/'generated_databases/module_3').rglob('*.inp'))
        self.assertGreaterEqual(len(paths),14)
        for path in paths:
            text=path.read_text()
            self.assertTrue(all(k in text for k in ('[OPTIONS]','[JUNCTIONS]','[OUTFALLS]','[CONDUITS]','[XSECTIONS]','[DWF]')))

if __name__=='__main__':unittest.main()

import unittest,tempfile
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from src.utils.node_types import NodeType
from src.modules.accumulate import calc_pop_accum,calc_networklength_accum
from src.utils.pumping_info import PumpingInfo,check_if_feasible_pumping_connection
from src.modules import config
from src.modules.module_3_pipe_network_design.sewer_cost_lookup import SewerCostLookup
from src.modules.module_4_treatment_trains import TT_knowledgebase_model as kb

class CoreTests(unittest.TestCase):
    def test_pumped_population_vs_sewers(self):
        g=nx.DiGraph()
        for i,t in enumerate([NodeType.NOTHING,NodeType.WWPS,NodeType.WWPS,NodeType.WWTP]):g.add_node(i,node_type=t,network_length=10.,population_served__town_0=100.)
        g.add_weighted_edges_from([(0,1,1.),(1,2,1.),(2,3,1.)])
        self.assertEqual(calc_pop_accum(g,3,0)[0],400.)
        self.assertEqual(calc_networklength_accum(g,1)[0],20.)
        self.assertEqual(calc_networklength_accum(g,3)[0],10.)
    def test_lookup_and_kb(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cost.csv';pd.DataFrame([{'ID_outlet1':0,'cost_ww_network_1_outlets':100},{'ID_outlet1':1,'cost_ww_network_1_outlets':150},{'ID_outlet1':0,'ID_outlet2':1,'cost_ww_network_2_outlets':220}]).to_csv(p,index=False)
            s=SewerCostLookup.from_csv(p);self.assertEqual(s.estimate_cost([0,1],mode='option3'),220.)
        path=Path(config.JSON_TP_TRAINS_PATH);kb.load_technology_data(str(path));self.assertTrue(kb.CONFIG_LOADED);self.assertTrue(kb.RE_USE_STANDARDS);self.assertEqual(len(kb.POLLUTANTS),6)
    def test_strict_pressure(self):
        prev=config.PUMPING_ZERO_PRESSURE_POLICY
        try:
            config.PUMPING_ZERO_PRESSURE_POLICY='reject'
            g=nx.DiGraph();g.add_nodes_from(range(2));a=np.zeros((2,2));h=a.copy();h[0,1]=3.;l=a.copy();l[0,1]=100.
            self.assertTrue(check_if_feasible_pumping_connection(0,1,g,PumpingInfo(h,l,a)))
            self.assertFalse(check_if_feasible_pumping_connection(1,0,g,PumpingInfo(h,l,a)))
        finally:config.PUMPING_ZERO_PRESSURE_POLICY=prev

# Additional tests are discovered by unittest; run_treatment_module_integration is
# exercised with arbitrary toy flows, not a reconstruction of the synthetic case.
class StandaloneComponentTests(unittest.TestCase):
    def test_treatment_train_generation(self):
        from src.modules.module_4_treatment_trains import operwa_TT_module as tt
        kb.load_technology_data(config.JSON_TP_TRAINS_PATH)
        kb.initialize_economic_parameters(20,.05,.6,1.)
        r=tt.run_treatment_module_integration(np.array([50.,500.,500.,500.]),np.array(['cas with agr. reuse','cas with agr. reuse','mbr with urb. reuse','mbr with no reuse']),np.array([10.]*4))
        self.assertEqual(len(r),4)
        self.assertTrue(all(x and np.isfinite(x['unit_treatment_cost_ils_m3']) and x['unit_treatment_cost_ils_m3']>0 for x in r))
    def test_final_model_precedence_and_cost_parser(self):
        from src.modules.module_3_pipe_network_design.data_generator_swmm_network_costs.network_costs_from_models_to_csv import find_best_model_file,estimate_model_cost,PIPE_PRICE_ILS_PER_M,MANHOLE_COST_ILS
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); txt='[JUNCTIONS]\nJ1 0 3\n[OUTFALLS]\nO1 0 FREE\n[CONDUITS]\nP1 J1 O1 150 0.013\n[XSECTIONS]\nP1 CIRCULAR 0.2\n'
            (p/'outlet_1.inp').write_text(txt);(p/'outlet_1_maxiter.inp').write_text(txt.replace('0.2','0.3'))
            f=find_best_model_file(p);self.assertEqual(f.name,'outlet_1_maxiter.inp')
            self.assertAlmostEqual(estimate_model_cost(f)['pipe_cost'],150*PIPE_PRICE_ILS_PER_M[.3])
            (p/'outlet_1_stabilized.inp').write_text(txt)
            f=find_best_model_file(p);self.assertEqual(f.name,'outlet_1_stabilized.inp')
            self.assertAlmostEqual(estimate_model_cost(f)['total_cost'],150*PIPE_PRICE_ILS_PER_M[.2]+3*MANHOLE_COST_ILS)

if __name__=='__main__':unittest.main()

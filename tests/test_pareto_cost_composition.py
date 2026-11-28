import os
os.environ.setdefault('MPLBACKEND','Agg')
import unittest
import tempfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
from src.utils.plotting_functions.pareto_cost_composition import *


def example():
    df=pd.DataFrame({ID:[8,2,3,4,5,6],X:[.7,.7,.8,.9,.9,.6],Y:[1.4,1.4,1.2,.8,.7,1.0],TP:[2]*6,PS:[1]*6,TOTAL:[100]*6,WW:[65]*6,SEWER:[50]*6})
    for k,v in zip(list(COSTS.values())[2:],[5,10,0,20]): df[k]=v
    return df

class Tests(unittest.TestCase):
    def test_dominance_and_ties(self):
        f=pareto_front(load_results(example()))
        self.assertEqual(set(f[ID]),{2,3,4})
        s=select_points(f,(.8,.95)); self.assertEqual(s['max_bcr'][ID],2)
        self.assertEqual(s['coverage_80'][ID],3); self.assertNotIn('coverage_95',s)
    def test_cost_identity(self):
        v,p=cost_breakdown(example().iloc[0]); self.assertAlmostEqual(sum(p),100); self.assertEqual(v[1],15)
        r=example().iloc[0].copy(); r[TOTAL]=99
        with self.assertRaises(ValueError): cost_breakdown(r)
    def test_plot_and_hook(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); table=plot_pareto_cost_composition({'Test':example()},p/'test',donut_criteria=STANDARD,figsize=(10,7),formats=('png',))
            self.assertEqual(len(table),4); self.assertTrue((p/'test.png').exists())
            # Exercise automatic hook with real CSV I/O, not the optimiser.
            csv=p/'results_total_test.csv'; example().to_csv(csv,index=False)
            write_run_output(SimpleNamespace(problem=SimpleNamespace(_results_total_file_path=str(csv))),SimpleNamespace(),'test')
            self.assertTrue((p/'pareto_cost_composition.pdf').exists())
    def test_single_point_and_no_donuts(self):
        with tempfile.TemporaryDirectory() as d:
            table=plot_pareto_cost_composition({'Test':example().iloc[:1]},Path(d)/'single',donut_criteria=(),marker_criteria=('max_bcr','compromise'),formats=('png',))
            self.assertEqual(len(table),2)
            self.assertTrue((table['Evaluation ID']==8).all())

if __name__=='__main__': unittest.main()

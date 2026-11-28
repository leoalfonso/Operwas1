import os
os.environ.setdefault('MPLBACKEND','Agg')
import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from src.utils.plotting_functions.pareto_cost_composition import ID,X,Y,TP,PS,TOTAL,WW,SEWER,COSTS
from src.utils.plotting_functions.pareto_layouts import *

class LayoutTests(unittest.TestCase):
    def test_decoding(self):
        self.assertEqual(decode_decision('no_pumping',[0,1,1],3)['TP'],[1,2])
        self.assertEqual(decode_decision('no_pumping_n_wwtps',[2,1,1],3)['TP'],[1,2])
        self.assertEqual(decode_decision('genetic_pumping',[1,2,-1],3)['pumping'],[(0,1),(1,2)])
        with self.assertRaises(ValueError):decode_decision('genetic_pumping',[1,0,-1],3)
    def test_noncontiguous_evaluation_ids_and_subset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);c=p/'c.csv'
            pd.DataFrame({'id':[0,1,2],'X':[0,100,200],'Y':[0,200,0],'connects_to':[None,None,None]}).to_csv(c,index=False)
            runs={}
            for label,mode,vals,tps,pss in [('A','no_pumping',[0,1,1],2,0),('F','no_pumping_n_wwtps',[1,2],2,0),('B','genetic_pumping',[1,2,-1],1,2)]:
                f=p/label;f.mkdir();runs[label]=(f,mode)
                data={ID:[2,8,15],X:[.6,.8,.9],Y:[1.4,1.2,.7],TP:[tps]*3,PS:[pss]*3,TOTAL:[100]*3,WW:[65]*3,SEWER:[50]*3,DD:[.5]*3}
                for col,v in zip(list(COSTS.values())[2:],[5,10,0,20]):data[col]=[v]*3
                pd.DataFrame(data).to_csv(f/'results_total_fixture.csv',index=False)
                pd.DataFrame([[15,*vals],[2,*vals],[8,*vals]],columns=['idx_run']+[f'var_{i}' for i in range(len(vals))]).to_csv(f/'solutions_fixture.csv',index=False)
                self.assertEqual(selected_layout(f,mode,3)['idx_evaluation'],8)
            r=plot_selected_layouts(runs,c,p/'all',formats=('png','svg'))
            self.assertEqual(len(r),3);self.assertTrue((p/'all.svg').exists())
            self.assertEqual(r.loc[r.Scenario=='B','Pumping_edges'].iloc[0],'0>1;1>2')
            r=plot_selected_layouts({'B':runs['B']},c,p/'one',formats=('png',))
            self.assertEqual(len(r),1)
            write_run_layout(SimpleNamespace(problem=SimpleNamespace(_results_total_file_path=str(p/'B/results_total_fixture.csv'))),SimpleNamespace(OUTLETS_FILE_PATH=str(c)),'genetic_pumping')
            self.assertTrue((p/'B/pareto_layout_compromise.pdf').is_file())
if __name__=='__main__':unittest.main()

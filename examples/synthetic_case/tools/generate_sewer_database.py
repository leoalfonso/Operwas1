#!/usr/bin/env python3
"""Run ORIGINAL Operwas Module 3 four-stage pipeline in the full conda environment.

This wrapper changes file paths and synthetic economic parameters only.
The original run_pipeline, GIS, INP, SWMM sizing and cost-summary functions are
used unchanged. Requires original repo with PySWMM installed.

Use on a CLONE of the Operwas repository. Running all 129 WWTP combinations
(333 subnetworks) can be computationally expensive; resume safely from existing
INP/model files following the original pipeline's cache.
"""
import argparse,sys,shutil
from pathlib import Path

# Artificial economics; numerical *example* only, not calibrated construction prices.
SYNTHETIC_PRICE_PER_M={.2:100,.25:125,.3:150,.35:180,.4:220,.45:260,.5:300,
                       .6:380,.7:460,.8:550,.9:650,1.:760,1.2:950,1.4:1200}
SYNTHETIC_MANHOLE_COST=1500.0

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    a.add_argument('--output',type=Path,required=True,help='Separate output directory for regenerated models')
    a.add_argument('--case',type=Path,default=Path(__file__).resolve().parents[1])
    a.add_argument('--turns',type=int,nargs='+',choices=[1,2,3],default=[1,2,3])
    a.add_argument('--prepared',action='store_true',help='Use bundled prepared GIS subnetworks instead of re-extracting them')
    a.add_argument('--hydraulics',action='store_true',help='Run SWMM plus original diameter resizing')
    a.add_argument('--costs',action='store_true',help='Produce original candidate-ID cost table; requires final SWMM models')
    args=a.parse_args()
    if args.costs and not args.hydraulics:
        a.error('--costs requires --hydraulics')
    mod=args.repo.resolve()/'src/modules/module_3_pipe_network_design/data_generator_swmm_network_costs'
    sys.path.insert(0,str(args.repo.resolve()))
    sys.path.insert(0,str(mod))
    import run_pipeline as p
    import network_costs_from_models_to_csv as pricing
    case=args.case.resolve();root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    if args.prepared:
        prepared=case/'generated_databases/module_3/output/subnetworks'
        for folder in sorted(prepared.glob('combination_*')):
            if len(folder.name.removeprefix('combination_').split('_')) in args.turns:
                shutil.copytree(folder,root/folder.name)
    mapping=case/'inputs/outlet_to_candidate_id_mapping.csv'
    shutil.copy2(mapping,root/'outlet_to_candidate_id_mapping.csv')
    p.NETWORK_PATH=case/'inputs/river_network.shp'
    p.WWTP_PATH=case/'inputs/candidates.shp'
    p.CANDIDATES_DBF=case/'inputs/candidates.dbf'
    p.DEM_PATH=case/'inputs/DEM_filled.tif'
    p.GRID_PATH=case/'inputs/grid_data.shp'
    p.OUTPUT_ROOT=root
    p.MAPPING_CSV=root/'outlet_to_candidate_id_mapping.csv'
    p.COST_SUMMARY_CSV=root/'sewer_network_cost_summary.csv'
    p.OUTLET_TO_CANDIDATE_MAPPING_CSV=p.MAPPING_CSV
    p.COST_SUMMARY_WITH_CANDIDATE_IDS_CSV=root/'sewer_network_cost_summary_with_candidate_ids.csv'
    p.RESUME_FROM_COMBINATION=None
    p.SEARCH_RADIUS_M=200.0
    p.ANNUAL_GROWTH_RATE=0.005
    p.DESIGN_YEARS=20
    p.WASTEWATER_LPCD=100.0
    p.ALLOW_MULTIPLE_ASSIGNMENT=False
    p.MAX_RESIZE_ITERATIONS=20
    pricing.PIPE_PRICE_ILS_PER_M=SYNTHETIC_PRICE_PER_M
    pricing.MANHOLE_COST_ILS=SYNTHETIC_MANHOLE_COST
    for turn in ([None] if args.prepared else args.turns):
        p.TURN=turn or 1
        p.RUN_STEP_1=not args.prepared; p.RUN_STEP_2=True
        p.RUN_STEP_3=args.hydraulics
        p.RUN_STEP_4=False
        print('Generating sewer models; combination size:',turn or 'all selected',flush=True)
        p.run_pipeline()
    if args.costs:
        p.RUN_STEP_1=False;p.RUN_STEP_2=False;p.RUN_STEP_3=False;p.RUN_STEP_4=True
        p.run_pipeline()
        print('Cost summary:',p.COST_SUMMARY_WITH_CANDIDATE_IDS_CSV)

if __name__=='__main__':main()

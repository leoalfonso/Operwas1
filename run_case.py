"""Run or structurally preflight one synthetic Operwas scenario in an isolated process."""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, random
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import networkx as nx
from src.modules import config

SCENARIOS={a+str(i):(a=='B',i>=1,i==2) for a in 'AB' for i in range(3)}


def check_case(root, refined):
    p=Path(config.INPUTS_DIR);m=Path(config.EXP_RESULTS_BASE_DIR_PATH)
    required=[p/'operwas_user_input_synthetic.xlsx',p/'wwtp_locations_many.csv',p/'tt_knowledge_base/TT_module_knowledgebase.json',m/'subcatchments/subcatchment_all.csv']
    required += [m/'pumping'/f'{s}.npy' for s in ('pumping_height','pumping_length_pump','pumping_length_grav')]
    missing=[str(x) for x in required if not x.is_file()]
    if missing:raise FileNotFoundError('Missing case files: '+', '.join(missing))
    loc=pd.read_csv(p/'wwtp_locations_many.csv');n=len(loc)
    if n<1 or not {'id','X','Y','connects_to'}<=set(loc):raise ValueError('Invalid candidate CSV')
    if not np.array_equal(loc.id.to_numpy(),np.arange(n)):raise ValueError('Candidate IDs must be 0..N-1 in CSV order')
    from src.inputs import path_user_inputs
    if Path(path_user_inputs).resolve() != (p/'operwas_user_input_synthetic.xlsx').resolve():
        raise ValueError('Workbook path does not match configured case inputs')
    if not np.isfinite(loc[['X','Y']].to_numpy(float)).all():raise ValueError('Nonfinite coordinate')
    conn=pd.to_numeric(loc.connects_to,errors='raise').dropna().to_numpy()
    if (conn%1!=0).any() or (conn<0).any() or (conn>=n).any():raise ValueError('Bad gravity destinations')
    g=nx.DiGraph();g.add_nodes_from(range(n));g.add_edges_from((int(r.id),int(r.connects_to)) for r in loc.itertuples() if pd.notna(r.connects_to))
    if not nx.is_directed_acyclic_graph(g):raise ValueError('Gravity topology contains cycle')
    sc=pd.read_csv(m/'subcatchments/subcatchment_all.csv')
    if not np.array_equal(sc.idx_node.to_numpy(),np.arange(n)):raise ValueError('Subcatchment ID/order mismatch')
    requiredcols=['coordinates','network_length','land_cost','idx_town','population_served']+[f'population_served__town_{i}' for i in range(4)]
    if not set(requiredcols)<=set(sc):raise ValueError('Missing subcatchment fields; baseline GIS generator uses 4 towns')
    town=sc[[f'population_served__town_{i}' for i in range(4)]].to_numpy(float)
    if not np.isfinite(town).all() or (town<0).any() or not np.allclose(town.sum(1),sc.population_served):raise ValueError('Invalid subcatchment population accounting')
    if not np.isfinite(sc[['network_length','land_cost','idx_town']].to_numpy(float)).all():raise ValueError('Invalid subcatchment attributes')
    if (sc.idx_town<0).any() or (sc.idx_town>=4).any() or (sc.idx_town%1!=0).any():raise ValueError('Invalid town IDs')
    for sub,prefix,cols in [('area_per_reuse','area_per_reuse',['area__agricultural','area__urban']),('reuse_network_length','reuse_network_length',['reuse_network_length']),('population_per_town','population_per_town',[f'population__town_{i}' for i in range(4)])]:
        for i in range(n):
            files=list((m/sub).glob(f'{prefix}__outlet_{i:03}.csv'))
            if len(files)!=1:raise FileNotFoundError(f'{sub}, candidate {i}')
            df=pd.read_csv(files[0]); required_cols=['radius']+cols
            if not set(required_cols)<=set(df):raise ValueError(f'{files[0]} missing required columns')
            a=df[required_cols].to_numpy(float)
            if len(a)<2 or not np.isfinite(a).all() or (a<0).any() or not np.all(np.diff(a[:,0])>0):raise ValueError(f'Bad radius curve: {files[0]}')
    for pth in required[-3:]:
        a=np.load(pth,allow_pickle=False)
        if a.shape!=(n,n) or not np.isfinite(a).all() or (a<0).any():raise ValueError(f'Invalid matrix {pth}; expected {n} x {n}')
    if refined:
        from src.modules.module_3_pipe_network_design.sewer_cost_lookup import SewerCostLookup
        pth=Path(config.SEWER_NETWORK_COST_SUMMARY_CSV_PATH)
        if not pth.is_file():
            raise FileNotFoundError(f'Module 3 synthetic hydraulic lookup missing: {pth}. Supply or regenerate the 129-combination cost database using PySWMM.')
        df=pd.read_csv(pth); idcols=[c for c in df if c.startswith('ID_outlet')]; combos=set()
        for _,r in df.iterrows():
            ids=tuple(sorted(int(r[c]) for c in idcols if pd.notna(r[c])))
            if not ids or len(ids)>3 or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=n or ids in combos:raise ValueError('Invalid/duplicate refined sewer combination: '+str(ids))
            c=f'cost_ww_network_{len(ids)}_outlets'
            if c not in r or not np.isfinite(r[c]) or r[c]<0:raise ValueError(f'Invalid cost for {ids}')
            combos.add(ids)
        expected={x for k in range(1,min(3,n)+1) for x in itertools.combinations(range(n),k)}
        if combos!=expected:raise ValueError(f'Refined DB missing {len(expected-combos)} combinations; regenerate before proceeding')
        model=SewerCostLookup.from_csv(pth)
        if len(model.singles)!=n:raise ValueError('Invalid lookup singles')
    print(f'Case structural checks passed: {n} candidates. This does not certify hydraulic validity.')
    return n


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario',choices=SCENARIOS,required=True)
    p.add_argument('--output',type=Path,required=True,help='New scenario-specific directory')
    p.add_argument('--population',type=int,default=10);p.add_argument('--generations',type=int,default=10)
    p.add_argument('--seed',type=int,default=20261120)
    p.add_argument('--onsite-json',type=Path,required=True,help='Explicit runtime onsite overrides; use examples/synthetic_case/config/onsite.json')
    p.add_argument('--sewer-db',type=Path,help='Case-local refined cost CSV; default uses config path')
    p.add_argument('--fixed-tps',type=int,help='Optional alternative planning mode for A scenarios only (not the published A experiments)')
    p.add_argument('--run',action='store_true',help='Without this option, only structural preflight runs')
    a=p.parse_args(); root=Path(config.ROOT_DIR)
    pump,m3,m4=SCENARIOS[a.scenario]
    if a.fixed_tps is not None and (pump or a.fixed_tps<1):p.error('Fixed TP mode requires A scenario and positive count')
    if a.population<10 or a.generations<1:p.error('Population >=10, generations >=1')
    config.USE_SEWER_NETWORK_COST_REFINEMENT=m3;config.USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT=m4
    config.SEWER_NETWORK_COST_LOOKUP_MODE='option3';config.SEWER_NETWORK_COST_LOOKUP_PREFER_EXACT=True;config.SEWER_NETWORK_COST_LOOKUP_FALLBACK_TO_APPROXIMATE=False
    if a.sewer_db:
        config.SEWER_NETWORK_COST_SUMMARY_CSV_PATH=str(a.sewer_db.resolve())
    else:
        config.SEWER_NETWORK_COST_SUMMARY_CSV_PATH=str((root/'examples/synthetic_case/generated_databases/module_3/output/subnetworks/sewer_network_cost_summary_with_candidate_ids.csv').resolve())
    config.PUMPING_COST_MODEL='intermittent_v2';config.PUMPING_ZERO_PRESSURE_POLICY='reject'
    for k,v in {'PUMPING_V2_STATION_CAPEX_FACTOR':1.,'PUMPING_V2_PRESSURE_PIPE_CAPEX_FACTOR':1.,'PUMPING_V2_GRAVITY_PIPE_CAPEX_FACTOR':1.,'PUMPING_V2_MAINTENANCE_RATE_STATION_CAPEX':.05,'PUMPING_V2_REPLACEMENT_FRACTION_STATION_CAPEX':.30,'PUMPING_V2_REPLACEMENT_YEAR':10}.items():setattr(config,k,v)
    config.OPT_POPULATION_SIZE=a.population;config.OPT_NUM_GENERATIONS=a.generations
    config.RUN_RESULTS_STORE_RESULTS_SOLUTIONS_INTERVAL=1;config.RUN_RESULTS_STORE_RESULTS_TOTAL_INTERVAL=1;config.RUN_RESULTS_STORE_RESULTS_NODES_INTERVAL=1;config.RUN_RESULTS_STORE_RESULTS_NODES_SUMMARY_INTERVAL=None
    config.RUN_RESULTS_DIR=str(a.output.resolve());config.PATH_RUN_RESULTS_FOLDER=config.RUN_RESULTS_DIR;config.RUN_RESULTS_ARCHIVE_DIR=str(a.output.resolve()/'archive')
    config.DECISION_SUPPORT_SCENARIO_LABEL=a.scenario
    # Export decision-support plots.
    config.PLOT_PARETO_COST_COMPOSITION=True
    config.PLOT_PARETO_LAYOUTS=True
    config.PARETO_COST_XLIM=None
    config.PARETO_COST_YLIM=None
    config.PARETO_LAYOUT_POPULATION_BACKGROUND=str((root/'examples/synthetic_case/inputs/population.tif').resolve())
    n=check_case(root,m3)
    overrides=json.loads(a.onsite_json.read_text());allowed={'onsite_construct_cost_ils_unit','onsite_empty_cost_ils','onsite_empty_freq_year','onsite_people_per_unit','inhabit_per_household_onsite','fee_connection_onsite_hh','onsite_daily_water_m3_person','onsite_tariff_ils_m3'}
    if not {'onsite_construct_cost_ils_unit','onsite_empty_cost_ils'}<=set(overrides) or not set(overrides)<=allowed or any(not isinstance(v,(int,float)) or not np.isfinite(v) or v<0 for v in overrides.values()):raise ValueError('Invalid onsite override JSON')
    if a.fixed_tps is not None and a.fixed_tps>n:p.error('Fixed TP count exceeds candidate count')
    if not a.run:return
    if a.output.exists():p.error('Output directory already exists; choose a fresh path')
    # Important: user_inputs and planning modules import the case data eagerly.
    import src.user_inputs as usin
    if usin.num_locations!=4:raise ValueError('Baseline M1 assumes four town categories; use 4 with zero-pop unused categories or implement/test generalisation separately')
    for k,v in overrides.items():setattr(usin,k,v)
    if usin.total_population<=0:raise ValueError('Invalid total population')
    # Validate relevant per-town vectors before importing the economic module.
    for k in ['water_consumption','losses_distribution','losses_transmission','collection_efficiency','fee_sanitary','tariff','tariff_reclaimed','portion_s1','portion_s2','portion_s3','c_prod_s1','c_prod_s2','c_prod_s3','c_tran_s1','c_tran_s2','c_tran_s3','c_tran_adm','c_dist_staff','c_dist_energy','c_dist_adm','c_source_substitute']:
        a0=np.asarray(getattr(usin,k),float)
        if a0.shape!=(4,) or not np.isfinite(a0).all():raise ValueError(f'{k} needs four finite town values')
    if a.fixed_tps is not None:
        config.NUM_WWTPS=a.fixed_tps;mode='no_pumping_n_wwtps'
        from src.planning_options.no_pumping_n_wwtps import run_operwa_fast_n as run
    elif pump:
        mode='genetic_pumping'
        from src.planning_options.genetic_pumping import run_operwa_fast_genetic_pumping as run
    else:
        mode='no_pumping'
        from src.planning_options.no_pumping import run_operwa_fast as run
    if config.USE_TREATMENT_TRAINS_FOR_COST_REFINEMENT!=m4:raise RuntimeError('Module 4 import silently disabled refinement')
    random.seed(a.seed);np.random.seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=False)
    fingerprint={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'src').rglob('*.py')}
    # Hash actual case inputs and generated databases; never package their contents automatically.
    for rel in ['examples/synthetic_case/inputs','examples/synthetic_case/generated_databases/module_1']:
        for f in (root/rel).rglob('*'):
            if f.is_file():fingerprint[str(f.relative_to(root))]=hashlib.sha256(f.read_bytes()).hexdigest()
    if m3:fingerprint['effective_sewer_db']=hashlib.sha256(Path(config.SEWER_NETWORK_COST_SUMMARY_CSV_PATH).read_bytes()).hexdigest()
    effective={k:v for k,v in vars(config).items() if k.isupper() and isinstance(v,(str,bool,int,float,type(None),tuple,list))}
    record=dict(scenario=a.scenario,mode=mode,seed=a.seed,planned_evaluations=a.population*a.generations,settings=effective,onsite_overrides=overrides,sha256=fingerprint,status='STARTED')
    manifest=a.output/'case_manifest.json';manifest.write_text(json.dumps(record,indent=2)+'\n')
    run(n_generations=a.generations,population_size=a.population)
    # A returned optimiser is not proof of correct results. Require subsequent audit.
    record['status']='RETURNED_NEEDS_OUTPUT_AUDIT';manifest.write_text(json.dumps(record,indent=2)+'\n')
    print('Optimiser returned. Inspect result CSVs and validate before claiming PASS.')

if __name__=='__main__':main()

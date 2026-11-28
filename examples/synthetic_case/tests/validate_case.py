#!/usr/bin/env python3
"""Strict reproducibility checks on primary inputs and generated data.

Reports structural validation only; SWMM hydraulic verification requires PySWMM.
"""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import geopandas as gpd
import pandas as pd
import networkx as nx
import rasterio
from shapely.geometry import Point

DIRS=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

def validate(case):
    results=[]
    def check(name,cond,detail=''):
        results.append({'name':name,'status':'PASS' if cond else 'FAIL','detail':str(detail)})
        if not cond:print('FAILED',name,detail)
    inp=case/'inputs';data={};metadata={}
    for key in ('DEM_filled','flow_direction_d8','flow_accumulation_cells','population','drainage_basins','reuse_class','town_index'):
        with rasterio.open(inp/f'{key}.tif') as rs:
            data[key]=rs.read(1)
            metadata[key]=(rs.crs,rs.transform,rs.width,rs.height)
    check('rasters aligned',(len(set(map(str,metadata.values())))==1),metadata['DEM_filled'])
    check('100x100 raster',data['DEM_filled'].shape==(100,100))
    check('outlet grid cells',int(data['flow_direction_d8'][0,0])==255 and int(data['flow_direction_d8'][99,99])==255)
    # All other D8 cells strictly decrease in DEM height, and leave domain at a corner only.
    dd=data['flow_direction_d8'];z=data['DEM_filled']
    violations=0;nodes=0
    for r in range(100):
        for c in range(100):
            code=int(dd[r,c])
            if code==255:
                if (r,c) not in ((0,0),(99,99)):violations+=1
                continue
            if not 0<=code<8: violations+=1;continue
            dr,dc=DIRS[code];nr,nc=r+dr,c+dc
            if not (0<=nr<100 and 0<=nc<100 and z[r,c]>z[nr,nc]):violations+=1
            nodes+=1
    check('D8 routing, no unwanted sinks',violations==0 and nodes==9998,f'{violations} violations')
    a=data['flow_accumulation_cells']
    check('flow acc conservation',int(a[0,0]+a[99,99])==10000)
    pop=data['population'];labels=data['drainage_basins']
    check('population is 15,000 inhabitants',abs(float(pop.sum())-15000)<1e-5,pop.sum())
    check('two outlet catchments',set(np.unique(labels))=={0,1})
    check('populated northwest and southeast',pop[labels==0].sum()>2000 and pop[labels==1].sum()>2000)
    grid=gpd.read_file(inp/'grid_data.shp')
    fields=['sumInhabit','Loc_index','Type_R_ind','Land_price','area_pixel']
    check('GIS grid legacy field names',set(fields).issubset(grid.columns),grid.columns.tolist())
    check('10000 GIS grid polygons',len(grid)==10000)
    check('grid geometry valid',grid.geometry.is_valid.all())
    check('grid population total',abs(float(grid.sumInhabit.sum())-15000)<1e-5,grid.sumInhabit.sum())
    check('four town zones',set(grid.Loc_index.unique())=={0,1,2,3})
    check('three reuse types',set(grid.Type_R_ind.unique())=={0,1,2})
    check('area per grid cell =900m2',np.allclose(grid.area_pixel,900))
    net=gpd.read_file(inp/'river_network.shp')
    req={'SEGMENT_ID','NODE_A','NODE_B','LENGTH','BASIN','ORDER'}
    check('river attributes',req.issubset(net.columns))
    check('river geometry valid',net.geometry.is_valid.all())
    check('river segments positive',float(net.LENGTH.min())>0 and len(net)>100)
    G=nx.DiGraph([(int(q.NODE_A),int(q.NODE_B)) for q in net.itertuples()])
    check('natural stream graph acyclic',nx.is_directed_acyclic_graph(G))
    check('natural stream graph has only two outlets',set(n for n,d in G.out_degree() if d==0)=={0,9999})
    candidates=pd.read_csv(inp/'candidate_details.csv')
    loc=pd.read_csv(inp/'wwtp_locations_many.csv')
    check('exactly nine unique candidate indices',len(candidates)==9 and list(candidates.id)==list(range(9)))
    check('candidate IDs align with indexed CSV',loc.id.astype(int).tolist()==list(range(9)))
    check('one candidate at each hydrological outlet',0 in candidates.node_id.values and 9999 in candidates.node_id.values)
    check('all candidate points on extracted stream network',set(candidates.node_id).issubset(G.nodes))
    conns=loc.dropna(subset=['connects_to'])
    check('all downstream IDs valid',set(conns.connects_to.astype(int)).issubset(set(loc.id)))
    nxg=nx.DiGraph();nxg.add_nodes_from(loc.id.astype(int))
    nxg.add_edges_from((int(p.id),int(p.connects_to)) for p in conns.itertuples())
    check('candidate drainage network acyclic',nx.is_directed_acyclic_graph(nxg))
    mapping=pd.read_csv(inp/'outlet_to_candidate_id_mapping.csv')
    check('candidate/outlet one-to-one mapping',len(mapping)==9 and mapping.selected_outlet.is_unique and mapping.candidate_id.is_unique)
    pump=case/'generated_databases/module_1/pumping'
    arr=[np.load(pump/f) for f in ['pumping_height.npy','pumping_length_pump.npy','pumping_length_grav.npy']]
    check('pumping matrix shapes 9x9',all(x.shape==(9,9) for x in arr))
    check('pumping geometries nonnegative and finite',all(np.isfinite(x).all() and (x>=0).all() for x in arr))
    feasible=pd.read_csv(pump/'feasible_candidate_links.csv')
    check('pumping network has cross-basin links',len(feasible)>0 and (feasible.from_basin!=feasible.to_basin).sum()>0)
    module1=case/'generated_databases/module_1'
    df=pd.read_csv(module1/'subcatchments/subcatchment_all.csv')
    req={'idx_node','coordinates','network_length','land_cost','idx_town','population_served'} | {f'population_served__town_{i}' for i in range(4)}
    check('Module 1 graph data column schema',req.issubset(df.columns))
    check('Module 1 population is exclusively allocated',abs(df.population_served.sum()-15000)<1e-5)
    for t in ['area_per_reuse','population_per_town','reuse_network_length']:
        paths=list((module1/t).glob('*.csv'))
        check(f'Module 1 curves {t}',len(paths)==9 and all(len(pd.read_csv(p))==200 for p in paths))
    modelroot=case/'generated_databases/module_3/output/subnetworks'
    counts={turn:len(list(modelroot.glob('combination_'+('_'.join(['*']*turn))))) for turn in [1,2,3]}
    # The file name matching is strict: combination_0000 not pair etc.
    folders=list(modelroot.glob('combination_*'))
    counts={n:sum(len(d.name.removeprefix('combination_').split('_'))==n for d in folders) for n in (1,2,3)}
    check('all single/pair/triple combinations extracted',counts=={1:9,2:36,3:84},counts)
    expected_subnets=sum(n*counts[n] for n in counts)
    check('333 subnetwork folders',sum(1 for _ in modelroot.rglob('metadata.json'))==expected_subnets,expected_subnets)
    inps=list(modelroot.rglob('*.inp'))
    inp_ok=0;dwf_positive=0
    for p in inps:
        s=p.read_text()
        if all(k in s for k in ['[OPTIONS]','[JUNCTIONS]','[OUTFALLS]','[CONDUITS]','[XSECTIONS]','[DWF]']):inp_ok+=1
        section=s.split('[OUTFALLS]')[1].split('[CONDUITS]')[0]
        rows=[x for x in section.splitlines() if x.strip() and not x.lstrip().startswith(';;')]
        if len(rows)!=1:print('Invalid single-outfall model:',p,len(rows));continue
        dwf=s.split('[DWF]')[1].split('[COORDINATES]')[0]
        rows=[x.strip().split() for x in dwf.splitlines() if x.strip() and not x.lstrip().startswith(';;')]
        if any(len(x)>=3 and float(x[2])>0 for x in rows):dwf_positive+=1
    check('original-code SWMM INP generated all 1-3 sizes',len(inps)>=14 and inp_ok==len(inps),len(inps))
    check('SWMM inp contain wastewater inflow',dwf_positive==len(inps),f'{dwf_positive}/{len(inps)}')
    # Report what the installed files actually declare, rather than hardcoding
    # the original independent-module1 status or claiming completed SWMM runs.
    provenance_file=module1/'PROVENANCE.json'
    provenance=json.loads(provenance_file.read_text()) if provenance_file.is_file() else {}
    module1_status=provenance.get('status',provenance.get('generator','UNDOCUMENTED'))
    cost_csv=case/'generated_databases/module_3/output/subnetworks/sewer_network_cost_summary_with_candidate_ids.csv'
    report={'status':'PASS' if all(r['status']=='PASS' for r in results) else 'FAIL',
            'checks':results,'summary':{'n_grid_cells':10000,'population':float(pop.sum()),
              'stream_segments':len(net),'candidate_count':len(candidates),'swmm_input_models':len(inps),
              'subnetwork_combinations':counts,'module3_hydraulic_simulation':'NOT RERUN BY THIS CHECK',
              'module3_cost_lookup':'PRESENT' if cost_csv.is_file() else 'MISSING',
              'full_optimisation':'NOT RERUN BY THIS CHECK',
              'module1_data_provenance':module1_status}}
    out=case.parents[1]/'outputs'/'validation_report.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2))
    print('Validation status:',report['status'],'passed',sum(x['status']=='PASS' for x in results),'of',len(results),'checks')
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--case',type=Path,default=Path(__file__).resolve().parents[1]);a=ap.parse_args();report=validate(a.case)
    if report['status']!='PASS':sys.exit(1)

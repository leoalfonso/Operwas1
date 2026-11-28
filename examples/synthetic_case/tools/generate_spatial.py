#!/usr/bin/env python3
"""Reproducible synthetic Operwas GIS inputs. No original case-study geography.

Generates a 100x100 DEM with two hydrological corner outlets, calculates D8
flow routing from the elevation surface, extracts drainage lines, constructs
nine candidate points, and builds the legacy Operwas grid shapefile.

Depends on numpy, scipy, geopandas, rasterio, shapely, pandas, networkx.
All numbers are deliberately synthetic, configurable and not site-calibrated.
"""
from __future__ import annotations
import argparse
import csv
import json
import heapq
import math
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, LineString, box
from scipy.ndimage import gaussian_filter, distance_transform_edt
import networkx as nx

N=100; CELL=30.0; SEED=20261121
CRS="EPSG:32636" # Legacy GIS code hardcodes zone 36N; coords are abstract, not real sites
WEST=500000.0; NORTH=2503000.0
DIRS=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
OUTLETS=((0,0),(N-1,N-1))
TARGETS=[(0,0,'NW','NW catchment outlet'),(23,20,'NW','NW settlement'),
         (30,48,'SE','West-central'),(14,62,'SE','Northern'),
         (43,77,'SE','Eastern'),(57,35,'SE','Southwest-central'),
         (62,64,'SE','Central'),(99,99,'SE','SE catchment outlet'),
         (76,20,'SE','Southwestern')]


def coord(r,c):
    return WEST+(c+0.5)*CELL,NORTH-(r+0.5)*CELL

def priority_fill(raw):
    """Priority flood with only NW and SE corners allowed to discharge.

    Enforces strictly decreasing height to at least one adjacent already
    visited cell, including on closed raster boundaries.
    """
    filled=np.array(raw,dtype=np.float64,copy=True)
    seen=np.zeros(raw.shape,dtype=bool)
    pq=[]
    for r,c in OUTLETS:
        seen[r,c]=True
        heapq.heappush(pq,(float(filled[r,c]),r,c))
    while pq:
        h,r,c=heapq.heappop(pq)
        for dr,dc in DIRS:
            nr,nc=r+dr,c+dc
            if not (0<=nr<N and 0<=nc<N) or seen[nr,nc]:
                continue
            seen[nr,nc]=True
            val=max(float(raw[nr,nc]),h+0.002)
            filled[nr,nc]=val
            heapq.heappush(pq,(val,nr,nc))
    return filled


def d8(filled):
    """Steepest downhill D8 routing; outlets are only explicit sinks."""
    downstream=np.full((N,N),-1,dtype=np.int32)
    d8codes=np.full((N,N),255,dtype=np.uint8)
    for r in range(N):
        for c in range(N):
            if (r,c) in OUTLETS: continue
            best_score=-float('inf'); best=None
            for code,(dr,dc) in enumerate(DIRS):
                nr,nc=r+dr,c+dc
                if not (0<=nr<N and 0<=nc<N):continue
                drop=filled[r,c]-filled[nr,nc]
                if drop<=0: continue
                slope=drop/(CELL*math.hypot(dr,dc))
                if slope>best_score:
                    best_score=slope;best=(code,nr,nc)
            if best is None: raise ValueError(f'Unresolved pit: {(r,c)}: {filled[r,c]}')
            code,nr,nc=best
            d8codes[r,c]=code
            downstream[r,c]=nr*N+nc
    return downstream,d8codes


def accumulated(downstream,filled):
    flat=downstream.reshape(-1)
    acc=np.ones(N*N,dtype=np.int32)
    for i in np.argsort(filled.ravel())[::-1]:
        j=flat[i]
        if j>=0: acc[j]+=acc[i]
    return acc.reshape(N,N)


def outlet_labels(downstream):
    d=downstream.reshape(-1)
    labels=np.full(N*N,-1,dtype=np.int16)
    labels[0]=0;labels[-1]=1
    for i in range(N*N):
        if labels[i]>=0: continue
        path=[];j=i
        while labels[j]<0:
            path.append(j)
            j=int(d[j]);assert j>=0 and len(path)<N*N,('cycle',i)
        for k in path:labels[k]=labels[j]
    return labels.reshape(N,N)


def ellipse(y,x,cy,cx,sy,sx):
    return np.exp(-0.5*(((y-cy)/sy)**2+((x-cx)/sx)**2))


def make_inputs(out:Path, stream_threshold:int=38):
    inp=out/'inputs'; inp.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    rr,cc=np.mgrid[0:N,0:N]
    dnw=np.hypot(rr,cc)*CELL
    dse=np.hypot(99-rr,99-cc)*CELL
    znw=140+0.019*dnw
    zse=99+0.028*dse
    # Small continuous synthetic terrain undulations; not random sinks after filling.
    bumps=gaussian_filter(rng.normal(size=(N,N)),sigma=7)
    bumps=2.6*bumps/max(np.std(bumps),1e-9)
    wave=0.8*np.sin(rr/11+cc/19)+0.7*np.sin(cc/12-rr/16)
    # Natural valley corridors are a generative terrain parameter, not a
    # prescribed SWMM/sewer network. The river lines are derived only *after*
    # D8 flow routing of the DEM. Curves generally follow decreasing basin
    # elevation towards the two outlets.
    trunks=[
      [(40,18),(26,13),(15,8),(0,0)],
      [(12,41),(12,22),(8,8),(0,0)],
      [(5,60),(25,65),(45,70),(68,78),(85,90),(99,99)],
      [(15,91),(36,90),(55,86),(68,78)],
      [(61,12),(72,29),(81,55),(85,90)],
      [(33,50),(51,64),(68,78)],
    ]
    seeds=np.zeros((N,N),dtype=bool)
    for path in trunks:
        for (r1,c1),(r2,c2) in zip(path[:-1],path[1:]):
            for t in np.linspace(0,1,round(max(abs(r2-r1),abs(c2-c1))*6)+1):
                r=int(round(r1+t*(r2-r1)));c=int(round(c1+t*(c2-c1)))
                seeds[r,c]=True
    valley_dist=distance_transform_edt(~seeds)
    valley_incision=8.5*np.exp(-0.5*(valley_dist/3.4)**2)
    raw=np.minimum(znw,zse)+bumps+wave-valley_incision
    filled=priority_fill(raw)
    downstream,d8codes=d8(filled)
    acc=accumulated(downstream,filled)
    labels=outlet_labels(downstream)
    if np.any(np.diff(np.sort(filled.ravel()))<-1e-10): raise ValueError('sort')
    assert int(acc[0,0]+acc[-1,-1])==N*N
    assert int(labels[0,0])==0 and int(labels[-1,-1])==1
    stream=acc>=stream_threshold
    assert all(stream[r,c] for r,c in OUTLETS)
    # The stream grid includes one final cell at each corner, with incoming links.
    net=[]
    for r,c in np.argwhere(stream):
        to=downstream[r,c]
        if to<0:continue
        nr,nc=divmod(int(to),N)
        if not stream[nr,nc]:
            raise ValueError('Stream routing disconnected')
        x1,y1=coord(int(r),int(c)); x2,y2=coord(nr,nc)
        net.append({'SEGMENT_ID':int(r*N+c),'NODE_A':int(r*N+c),'NODE_B':int(to),
                    'LENGTH':float(math.hypot(x2-x1,y2-y1)), 'BASIN':int(labels[r,c]),
                    'ORDER':1,'geometry':LineString([(x1,y1),(x2,y2)])})
    network=gpd.GeoDataFrame(net,geometry='geometry',crs=CRS)
    # Ensure the network is a directed acyclic forest with only two sinks.
    graph=nx.DiGraph([(int(row.NODE_A),int(row.NODE_B)) for row in network.itertuples()])
    assert nx.is_directed_acyclic_graph(graph)
    assert set(n for n,deg in graph.out_degree() if deg==0)=={0,N*N-1}, set(n for n,deg in graph.out_degree() if deg==0)
    network.to_file(inp/'river_network.shp',index=False)
    # Choose nine candidate network nodes near schematic locations, preserving basins.
    candidates=[]; selected=[]
    allowed=np.argwhere(stream & (acc>=max(60,stream_threshold+10)))
    for idx,(r0,c0,basin,description) in enumerate(TARGETS):
        desired=0 if basin=='NW' else 1
        opts=[]
        for r,c in allowed:
            r=int(r);c=int(c); node=r*N+c
            if labels[r,c]!=desired or node in selected: continue
            # candidates spaced >= ~120 m to avoid coincident/near-identical snap locations
            if any(math.hypot(r-pr,c-pc)<4.0 for pr,pc in [(p['row'],p['col']) for p in candidates]):continue
            d=math.hypot(r-r0,c-c0)
            opts.append((d,r,c))
        if not opts:raise RuntimeError('Insufficient stream nodes for candidates')
        d,r,c=min(opts)
        selected.append(r*N+c)
        x,y=coord(r,c)
        candidates.append({'id':idx,'row':r,'col':c,'x':x,'y':y,'basin':basin,
                           'node_id':r*N+c,'snapping_m':round(d*CELL,3),
                           'description':description,'elevation_m':round(float(filled[r,c]),3),
                           'upstream_cells':int(acc[r,c])})
    assert len(set(selected))==len(TARGETS)
    gpd.GeoDataFrame([{'id':p['id'],'node_id':p['node_id'], 'basin':p['basin'],
                         'geometry':Point(p['x'],p['y'])} for p in candidates],
                       geometry='geometry',crs=CRS).to_file(inp/'candidates.shp',index=False)
    # Preserve Operwas graph semantics: a blank destination means no downstream
    # candidate; -1 would create a phantom graph node in graph_and_check.py.
    chosen_nodes={p['node_id']:p['id'] for p in candidates}
    for candidate in candidates:
        current=candidate['node_id']
        downstream_candidate=None
        for _ in range(N*N):
            current=int(downstream.reshape(-1)[current])
            if current<0:break
            if current in chosen_nodes:
                downstream_candidate=chosen_nodes[current]
                break
        candidate['connects_to']=downstream_candidate
    pd.DataFrame([{'id':p['id'],'X':p['x'],'Y':p['y'],
                   'connects_to':p['connects_to']} for p in candidates]).to_csv(inp/'wwtp_locations_many.csv',index=False)
    pd.DataFrame([{'selected_outlet':p['node_id'],'candidate_id':p['id']} for p in candidates]).to_csv(inp/'outlet_to_candidate_id_mapping.csv',index=False)
    pd.DataFrame(candidates).to_csv(inp/'candidate_details.csv',index=False)
    # Four population zones, maintaining four legacy town_* columns.
    pops=[ellipse(rr,cc,18,18,12,14),ellipse(rr,cc,34,35,12,14),
          ellipse(rr,cc,25,76,12,11),
          0.48*ellipse(rr,cc,67,32,14,10)+0.52*ellipse(rr,cc,80,70,14,16)]
    populations_target=[5300,4300,2800,2600]
    parts=[]
    for weight,target in zip(pops,populations_target):
        weight=weight*(weight>=0.10)
        parts.append(weight/max(weight.sum(),1e-15)*target)
    part=np.stack(parts)
    pop=part.sum(axis=0)
    # Assign population to exactly one town per cell so town/pop totals are consistent.
    loc=part.argmax(axis=0).astype(np.uint8)
    pop=np.where(pop<0.04,0,pop)
    pop=pop*15000/pop.sum()
    # Eligible land for urban reuse near settled cells; agriculture in south/east patches.
    nwurban=((rr-19)/24)**2+((cc-24)/27)**2<1.0
    ne_urban=((rr-26)/16)**2+((cc-78)/15)**2<1.0
    urban=(nwurban | ne_urban) & (rr<62)
    agriculture=( ((rr>=45)&(rr<68)&(cc>=51)&(cc<97)) |
                  ((rr>=70)&(rr<99)&(cc>=58)&(cc<89)) |
                  ((rr>=76)&(rr<99)&(cc<28)) |
                  ((rr>=54)&(rr<77)&(cc>=86)&(cc<=99)) )
    agriculture &= ~urban
    reuse=np.full((N,N),2,dtype=np.uint8) # 0 ag; 1 urban; 2 no reuse
    reuse[agriculture]=0; reuse[urban]=1
    # Synthetic cost units are illustrative only; preserve legacy module labels.
    land_price=np.select([reuse==1,reuse==0],[180.,65.],default=42.)
    land_price+=4*np.sin(cc/9)*np.cos(rr/12)
    # Shapefile field names capped at 10 chars; exact names verified.
    records=[]
    for r in range(N):
        for c in range(N):
            x1=WEST+c*CELL;x2=x1+CELL;y2=NORTH-r*CELL;y1=y2-CELL
            records.append({'grid_id':r*N+c,'sumInhabit':float(pop[r,c]),
                            'Loc_index':int(loc[r,c]), 'Type_R_ind':int(reuse[r,c]),
                            'Type_Reuse':('Agriculture' if reuse[r,c]==0 else 'Urban' if reuse[r,c]==1 else 'NoReuse'),
                            'Land_price':float(land_price[r,c]),'area_pixel':CELL*CELL,
                            'Total_pop':15000.,'sumArea':CELL*CELL,
                            'geometry':box(x1,y1,x2,y2)})
    grid=gpd.GeoDataFrame(records,geometry='geometry',crs=CRS)
    grid.to_file(inp/'grid_data.shp',index=False)
    transform=from_origin(WEST,NORTH,CELL,CELL)
    rasters={
      'DEM_filled.tif':(filled.astype('float32'),'float32',-9999),
      'DEM_unfilled.tif':(raw.astype('float32'),'float32',-9999),
      'population.tif':(pop.astype('float64'),'float64',-9999),
      'land_price.tif':(land_price.astype('float32'),'float32',-9999),
      'reuse_class.tif':(reuse.astype('uint8'),'uint8',255),
      'town_index.tif':(loc.astype('uint8'),'uint8',255),
      'flow_direction_d8.tif':(d8codes,'uint8',255),
      'flow_accumulation_cells.tif':(acc,'int32',-9999),
      'drainage_basins.tif':(labels.astype('uint8'),'uint8',255),
      'stream_mask.tif':(stream.astype('uint8'),'uint8',255),
    }
    for name,(arr,dtype,nodata) in rasters.items():
        with rasterio.open(inp/name,'w',driver='GTiff',height=N,width=N,count=1,dtype=dtype,crs=CRS,
                           transform=transform,nodata=nodata,compress='deflate') as dst:dst.write(arr,1)
    basin_pop=[float(pop[labels==k].sum()) for k in [0,1]]
    outmeta={'synthetic':True,'seed':SEED,'grid_size':[N,N], 'cell_m':CELL, 'extent_m':[WEST,NORTH-3000,WEST+3000,NORTH],
       'crs':CRS, 'outlets_row_col':OUTLETS,'stream_acc_threshold_cells':stream_threshold,
       'dem_min_m':float(filled.min()),'dem_max_m':float(filled.max()),
       'nw_catchment_cells':int(np.sum(labels==0)), 'se_catchment_cells':int(np.sum(labels==1)),
       'nw_catchment_population':basin_pop[0], 'se_catchment_population':basin_pop[1],
       'total_population':float(pop.sum()),'population_by_town':[float(pop[loc==k].sum()) for k in range(4)],
       'stream_links':len(network),'candidates':candidates,
       'reuse_cell_counts':{'agricultural':int(np.sum(reuse==0)),'urban':int(np.sum(reuse==1)),'none':int(np.sum(reuse==2))}}
    with (out/'generation_summary'/'spatial_summary.json').open('w') as f:json.dump(outmeta,f,indent=2)
    print(json.dumps({k:v for k,v in outmeta.items() if k!='candidates'},indent=2))
    return outmeta

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);
    p.add_argument('--stream-threshold',type=int,default=38)
    args=p.parse_args();(args.output/'generation_summary').mkdir(exist_ok=True,parents=True)
    make_inputs(args.output,args.stream_threshold)

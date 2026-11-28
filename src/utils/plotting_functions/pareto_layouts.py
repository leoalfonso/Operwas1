"""Spatial layouts from saved decision rows by evaluation ID. Reuse the shared map renderer
and the cost-plot selector. Never rerun or modify the optimisation.
"""
from __future__ import annotations
from pathlib import Path
import math
import warnings
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .pareto_cost_composition import ID, X, Y, TP, PS, load_results, pareto_front, select_points
from . import map_renderer as maps

MODES=('no_pumping','no_pumping_n_wwtps','genetic_pumping')
DD='Centralization degree Huang'


def _one_file(folder, glob):
    found=sorted(Path(folder).glob(glob))
    if len(found)!=1: raise ValueError(f'{folder}: expected one {glob}; found {len(found)}')
    return found[0]


def candidate_data(path):
    df=pd.read_csv(path)
    required=['id','X','Y','connects_to']
    if not set(required)<=set(df.columns): raise ValueError(f'Candidate CSV requires {required}')
    if not np.array_equal(pd.to_numeric(df.id).to_numpy(),np.arange(len(df))):
        raise ValueError('Candidate IDs must be contiguous, 0-based, and in row order.')
    if len(df)<1 or not np.isfinite(df[['X','Y']].to_numpy(float)).all(): raise ValueError('Invalid candidate coordinates')
    if df.duplicated(['X','Y']).any(): raise ValueError('Coincident candidate coordinates')
    conn=pd.to_numeric(df.connects_to,errors='raise').dropna().to_numpy(float)
    if (conn%1!=0).any() or (conn<0).any() or (conn>=len(df)).any():raise ValueError('Invalid gravity destination')
    edges=[(int(r.id),int(r.connects_to)) for r in df.itertuples() if pd.notna(r.connects_to)]
    g=nx.DiGraph();g.add_nodes_from(range(len(df)));g.add_edges_from(edges)
    if not nx.is_directed_acyclic_graph(g):raise ValueError('Gravity topology contains cycle')
    return df, edges


def decode_decision(mode, vals, n):
    if mode not in MODES:raise ValueError(f'Explicit planning mode required: {MODES}')
    a=np.asarray(vals,float)
    if a.ndim!=1 or not np.isfinite(a).all() or (a%1!=0).any():raise ValueError('Invalid decision vector')
    a=a.astype(int)
    if mode=='no_pumping':
        if len(a)!=n or not np.isin(a,[0,1]).all():raise ValueError('Expected one binary flag per candidate')
        return {'TP':np.flatnonzero(a==1).tolist(),'PS':[],'pumping':[]}
    if mode=='no_pumping_n_wwtps':
        if (a<0).any() or (a>=n).any():raise ValueError('Invalid TP candidate ID')
        # Fixed-number legacy mode can propose repeated IDs. Report actual distinct sites.
        return {'TP':sorted(set(a.tolist())),'PS':[],'pumping':[]}
    if len(a)!=n or (a<-2).any() or (a>=n).any():raise ValueError('Expected -2, -1 or destination ID per candidate')
    tps=np.flatnonzero(a==-1).tolist();ps=np.flatnonzero(a>=0).tolist()
    pump=[(i,int(a[i])) for i in ps]; active=set(tps+ps)
    if any(b not in active or a0==b for a0,b in pump):raise ValueError('Invalid PS destination')
    if not nx.is_directed_acyclic_graph(nx.DiGraph(pump)):raise ValueError('Pumping cycle')
    return {'TP':tps,'PS':ps,'pumping':pump}


def selected_layout(run_dir, mode, n, criterion='compromise', coverage_thresholds=(.8,.9)):
    """Use exactly the same selector as the cost figure, joining by evaluation ID."""
    run_dir=Path(run_dir); total=_one_file(run_dir,'results_total_*.csv')
    data=load_results(total);front=pareto_front(data);choices=select_points(front,coverage_thresholds)
    if criterion not in choices:raise ValueError(f'{run_dir}: {criterion} not attained; no substitute selected')
    row=choices[criterion]; idx=int(row[ID]); sols=_one_file(run_dir,'solutions_*.csv')
    found=[]
    # Chunking avoids loading a multi-million row decision history at once.
    for chunk in pd.read_csv(sols,chunksize=20000):
        if 'idx_run' not in chunk:raise ValueError('Missing idx_run in solutions CSV')
        found.append(chunk.loc[chunk.idx_run==idx])
    matches=pd.concat(found,ignore_index=True)
    if len(matches)!=1:raise ValueError(f'{run_dir}: expected one decision for evaluation {idx}, got {len(matches)}')
    cols=[c for c in matches.columns if c.startswith('var_')]
    if cols!=[f'var_{i}' for i in range(len(cols))]:raise ValueError('Invalid decision CSV header')
    d=decode_decision(mode,matches.iloc[0][cols].to_numpy(),n)
    if (len(d['TP']),len(d['PS']))!=(int(row[TP]),int(row[PS])):raise ValueError(f'TP/PS count mismatch at {idx}')
    dd=pd.read_csv(total,usecols=[ID,DD]);dd=dd.loc[dd[ID]==idx,DD]
    d.update(idx_evaluation=idx,coverage=float(row[X]),bcr=float(row[Y]),dd=float(dd.iloc[0]))
    return d


def _background(ax, path):
    if path is None:return
    p=Path(path)
    if not p.is_file():raise FileNotFoundError(p)
    if p.suffix.lower() in ('.tif','.tiff'):
        import rasterio
        with rasterio.open(p) as ds:
            if ds.crs is None or ds.crs.is_geographic:raise ValueError('Population raster must use the candidate projected CRS')
            v=ds.read(1,masked=True);b=ds.bounds
            positive=v.compressed(); positive=positive[positive>0]
            vmax=float(np.percentile(positive,97)) if len(positive) else 1
            ax.imshow(v,extent=(b.left,b.right,b.bottom,b.top),origin='upper',cmap='Greys',alpha=.5,vmin=0,vmax=vmax,zorder=0)
    else:
        from .plotting_new_codes import _plot_population_background
        _plot_population_background(ax,str(p),'sumInhabit')


def plot_selected_layouts(runs, candidate_csv, output, *, criterion='compromise',
                          coverage_thresholds=(.8,.9), columns=3, population_background=None,
                          formats=('png','pdf'), panel_size=(3.6,6.1),
                          gravity_arrows=False):
    """runs: {label: (run_dir, explicit planning mode)}; 1+ scenarios, any subset.
    Same candidate geography per figure. All selection criteria use the cost-plot selector.
    Grey links are a natural-drainage schematic, not constructed sewers.
    The map renderer may omit physically overlapping short pumping arrows; report them.
    """
    if not runs or columns<1:raise ValueError('At least one run and positive columns required')
    if not formats or any(f not in ('png','pdf','svg') for f in formats):raise ValueError('Supported formats png/pdf/svg')
    loc,edges=candidate_data(candidate_csv);n=len(loc)
    positions={int(r.id):(float(r.X),float(r.Y)) for r in loc.itertuples()}
    decisions={label:selected_layout(folder,mode,n,criterion,coverage_thresholds) for label,(folder,mode) in runs.items()}
    cols=min(columns,len(runs));rows=math.ceil(len(runs)/cols)
    fig,axes=plt.subplots(rows,cols,squeeze=False,figsize=(cols*panel_size[0],rows*panel_size[1]+.65),dpi=140)
    fig.subplots_adjust(left=.025,right=.975,bottom=.10/rows+.035,top=.95,wspace=.10,hspace=.22)
    a=loc[['X','Y']].to_numpy();span=max(np.ptp(a,axis=0).max(),1.)
    xlim=(a[:,0].min()-.08*span,a[:,0].max()+.08*span);ylim=(a[:,1].min()-.08*span,a[:,1].max()+.08*span)
    records=[]
    try:
        for ax,(label,d) in zip(axes.flat,decisions.items()):
            _background(ax,population_background)
            short=maps.plot_map_panel(ax,d,positions,edges,fig,xlim=xlim,ylim=ylim,title=None)
            if gravity_arrows:
                for i,j in edges:
                    ax.annotate('',xy=positions[j],xytext=positions[i],arrowprops=dict(arrowstyle='->',color=maps.GRAY_COLOR,linewidth=.7,shrinkA=6,shrinkB=6),zorder=1.1)
            ax.set_title(f'Scenario {label}',fontsize=12,color='#2864ad',fontweight='semibold',bbox=dict(facecolor='#f1f1f1',edgecolor='#555555',pad=4),pad=10)
            # Keep annotation out of the map so a different case cannot hide candidates.
            ax.text(.5,-.025,f"TPs={len(d['TP'])}   PSs={len(d['PS'])}\nCoverage={100*d['coverage']:.2f}%   B/C={d['bcr']:.3f}\nDD={d['dd']:.3f}",transform=ax.transAxes,ha='center',va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='#999999',pad=3))
            if short:warnings.warn(f'{label}: overlapping pump links omitted visually: {short}; see output CSV',stacklevel=2)
            records.append(dict(Scenario=label,Criterion=criterion,idx_evaluation=d['idx_evaluation'],TPs=';'.join(map(str,d['TP'])),PSs=';'.join(map(str,d['PS'])),Pumping_edges=';'.join(f'{i}>{j}' for i,j in d['pumping']),short_links=';'.join(f'{i}>{j}' for i,j in short),coverage=d['coverage'],BCR=d['bcr'],DD=d['dd']))
        for ax in list(axes.flat)[len(runs):]:ax.set_axis_off()
        handles=[Line2D([],[],marker='o',ls='',color=c,label=l,markersize=7) for c,l in [(maps.TP_COLOR,'TP'),(maps.PS_COLOR,'PS'),(maps.BG_COLOR,'Unused candidate')]]
        handles+=[Line2D([],[],color=maps.GRAY_COLOR,label='Natural drainage'),Line2D([],[],color=maps.PUMP_COLOR,label='PS discharge direction')]
        if not any(d['PS'] for d in decisions.values()): handles=[h for h in handles if h.get_label() not in ('PS','PS discharge direction')]
        fig.legend(handles=handles,loc='lower center',ncol=min(3,len(handles)),frameon=False,fontsize=9,bbox_to_anchor=(.5,.008))
        out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
        for ext in formats:fig.savefig(out.with_suffix('.'+ext),dpi=350,facecolor='white',bbox_inches='tight',pad_inches=.08)
        table=pd.DataFrame(records);table.to_csv(out.parent/(out.name+'_selected_layouts.csv'),index=False);return table
    finally:plt.close(fig)


def write_run_layout(algorithm,config,mode):
    """Optional post-run output; failures do not invalidate optimisation."""
    if not getattr(config,'PLOT_PARETO_LAYOUTS',True):return
    try:
        folder=Path(algorithm.problem._results_total_file_path).parent
        for key in getattr(config,'PARETO_LAYOUT_CRITERIA',('compromise',)):
            plot_selected_layouts({getattr(config,'DECISION_SUPPORT_SCENARIO_LABEL',mode):(folder,mode)},config.OUTLETS_FILE_PATH,folder/f'pareto_layout_{key}',criterion=key,coverage_thresholds=getattr(config,'PARETO_COST_THRESHOLDS',(.8,.9)),population_background=getattr(config,'PARETO_LAYOUT_POPULATION_BACKGROUND',None),gravity_arrows=getattr(config,'PARETO_LAYOUT_GRAVITY_ARROWS',False))
    except Exception as e:warnings.warn(f'Optimisation completed; layout figure not generated: {e}',stacklevel=2)

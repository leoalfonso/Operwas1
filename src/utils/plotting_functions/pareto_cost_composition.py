"""Decision-support plot of observed Pareto fronts and selected cost compositions.

No GIS, optimiser or node-level inputs required. Costs use the actual sewer
cost in the objective, not the approximate/refined diagnostic alternatives.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings
from collections.abc import Mapping
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, ConnectionPatch

X = 'Coverage (catchment) by WWTPs'
Y = 'Benefits/costs ratio'
ID = 'idx_evaluation'
TP, PS = 'Number WWTP', 'Number WWPS'
TOTAL = 'Total costs (ILS PV)'
WW = 'Total costs with wastewater (pipelines & WWTP treatment & land) (ILS PV)'
SEWER = 'Total sewer network cost used in objective (ILS Investment)'
COSTS = {
    'Gravity collection sewers': SEWER,
    'TP treatment and land': None,
    'Wastewater pumping': 'Total costs WWPS (ILS PV)',
    'Reclaimed-water management': 'Total costs with reclaimed ww management (ILS PV)',
    'Freshwater management': 'Total costs with freshwater in the buffer (ILS PV)',
    'Onsite sanitation': 'Total costs onsite (ILS PV)',
}
COST_COLORS = ['#537DA6', '#D99D49', '#A05D80', '#4DA59A', '#A5AEBB', '#929568']
SCENARIO_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000']
STANDARD = ('max_bcr', 'compromise', 'coverage_80', 'coverage_90')
DEFAULT_DONUTS = ('max_bcr', 'compromise')
REQUIRED = [ID, X, Y, TP, PS, TOTAL, WW] + [v for v in COSTS.values() if v]


def _criteria(thresholds):
    thresholds = tuple(float(t) for t in thresholds)
    if len(thresholds) > 4 or len(set(thresholds)) != len(thresholds) or any(not 0 < t <= 1 for t in thresholds):
        raise ValueError('Supply up to four distinct coverage thresholds in (0,1].')
    out = {'max_bcr': ('Max B/C', '*'), 'compromise': ('Compromise', 'D')}
    for t, m in zip(thresholds, ['^', 's', 'v', 'P']):
        out[f'coverage_{100*t:g}'] = (f'Coverage ≥{100*t:g}%', m)
    out['max_coverage'] = ('Max coverage', 'X')
    return out


def load_results(source):
    """Read a results_total CSV (or directory containing exactly one), or dataframe."""
    if isinstance(source, pd.DataFrame):
        df = source[REQUIRED].copy()
    else:
        path = Path(source)
        if path.is_dir():
            files = sorted(path.glob('results_total_*.csv'))
            if len(files) != 1:
                raise ValueError(f'{path}: expected exactly one results_total CSV, found {len(files)}')
            path = files[0]
        df = pd.read_csv(path, usecols=REQUIRED)
    df = df.apply(pd.to_numeric, errors='raise')
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError('Empty or non-finite evaluation data.')
    if df[ID].duplicated().any() or (df[ID] < 0).any() or (df[ID] % 1 != 0).any():
        raise ValueError('Evaluation IDs must be unique nonnegative integers.')
    if (df[X] < -1e-10).any() or (df[X] > 1+1e-10).any() or (df[TOTAL] <= 0).any():
        raise ValueError('Invalid coverage or nonpositive total costs.')
    if any((df[c] < 0).any() or (df[c] % 1 != 0).any() for c in (TP, PS)):
        raise ValueError('TP/PS counts must be nonnegative integers.')
    return df


def pareto_front(df, decimals=12):
    """Distinct objective pairs, strict dominance, both objectives maximised.

    Ties use earliest evaluation ID. The selector uses 12 decimal places.
    """
    a = df.assign(_x=df[X].round(decimals), _y=df[Y].round(decimals))
    a = a.sort_values(['_x', '_y', ID], ascending=[False, False, True], kind='stable')
    y = a['_y'].to_numpy()
    keep = np.r_[True, y[1:] > np.maximum.accumulate(y)[:-1]]
    return a.loc[keep].drop(columns=['_x', '_y']).copy()


def select_points(front, thresholds=(.8,.9), override_ids=None):
    """Select within each scenario's observed front; omit infeasible thresholds.

    Explicit IDs may reproduce a prior table on the distinct Pareto front.
    They must be present on the supplied distinct Pareto front.
    """
    front = front.sort_values([Y, X, ID], ascending=[False, False, True])
    xy = front[[X,Y]].to_numpy()
    span = np.ptp(xy, axis=0)
    dist = np.linalg.norm(np.divide(xy.max(axis=0)-xy, span, out=np.zeros_like(xy), where=span>0), axis=1)
    result = {'max_bcr': front.iloc[0], 'compromise': front.iloc[np.argmin(dist)],
              'max_coverage': front.sort_values([X,Y,ID], ascending=[False,False,True]).iloc[0]}
    for t in thresholds:
        subset = front[front[X] >= t]
        if not subset.empty:
            result[f'coverage_{100*t:g}'] = subset.iloc[0]
    for key, idx in (override_ids or {}).items():
        if key not in result:
            raise ValueError(f'Unknown or infeasible selection: {key}')
        rows = front[front[ID] == idx]
        if len(rows) != 1:
            raise ValueError(f'Override {key}: evaluation {idx} not on the distinct front.')
        if not np.allclose(rows.iloc[0][[X,Y]].to_numpy(float),result[key][[X,Y]].to_numpy(float),rtol=0,atol=1e-12):
            raise ValueError(f'Override {key} does not match the selected objective values.')
        result[key] = rows.iloc[0]
    return result


def cost_breakdown(row):
    vals = np.array([row[v] if v else row[WW]-row[SEWER] for v in COSTS.values()], dtype=float)
    tol = max(1e-6, abs(row[TOTAL])*1e-8)
    if (vals < -tol).any() or not np.isclose(vals.sum(), row[TOTAL], rtol=1e-8, atol=1e-6):
        raise ValueError(f'Cost accounting failed at evaluation {row[ID]}: {vals.sum()} != {row[TOTAL]}')
    vals = np.maximum(vals, 0)
    return vals, vals/vals.sum()*100


def _auto_centers(points, anchors, width, height, radius, fixed):
    """Deterministic free-space search in physical inches; no overlapping pies.

    Penalise long leaders and crossings; refuse placements that cover front
    points or other donuts. Return None if this diameter will not fit.
    """
    pad = radius + .09
    if 2*pad >= min(width,height):
        return None
    gx,gy = np.meshgrid(np.linspace(pad,width-pad,65),np.linspace(pad,height-pad,51))
    grid = np.column_stack([gx.ravel(),gy.ravel()])
    if len(points):
        # chunk to avoid excessive allocation for large fronts
        clearance = np.full(len(grid), np.inf)
        for block in np.array_split(points, max(1,int(np.ceil(len(points)/500)))):
            clearance = np.minimum(clearance, np.linalg.norm(grid[:,None,:]-block[None,:,:],axis=2).min(axis=1))
    else:
        clearance = np.full(len(grid),np.inf)
    valid = clearance >= radius+.10
    placed = dict(fixed)
    for i,c in fixed.items():
        if np.any(c < pad) or c[0] > width-pad or c[1] > height-pad:
            return None
        if len(points) and np.min(np.linalg.norm(points-c,axis=1)) < radius+.05:
            return None
        if any(np.linalg.norm(c-d) < 2*radius+.07 for j,d in fixed.items() if j!=i):
            return None
    for c in placed.values():
        valid &= np.linalg.norm(grid-c,axis=1) >= 2*radius+.10
    # Start with the points at the edges of the cloud; then fill available space.
    order = sorted((i for i in range(len(anchors)) if i not in placed),key=lambda i: (anchors[i][0],-anchors[i][1],i))
    for i in order:
        a = anchors[i]
        delta = grid-a
        dist = np.linalg.norm(delta,axis=1)
        score = dist.copy()
        available = valid.copy()
        for j,c in placed.items():
            # Penalise passing through an existing donut or crossing its leader.
            t = np.clip(((c-a)*delta).sum(axis=1)/np.maximum(dist**2,1e-15),0,1)
            available &= np.linalg.norm(a+t[:,None]*delta-c,axis=1)>=radius+.045
            b=anchors[j]; e=c-b
            t_old=np.clip(((grid-b)*e).sum(axis=1)/max(float(np.dot(e,e)),1e-15),0,1)
            available &= np.linalg.norm(grid-(b+t_old[:,None]*e),axis=1)>=radius+.045
            # Vectorised segment crossing test (proper intersections).
            cross=lambda u,v: u[...,0]*v[...,1]-u[...,1]*v[...,0]
            score += 2.0*((cross(delta,b-a)*cross(delta,c-a)<0)&(cross(e,a-b)*cross(e,grid-b)<0))
        score[~available] = np.inf
        k = int(np.argmin(score))
        if not np.isfinite(score[k]):
            return None
        placed[i]=grid[k]
        valid &= np.linalg.norm(grid-grid[k],axis=1)>=2*radius+.10
    return placed


def plot_pareto_cost_composition(runs: Mapping, output, *, donut_criteria=DEFAULT_DONUTS,
        marker_criteria=STANDARD, coverage_thresholds=(.8,.9), donut_scenarios=None,
        xlim=None, ylim=None, diameter=1.03, min_diameter=.68, figsize=(13,9),
        manual_positions=None, selection_ids=None, formats=('png','pdf'), decimals=12):
    """Write figure and its exact selected-cost table (ILS and percentages).

    runs: mapping scenario label -> result CSV / run directory / dataframe.
    manual_positions: {(scenario, criterion): (coverage, B/C)} donut centres.
    selection_ids: {scenario: {criterion: evaluation ID}} optional reproducibility.
    Axis limits are automatic by default; explicit limits preserve true selected
    positions just outside the frame via unclipped selection markers.
    Empty donut_criteria gives a points-only plot. No optimisation is executed.
    """
    criteria = _criteria(coverage_thresholds)
    marker_criteria=tuple(marker_criteria); donut_criteria=tuple(donut_criteria)
    requested = tuple(dict.fromkeys(marker_criteria+donut_criteria))
    if any(k not in criteria for k in requested):
        raise ValueError(f'Unknown selection; available: {list(criteria)}')
    if not runs or len(runs)>7:
        raise ValueError('Use 1–7 scenarios per figure, or split into separate figures.')
    if diameter < min_diameter or min_diameter <= 0:
        raise ValueError('Require diameter >= min_diameter > 0 (inches).')
    fronts={}; selected={}; records=[]
    for name,source in runs.items():
        f=pareto_front(load_results(source),decimals)
        fronts[name]=f
        choices=select_points(f,coverage_thresholds,(selection_ids or {}).get(name))
        for key in requested:
            if key not in choices:
                warnings.warn(f'{name}: {criteria[key][0]} not attained; omitted.', stacklevel=2)
                continue
            row=choices[key]; vals,pct=cost_breakdown(row)
            selected[(name,key)]=(row,pct)
            rec={'Scenario':name,'Selection':criteria[key][0],'Criterion':key,'Evaluation ID':int(row[ID]),
                 'Coverage (%)':100*row[X],'B/C':row[Y],'TPs':int(row[TP]),'PSs':int(row[PS]),'Total cost (ILS PV)':row[TOTAL]}
            for label,val,p in zip(COSTS,vals,pct):
                rec[label+' (ILS PV)']=val; rec[label+' (%)']=p
            records.append(rec)
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    if out.suffix.lower() in ('.png','.pdf','.svg'): out=out.with_suffix('')
    fig,ax=plt.subplots(figsize=figsize)
    try:
        legend_extra = .23 if len(requested)>4 else 0
        fig_height=fig.get_figheight()
        if fig_height < 4.8:
            raise ValueError('Use a figure height of at least 4.8 inches to fit the legends.')
        fig.subplots_adjust(left=.095,right=.98,top=.98,bottom=(2.12+legend_extra)/fig_height)
        # Keep scenario colours consistent when plotting individual A0–B2 runs.
        standard=dict(zip(('A0','A1','A2','B0','B1','B2'),SCENARIO_COLORS))
        palette={n:standard[n] for n in runs if n in standard}
        free=iter(c for c in SCENARIO_COLORS if c not in palette.values())
        palette.update({n:next(free) for n in runs if n not in palette})
        for name,f in fronts.items():
            ax.scatter(f[X],f[Y],s=20,color=palette[name],alpha=.85,zorder=3,linewidths=0)
        all_xy=np.concatenate([f[[X,Y]].to_numpy() for f in fronts.values()])
        def bounds(v, clamp=False):
            lo,hi=float(v.min()),float(v.max()); p=max(.025,(hi-lo)*.12)
            return (max(0,lo-p) if clamp else lo-p,min(1,hi+p) if clamp else hi+p)
        ax.set(xlim=xlim or bounds(all_xy[:,0],True),ylim=ylim or bounds(all_xy[:,1]),xlabel='Population coverage',ylabel='Benefit–cost ratio')
        if xlim is not None and np.allclose(xlim,(.6,1)): ax.set_xticks(np.linspace(.6,1,5))
        if ylim is not None and np.allclose(ylim,(.5,1.5)): ax.set_yticks(np.linspace(.5,1.5,6))
        ax.tick_params(labelsize=11); ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14)
        xl,yl=ax.get_xlim(),ax.get_ylim()
        xpad,ypad=.012*(xl[1]-xl[0]),.012*(yl[1]-yl[0])
        visible_selected={k:v for k,v in selected.items() if xl[0]-xpad<=v[0][X]<=xl[1]+xpad and yl[0]-ypad<=v[0][Y]<=yl[1]+ypad}
        if len(visible_selected)<len(selected):
            warnings.warn('Some selected solutions are outside the displayed axis limits; retained in CSV but not shown.',stacklevel=2)
        marker_groups={}
        for (name,key),(r,pct) in visible_selected.items():
            marker_groups.setdefault((name,round(r[X],decimals),round(r[Y],decimals)),[]).append((key,r))
        for (name,_,_), group in marker_groups.items():
            for i,(key,r) in enumerate(group):
                outer=len(group)-i-1
                ax.scatter(r[X],r[Y],marker=criteria[key][1],
                    s=(110 if key=='max_bcr' else 78)+outer*100,
                    facecolor='none' if outer else palette[name],edgecolor='#222222',
                    linewidth=1.15,zorder=7+i*.01,clip_on=False)
        fig.canvas.draw()
        bbox=ax.get_window_extent(); w,h=bbox.width/fig.dpi,bbox.height/fig.dpi
        to_phys=lambda xy: (ax.transData.transform(xy)-bbox.p0)/fig.dpi
        donut_keys=[k for k in visible_selected if k[1] in donut_criteria and (donut_scenarios is None or k[0] in donut_scenarios)]
        # One donut per evaluation, even if multiple criteria select the same layout.
        seen=set(); donut_keys=[k for k in donut_keys if not ((k[0],int(selected[k][0][ID])) in seen or seen.add((k[0],int(selected[k][0][ID]))))]
        anchors=np.array([to_phys([selected[k][0][X],selected[k][0][Y]]) for k in donut_keys])
        pts=to_phys(all_xy)
        pts=pts[(pts[:,0]>=0)&(pts[:,0]<=w)&(pts[:,1]>=0)&(pts[:,1]<=h)]
        fixed={i:to_phys(manual_positions[k]) for i,k in enumerate(donut_keys) if manual_positions and k in manual_positions}
        if donut_keys:
            centers=None
            for d in np.linspace(diameter,min_diameter,8):
                centers=_auto_centers(pts,anchors,w,h,d/2,fixed)
                if centers is not None: break
            if centers is None:
                raise ValueError('Donuts do not fit without overlap. Increase figsize, reduce diameter, select fewer criteria/scenarios, or plot scenarios separately.')
            for i,k in enumerate(donut_keys):
                r,pct=selected[k]; c=centers[i]; a=anchors[i]; direction=a-c
                endpoint=c+direction/max(np.linalg.norm(direction),1e-12)*d/2
                ax.add_artist(ConnectionPatch(xyA=(r[X],r[Y]),coordsA=ax.transData,
                    xyB=tuple(endpoint/[w,h]),coordsB=ax.transAxes,color='#477BB5',linestyle=(0,(2,2)),linewidth=.85,zorder=2,clip_on=False))
                inset=ax.inset_axes([(c[0]-d/2)/w,(c[1]-d/2)/h,d/w,d/h],zorder=6)
                inset.pie(pct,colors=COST_COLORS,startangle=90,counterclock=False,radius=1,
                          wedgeprops={'width':.44,'linewidth':0}); inset.set_xlim(-1.02,1.02); inset.set_ylim(-1.02,1.02)
                inset.text(0,0,f'TPs: {int(r[TP])}\nPSs: {int(r[PS])}',ha='center',va='center',fontsize=max(6.5,8*d),linespacing=1.08)
                inset.set_axis_off()
        scenario_handles=[Line2D([],[],marker='o',linestyle='none',color=palette[n],label=n,markersize=7) for n in runs]
        fig.legend(handles=scenario_handles,loc='lower center',bbox_to_anchor=(.53,(1.25+legend_extra)/fig_height),ncol=len(runs),frameon=False,fontsize=11)
        shown=[k for k in requested if any(s[1]==k for s in selected)]
        if shown:
            handles=[Line2D([],[],marker=criteria[k][1],linestyle='none',markeredgecolor='#222222',markerfacecolor='white',label=criteria[k][0],markersize=8) for k in shown]
            fig.legend(handles=handles,title='In cost table',loc='lower center',bbox_to_anchor=(.53,.61/fig_height),ncol=min(4,len(handles)),frameon=False,fontsize=10,title_fontsize=10)
        if donut_keys:
            fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(COST_COLORS,COSTS)],loc='lower center',bbox_to_anchor=(.53,.08/fig_height),ncol=3,frameon=False,fontsize=9)
        for fmt in formats:
            fig.savefig(str(out)+'.'+fmt,dpi=350,facecolor='white')
        table=pd.DataFrame(records)
        table.to_csv(str(out)+'_selected_costs.csv',index=False)
        # Exact front coordinates and IDs for reproducing the plotted figure.
        pd.concat([f.assign(Scenario=n) for n,f in fronts.items()],ignore_index=True).to_csv(str(out)+'_pareto.csv',index=False)
        return table
    finally:
        plt.close(fig)


def plot_from_manifest(manifest_df, output, **kwargs):
    """Compatible with the existing Experiment ID / Run directory manifest."""
    if manifest_df['Experiment ID'].duplicated().any():
        raise ValueError('Experiment IDs must be unique.')
    return plot_pareto_cost_composition(dict(zip(manifest_df['Experiment ID'].astype(str),manifest_df['Run directory'])),output,**kwargs)


def write_run_output(algorithm, config, scenario):
    """Post-run hook. Plot failures warn, never invalidate completed evaluations."""
    if not getattr(config,'PLOT_PARETO_COST_COMPOSITION',True): return
    try:
        path=Path(algorithm.problem._results_total_file_path)
        if getattr(config,'RUN_RESULTS_STORE_RESULTS_TOTAL_INTERVAL',1)!=1:
            warnings.warn('Decision figure uses sampled recorded evaluations, not all evaluations.',stacklevel=2)
        plot_pareto_cost_composition({scenario:path},path.parent/'pareto_cost_composition',
            donut_criteria=getattr(config,'PARETO_COST_DONUT_CRITERIA',DEFAULT_DONUTS),
            marker_criteria=getattr(config,'PARETO_COST_MARKER_CRITERIA',STANDARD),
            coverage_thresholds=getattr(config,'PARETO_COST_THRESHOLDS',(.8,.9)),
            figsize=getattr(config,'PARETO_COST_FIGSIZE',(10,7)),
            xlim=getattr(config,'PARETO_COST_XLIM',None),ylim=getattr(config,'PARETO_COST_YLIM',None),
            diameter=getattr(config,'PARETO_COST_DIAMETER',1.03))
        print('Cost-composition decision figure written:',path.parent)
    except Exception as exc:
        warnings.warn(f'Optimisation completed; Pareto cost figure not generated: {exc}',stacklevel=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='append',required=True,metavar='LABEL=CSV_OR_DIR')
    p.add_argument('--output',required=True)
    p.add_argument('--donuts',nargs='*',default=list(DEFAULT_DONUTS))
    p.add_argument('--markers',nargs='*',default=list(STANDARD))
    p.add_argument('--thresholds',nargs='+',type=float,default=[.8,.9])
    p.add_argument('--donut-scenarios',nargs='+')
    p.add_argument('--xlim',nargs=2,type=float); p.add_argument('--ylim',nargs=2,type=float)
    p.add_argument('--figsize',nargs=2,type=float,default=[13,9]); p.add_argument('--diameter',type=float,default=1.03)
    p.add_argument('--separate',action='store_true',help='One figure per run, in addition to combined figure')
    a=p.parse_args(); runs=dict(item.split('=',1) for item in a.run)
    kw=dict(donut_criteria=a.donuts,marker_criteria=a.markers,coverage_thresholds=a.thresholds,
        donut_scenarios=a.donut_scenarios,xlim=a.xlim,ylim=a.ylim,figsize=a.figsize,diameter=a.diameter)
    plot_pareto_cost_composition(runs,a.output,**kw)
    if a.separate:
        for n,path in runs.items(): plot_pareto_cost_composition({n:path},str(Path(a.output).with_suffix(''))+'_'+n,**kw)

if __name__=='__main__': main()

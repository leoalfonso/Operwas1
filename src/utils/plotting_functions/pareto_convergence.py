"""Additional Operwas decision-support figures (post-processing only).

Full-history Pareto panels and cumulative-archive hypervolume,
using the shared selector from pareto_cost_composition.py. Works
with one or more completed runs; never executes the optimiser.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import json
import math
import warnings

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from .pareto_cost_composition import X, Y, ID, pareto_front, select_points, SCENARIO_COLORS

DD = 'Centralization degree Huang'
DD_ALIASES = (DD, 'Decentralisation degree Huang', 'Decentralization degree Huang')


def load_objectives(source):
    """Accept a run directory, one results_total CSV, or a DataFrame.

    Read only objective columns, evaluation ID and optional DD. Require finite
    objective values and unique, integer IDs. DD is optional for both outputs.
    """
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        path = Path(source)
        if path.is_dir():
            candidates = sorted(path.glob('results_total_*.csv'))
            if len(candidates) != 1:
                raise ValueError(f'{path}: expected exactly one results_total_*.csv, got {len(candidates)}')
            path = candidates[0]
        frame = pd.read_csv(path, usecols=lambda c: c in (ID, X, Y, *DD_ALIASES))
    missing = {ID, X, Y} - set(frame.columns)
    if missing:
        raise ValueError(f'Missing objective columns: {sorted(missing)}')
    dd_col = next((c for c in DD_ALIASES if c in frame.columns), None)
    frame = frame[[ID, X, Y] + ([dd_col] if dd_col else [])].copy()
    frame = frame.rename(columns={dd_col: DD}) if dd_col else frame
    # Legacy Operwas sometimes stores NaN for the Huang metric when a layout
    # has no meaningful centralisation degree. Those are still *valid* objective
    # evaluations and must remain in the full hypervolume history.
    frame[[ID, X, Y]] = frame[[ID, X, Y]].apply(pd.to_numeric, errors='raise')
    if frame.empty or not np.isfinite(frame[[ID, X, Y]].to_numpy()).all():
        raise ValueError('Empty or non-finite objective data.')
    if DD in frame:
        frame[DD] = pd.to_numeric(frame[DD], errors='raise')
        if np.isinf(frame[DD]).any():
            raise ValueError('Non-finite DD values other than missing (NaN).')
    if frame[ID].duplicated().any() or (frame[ID] < 0).any() or (frame[ID] % 1 != 0).any():
        raise ValueError('Evaluation IDs must be unique nonnegative integers.')
    if ((frame[X] < -1e-10) | (frame[X] > 1+1e-10)).any():
        raise ValueError('Coverage must be a fraction in [0,1].')
    if DD in frame and ((frame[DD] < -1e-10) | (frame[DD] > 1+1e-10)).any():
        raise ValueError('DD must be in [0,1].')
    frame[ID] = frame[ID].astype('int64')
    return frame.sort_values(ID, kind='stable').reset_index(drop=True)


def load_runs(runs: Mapping):
    if not runs:
        raise ValueError('Provide at least one completed run.')
    return {str(label): load_objectives(source) for label, source in runs.items()}


def _save(fig, output, stem, dpi):
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'{stem}.{suffix}', dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_pareto_panels(runs, output, *, columns=3, xlim=None, ylim=None,
                       color_by_dd=True, dpi=300):
    """Plot every recorded evaluation, distinct nondominated points and a star.

    All panels share axis limits. Use 3 columns for the paper's 2x3 layout;
    arbitrary nonempty run subsets supported. Returns a selection summary.
    """
    frames = load_runs(runs)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    n = len(frames); nc = min(max(int(columns), 1), n); nr = math.ceil(n/nc)
    fig, axes = plt.subplots(nr, nc, figsize=(4.3*nc+0.55, 3.8*nr+0.6),
                             squeeze=False, sharex=True, sharey=True, layout='constrained')
    # Use one common axis range, across all selected scenarios.
    low = min(0.0, min(d[Y].min() for d in frames.values()))
    high = max(0.0, max(d[Y].max() for d in frames.values()))
    pad = max((high-low)*.05, .02)
    xlim = (0, 1) if xlim is None else xlim
    ylim = (low if low == 0 else low-pad, high+pad) if ylim is None else ylim
    if xlim[0]>=xlim[1] or ylim[0]>=ylim[1]:
        raise ValueError('Axis limits must be increasing.')
    use_dd = color_by_dd and all(DD in d and d[DD].notna().any() for d in frames.values())
    summary = []
    pareto_rows = []
    for ax, (label, df) in zip(axes.flat, frames.items()):
        front = pareto_front(df)
        comp = select_points(front)['compromise']
        for _, nd in front.iterrows():
            pareto_rows.append(dict(scenario=label, idx_evaluation=int(nd[ID]),
                                    coverage=float(nd[X]), bcr=float(nd[Y]),
                                    compromise=int(nd[ID])==int(comp[ID])))
        # Preserve *all* evaluations. Some synthetic-run histories have NaN
        # Huang values (typically inactive layouts); show them in neutral grey
        # rather than silently dropping the points or rejecting the history.
        # Clip only for drawing: floating rounding can yield coverage
        # 1.0000000000000004 for a valid 100%-coverage solution.
        # Keep raw values unchanged for Pareto selection and hypervolume.
        draw_x = df[X].clip(0, 1)
        ax.scatter(draw_x, df[Y], s=2, alpha=.40, linewidths=0,
                   rasterized=True, color='#9CA3AF')
        if use_dd:
            valid = df[DD].notna()
            ax.scatter(draw_x.loc[valid], df.loc[valid, Y], s=2, alpha=.40,
                       linewidths=0, rasterized=True, c=df.loc[valid, DD],
                       cmap='plasma', vmin=0, vmax=1)
        ax.scatter(front[X].clip(0, 1), front[Y], s=23, facecolors='none', edgecolors='black', linewidths=.7, zorder=3)
        ax.scatter(np.clip(comp[X], 0, 1), comp[Y], marker='*', s=135, facecolors='white', edgecolors='black', linewidths=1, zorder=4)
        ax.set_title(f'Scenario {label}', fontsize=11, loc='left', fontweight='semibold')
        ax.set(xlim=xlim, ylim=ylim); ax.grid(alpha=.14, linewidth=.5)
        ax.tick_params(labelsize=9)
        summary.append(dict(scenario=label, evaluations=len(df), distinct_pareto_points=len(front),
                            compromise_evaluation_id=int(comp[ID]), compromise_coverage=float(comp[X]),
                            compromise_bcr=float(comp[Y]),
                            points_outside_plot=int(((df[X]<xlim[0]-1e-10)|(df[X]>xlim[1]+1e-10)|
                                                     (df[Y]<ylim[0]-1e-10)|(df[Y]>ylim[1]+1e-10)).sum()),
                            missing_dd_evaluations=int(df[DD].isna().sum()) if DD in df else len(df)))
    for ax in list(axes.flat)[n:]: ax.set_visible(False)
    handles = [Line2D([],[], marker='o', color='gray', linestyle='None', markersize=4, label='Evaluated solutions'),
               Line2D([],[], marker='o', color='black', markerfacecolor='none', linestyle='None', markersize=6, label='Nondominated solutions'),
               Line2D([],[], marker='*', color='black', markerfacecolor='white', linestyle='None', markersize=11, label='Compromise')]
    # Make the legend explicit when a valid evaluation has undefined Huang degree.
    if use_dd and any(DD in d and d[DD].isna().any() for d in frames.values()):
        handles.append(Line2D([], [], marker='o', color='#9CA3AF', linestyle='None',
                              markersize=4, label='Undefined Huang degree'))
    # Shared legend above panels and one common color scale.
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.035), ncol=min(4,len(handles)), frameon=False, fontsize=10)
    fig.supxlabel('Catchment population coverage'); fig.supylabel('Benefit–cost ratio')
    if use_dd:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        cb=fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='plasma'),
                        ax=list(axes.flat)[:n], shrink=.85, pad=.025)
        cb.set_label('Decentralisation degree (Huang)')
    _save(fig, output, 'pareto_panels', dpi)
    out=pd.DataFrame(summary); out.to_csv(output/'pareto_panel_summary.csv',index=False)
    pd.DataFrame(pareto_rows).to_csv(output/'pareto_panels_nondominated.csv',index=False)
    return out


def normalized_hypervolume(front, bcr_scale):
    """Exact union area of nonnegative 2D rectangles dominated above (0,0).

    Both objectives maximised. Coverage scale=1, B/C scale shared across
    every run/checkpoint. Nonpositive rectangles contribute zero area.
    Use raw objective coordinates of the shared 12-decimal distinct front.
    """
    if not np.isfinite(bcr_scale) or bcr_scale <= 0:
        raise ValueError('Positive finite B/C normalization scale required.')
    xy=front.loc[(front[X]>0)&(front[Y]>0),[X,Y]].to_numpy(float)
    if not len(xy): return 0.0
    xy=xy[np.argsort(xy[:,0])]
    # Descending y-envelope ensures correct union even for tiny rounded ties.
    y=np.maximum.accumulate(xy[::-1,1])[::-1]
    return float(np.dot(np.diff(np.r_[0,xy[:,0]]), y)/bcr_scale)


def _check_complete(df, label):
    ids=df[ID].to_numpy()
    if ids[0] not in (0,1) or not np.array_equal(ids, np.arange(ids[0], ids[0]+len(ids))):
        raise ValueError(f'{label}: convergence requires a contiguous complete history starting at ID 0 or 1. Do not use a Pareto-only or sampled CSV.')


def plot_hypervolume_convergence(runs, output, *, checkpoints=None, n_checkpoints=25,
                                 bcr_scale=None, expected_evaluations=None, dpi=300):
    """Cumulative archive HV at evaluation counts, not generations.

    `checkpoints` is an optional iterable of positive evaluation counts;
    each run's final count is always included. Default adapts to run length.
    Supply expected_evaluations (int or mapping) to catch truncated histories.
    A fixed bcr_scale may be supplied for comparison across separate batches;
    otherwise use the maximum B/C across all supplied evaluations.
    """
    frames=load_runs(runs)
    output=Path(output); output.mkdir(parents=True, exist_ok=True)
    for label, df in frames.items():
        _check_complete(df,label)
        if expected_evaluations is not None:
            expected=expected_evaluations[label] if isinstance(expected_evaluations,Mapping) else expected_evaluations
            if len(df)!=expected: raise ValueError(f'{label}: expected {expected} evaluations, found {len(df)}')
    max_bcr=max(d[Y].max() for d in frames.values())
    scale=float(max_bcr if bcr_scale is None else bcr_scale)
    if not np.isfinite(scale) or scale<=0 or scale<max_bcr-1e-12:
        raise ValueError('Normalization scale must be positive and at least the maximum observed B/C.')
    if checkpoints is not None:
        checkpoints=tuple(checkpoints)
        if any(not np.isfinite(k) or k<=0 or int(k)!=k for k in checkpoints): raise ValueError('Checkpoints must be positive integers.')
    if n_checkpoints<1: raise ValueError('n_checkpoints must be positive.')
    rows=[]; summary=[]
    fig, ax=plt.subplots(figsize=(8.8,5.2), layout='constrained')
    for i,(label,df) in enumerate(frames.items()):
        n=len(df)
        counts=np.unique(np.r_[np.linspace(1,n,min(n_checkpoints,n),dtype=int) if checkpoints is None else [k for k in checkpoints if k<=n],n]).astype(int)
        # Process cumulative prefixes; each step retains the previous front and new records.
        archive=None; start=0; values=[]
        for k in counts:
            batch=df.iloc[start:k]
            archive=pareto_front(batch if archive is None else pd.concat([archive,batch],ignore_index=True))
            start=k
            hv=normalized_hypervolume(archive,scale)
            if values and hv<values[-1]-1e-10: raise RuntimeError(f'{label}: unexpected hypervolume decrease.')
            values.append(hv); rows.append(dict(scenario=label,evaluations=int(k),normalized_hypervolume=hv))
        summary.append(dict(scenario=label,normalized_hypervolume=values[-1],distinct_pareto_points=len(archive),maximum_bcr=float(df[Y].max()),maximum_coverage=float(df[X].max())))
        ax.plot(counts,values, color=SCENARIO_COLORS[i%len(SCENARIO_COLORS)], linestyle=('-', '--', '-.', ':')[i//len(SCENARIO_COLORS)%4], label=label, linewidth=1.7)
    ax.set(xlabel='Objective-function evaluations', ylabel='Normalised dominated hypervolume')
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}')); ax.grid(alpha=.2)
    ax.legend(ncol=min(3,len(frames)),frameon=False)
    _save(fig,output,'hypervolume_convergence',dpi)
    curve=pd.DataFrame(rows); curve.to_csv(output/'hypervolume_convergence.csv',index=False)
    pd.DataFrame(summary).to_csv(output/'hypervolume_summary.csv',index=False)
    (output/'hypervolume_reference.json').write_text(json.dumps(dict(objectives=['maximize coverage','maximize B/C'],reference_point=[0,0],coverage_scale=1,bcr_scale=scale,normalization_scope='all supplied runs and checkpoints',method='exact union of cumulative-archive dominated rectangles',rounding_decimals=12,history_note='Contiguous evaluation IDs verified; expected count checked only if supplied.'),indent=2)+'\n')
    return curve


def plot_run_diagnostics(runs, output, *, columns=3, xlim=None, ylim=None,
                         color_by_dd=True, checkpoints=None, n_checkpoints=25,
                         bcr_scale=None, expected_evaluations=None, dpi=300):
    """Notebook entry point: both figures plus selection and convergence data."""
    frames=load_runs(runs)
    panels=plot_pareto_panels(frames, output, columns=columns, xlim=xlim, ylim=ylim, color_by_dd=color_by_dd, dpi=dpi)
    hv=plot_hypervolume_convergence(frames,output,checkpoints=checkpoints,n_checkpoints=n_checkpoints,bcr_scale=bcr_scale,expected_evaluations=expected_evaluations,dpi=dpi)
    return panels,hv


def plot_diagnostics_from_manifest(manifest_df, output, **kwargs):
    """Use the same manifest schema as the existing cost plot."""
    if manifest_df['Experiment ID'].astype(str).duplicated().any():
        raise ValueError('Manifest must contain one completed run per label.')
    runs={str(row['Experiment ID']):row['Run directory'] for _,row in manifest_df.iterrows()}
    return plot_run_diagnostics(runs,output,**kwargs)

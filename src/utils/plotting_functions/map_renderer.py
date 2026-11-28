#!/usr/bin/env python3
"""Shared candidate, treatment plant and pumping station map rendering."""
from __future__ import annotations
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

SCENARIOS=('A0','A1','A2','B0','B1','B2')
MAP_SELECTIONS={
 'compromise_normalized_ideal_distance':'Compromise solution',
 'best_BCR_at_coverage_ge_80pct':'Best B/C at coverage ≥ 80%',
 'best_BCR_at_coverage_ge_90pct':'Best B/C at coverage ≥ 90%',
 'max_BCR':'Maximum B/C ratio',
 'max_coverage':'Maximum coverage',
}
BG_COLOR='#31363c'
TP_COLOR='#cf262a'
PS_COLOR='#1d70ba'
PUMP_COLOR='#086ac4'
GRAY_COLOR='#a3a8ac'
S_CANDIDATE=96      # point^2; deliberately leave room for 2-digit labels
S_SELECTED=160       # same size for TP and PS


def ids(s):
    if pd.isna(s) or not str(s).strip(): return []
    return [int(t) for t in str(s).split(';') if t.strip()]


def arrows(s):
    if pd.isna(s) or not str(s).strip(): return []
    return [tuple(int(v) for v in e.split('>')) for e in str(s).split(';') if e.strip()]


def destinations(df):
    edges=[]
    for row in df.itertuples(index=False):
        a=int(row.id)
        value=getattr(row,'connects_to',None)
        if pd.isna(value):continue
        for token in str(value).replace('[','').replace(']','').replace(',',';').split(';'):
            try:b=int(float(token))
            except ValueError:continue
            if a!=b: edges.append((a,b))
    return edges


def mk_decisions(df):
    result={}
    for r in df.itertuples(index=False):
        result[(str(r.scenario),str(r.selection))]={
            'TP':ids(r.WWTPs), 'PS':ids(r.WWPSs), 'pumping':arrows(r.Pumping_edges),
            'idx_evaluation':int(r.idx_evaluation)
        }
    return result


def circle_radius_pt(s):
    """Approximate scatter marker radius in typographic points."""
    return math.sqrt(s)/2


def draw_pumping(ax, a, b, positions, selected, fig, length_note):
    """Route an arrow from the edge of the origin symbol to the target symbol.

    Uses display-space radii, not arbitrary data-coordinate displacements;
    this remains correct when figure dimensions and axes scaling change.
    """
    if a not in positions or b not in positions:return
    aa=np.asarray(ax.transData.transform(positions[a]),dtype=float)
    bb=np.asarray(ax.transData.transform(positions[b]),dtype=float)
    direction=bb-aa
    dist=float(np.linalg.norm(direction))
    if dist<1e-8:return
    uv=direction/dist
    origin_s=S_SELECTED if a in selected else S_CANDIDATE
    dest_s=S_SELECTED if b in selected else S_CANDIDATE
    rad_a=(circle_radius_pt(origin_s)+0.4)*fig.dpi/72
    rad_b=(circle_radius_pt(dest_s)+0.4)*fig.dpi/72
    net=dist-rad_a-rad_b
    # The node circles may overlap at regional scale. A dedicated PS zoom
    # figure resolves those links, instead of drawing an ambiguous arrow.
    if net < 5*fig.dpi/72:
        length_note.append((a,b))
        return
    pa=aa+uv*rad_a
    pb=bb-uv*rad_b
    a_data=ax.transData.inverted().transform(pa)
    b_data=ax.transData.inverted().transform(pb)
    length_pt=net*72/fig.dpi
    ms=6.1 if length_pt<23 else 7.5
    ax.add_patch(FancyArrowPatch(
        a_data,b_data,arrowstyle='-|>',
        mutation_scale=ms, linewidth=1.4 if length_pt<23 else 1.65,
        color=PUMP_COLOR, alpha=.98,zorder=3,
        capstyle='round',joinstyle='round',
        shrinkA=0,shrinkB=0,connectionstyle='arc3,rad=0'))


def label_size(nid, selected):
    digits=len(str(nid))
    if selected:return 7.9 if digits==1 else 6.85
    return 6.15 if digits==1 else 5.15


def plot_map_panel(ax, d, positions, edges, fig, *, xlim,ylim, title, visible_ids=None):
    ax.set_xlim(xlim);ax.set_ylim(ylim)
    ax.set_aspect('equal',adjustable='box')
    ax.set_axis_off()
    visible=set(positions) if visible_ids is None else set(visible_ids)
    tps=set(d['TP']) & visible;pss=set(d['PS']) & visible;selected=tps|pss
    # Grey lines are a candidate-connectivity schematic, NOT designed sewer pipes.
    for a,b in edges:
        if a not in visible or b not in visible:continue
        ax.plot([positions[a][0],positions[b][0]],
                [positions[a][1],positions[b][1]],
                color=GRAY_COLOR,linewidth=.63,alpha=.72,zorder=1,
                solid_capstyle='round')
    # Draw base candidate symbols, then selected facility markers.
    arr=np.asarray([positions[i] for i in visible if i in positions],dtype=float)
    ax.scatter(arr[:,0],arr[:,1],s=S_CANDIDATE,c=BG_COLOR,
               edgecolors='white',linewidths=.45,zorder=2)
    for nodes,col in [(tps,TP_COLOR),(pss,PS_COLOR)]:
        xy=np.asarray([positions[i] for i in nodes if i in positions],dtype=float)
        if xy.size:
            ax.scatter(xy[:,0],xy[:,1],s=S_SELECTED,c=col,
                       edgecolors='white',linewidths=.50,zorder=4)
    # Geometry transform is established by fixed limits; draw once to evaluate it.
    fig.canvas.draw()
    short=[]
    for a,b in d['pumping']:
        if a in visible and b in visible:
            draw_pumping(ax,a,b,positions,selected,fig,short)
    for nid,(x,y) in positions.items():
        if nid not in visible:continue
        if not (xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1]):continue
        ax.text(x,y,str(nid),ha='center',va='center',color='white',
                fontsize=label_size(nid,nid in selected),
                fontweight='medium' if nid in selected else 'normal',
                zorder=8,clip_on=True)
    if title:ax.set_title(title,fontsize=11.9,fontweight='semibold',pad=8)
    return short


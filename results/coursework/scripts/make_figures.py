"""Regenerate the report's statistical figure from frozen aggregate data.

Run from any directory: python scripts/make_figures.py
Requires matplotlib and numpy. Does not train models or run CARLA.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / 'data/paired_effects.csv').open() as stream:
    rows = list(csv.DictReader(stream))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False})
panels = list(dict.fromkeys(row['panel'] for row in rows))
fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.5),
                         gridspec_kw={'width_ratios': [1.3, 1, 1]}, layout='constrained')
colors = ['#285a83', '#277f78', '#b77825']
short = {'Transformer vs. policy only': 'Transformer\nvs. policy only',
         'Transformer vs. GRU': 'Transformer\nvs. GRU',
         'Transformer vs. last observation': 'Transformer\nvs. last obs.',
         'Transformer vs. trees': 'Transformer\nvs. trees',
         'Causal vs. CV/clock': 'Causal\nvs. CV/clock',
         'Full vs. equal-label': 'Full\nvs. equal-label',
         'Stochastic vs. deterministic': 'Stochastic\nvs. deterministic',
         'Full vs. stochastic': 'Full\nvs. stochastic'}
for ax, panel, color in zip(axes, panels, colors):
    subset = [row for row in rows if row['panel'] == panel]
    y = np.arange(len(subset))[::-1]
    mean = np.array([float(row['mean']) for row in subset])
    lo = np.array([float(row['lower_95']) for row in subset])
    hi = np.array([float(row['upper_95']) for row in subset])
    ax.axvline(0, color='#777777', lw=.8, ls='--', zorder=1)
    ax.errorbar(mean, y, xerr=np.vstack([mean-lo, hi-mean]), fmt='o',
                color=color, capsize=3, ms=4, lw=1.4, zorder=3)
    ax.set_yticks(y, [short[row['comparison']] for row in subset])
    ax.tick_params(axis='y', length=0, pad=5)
    ax.set_title(panel, fontsize=8, fontweight='bold', pad=9)
    ax.set_xlabel('Paired change\nin margin MAE', fontsize=8)
    ax.set_ylim(-.6, len(subset)-.4)
    ax.grid(axis='x', alpha=.16)
    ax.set_axisbelow(True)
    ax.locator_params(axis='x', nbins=4)
fig.savefig(ROOT/'figures/paired_effects.pdf', bbox_inches='tight')
fig.savefig(ROOT/'figures/paired_effects.png', dpi=220, bbox_inches='tight')
print('Created figures/paired_effects.pdf and .png')

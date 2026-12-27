from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SKY = ROOT / 'results' / 'sky' / 'evidence'
RAW = ROOT / 'data' / 'sky'
OUT = ROOT / 'results' / 'tmc'
FIG = ROOT / 'article' / 'tmc' / 'figures'
INK = '#182B37'
BLUE = '#005581'
COPPER = '#AB4619'
SLATE = '#586D78'
GRID = '#CDD7DC'
PALE = '#D3E5EE'
LIGHT = '#F0F3F5'
SOFT = '#F8E4D6'
DASH = (0, (3, 2))
COLUMN = 3.49

mpl.use('Agg')
mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8.4, 'axes.labelsize': 8.7,
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': .62,
    'axes.labelcolor': INK, 'text.color': INK, 'axes.edgecolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.width': .55, 'ytick.major.width': .55,
    'xtick.major.pad': 2, 'ytick.major.pad': 2, 'legend.frameon': False, 'legend.fontsize': 8.2,
    'axes.labelpad': 2.2, 'lines.linewidth': 1.35, 'axes.axisbelow': True, 'hatch.linewidth': .42,
    'legend.borderaxespad': 0, 'legend.borderpad': .1, 'legend.handlelength': 1.45,
    'legend.handletextpad': .45, 'legend.columnspacing': 1.15, 'legend.labelspacing': .36,
    'grid.linewidth': .43, 'grid.color': GRID, 'svg.hashsalt': 'polling',
})


def panel(height, left=.145, right=.974, bottom=.228, top=.952):
    figure, axis = plt.subplots(figsize=(COLUMN, height))
    figure.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    return figure, axis


def output(figure, key):
    FIG.mkdir(parents=True, exist_ok=True)
    figure.canvas.draw()
    for extension in ['pdf', 'svg']:
        metadata = {'Creator': 'Matplotlib'}
        metadata['CreationDate' if extension == 'pdf' else 'Date'] = None
        figure.savefig(FIG / (key + '.' + extension), metadata=metadata)
    plt.close(figure)


def policies():
    return pd.read_csv(OUT / 'policy_summary.csv').sort_values('seconds')


def traces():
    return pd.read_csv(OUT / 'policy_windows.csv', parse_dates=['start']).query('seconds == 5')


def top_legend(axis, columns, height=1.08, **options):
    axis.legend(loc='lower center', bbox_to_anchor=(.5, height), ncol=columns, **options)


def grouped_intervals(axis, values, offsets, color, marker, name):
    low, high = values.min(axis=1), values.max(axis=1)
    different = low != high
    axis.hlines(offsets, low, high, color=color, lw=1.18)
    for side in [low, high]:
        axis.vlines(side[different], offsets[different]-.18, offsets[different]+.18, lw=.75, color=color)
    axis.plot(values.mean(axis=1), offsets, marker=marker, color=color, ms=3.9, mew=.8,
              mfc=color if marker == 'o' else 'white', label=name, ls='none')


def exact_boundaries(row):
    prices = np.array([row.single_cost, row.two_cost, row.cost])
    counts = np.array([row.single_rounds, row.two_rounds, row.rounds])
    assert np.all(np.diff(counts) >= 0)
    assert np.all(np.diff(prices) <= 0)
    cutoffs = np.divide(-np.diff(prices), np.diff(counts), out=np.zeros(2), where=np.diff(counts) > 0)
    assert np.all((np.diff(counts) > 0) | (np.diff(prices) == 0))
    assert 0 <= cutoffs[1] <= cutoffs[0] < 60
    for low, high, rule in zip([0, *cutoffs[::-1]], [*cutoffs[::-1], 60], [2, 1, 0]):
        if high > low:
            assert np.argmin(prices + (low + high) / 2 * counts) == rule
    return cutoffs

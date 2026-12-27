import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from tmc_chart_style import BLUE, COPPER, DASH, INK, LIGHT, OUT, SLATE, SOFT, grouped_intervals, output, panel, top_legend, traces


def requests():
    data = traces().query('eligible == 1')
    counts = data.groupby(['single_cost', 'cost']).size().reset_index(name='windows')
    assert counts.windows.sum() == 627
    large = data[data.single_cost >= 10]
    assert (len(large), large.single_cost.sum(), large.cost.sum()) == (127, 2074, 546)
    counts.to_csv(OUT / 'request_comparison.csv', index=False)
    figure, axis = panel(2.18, left=.142, right=.972, top=.974, bottom=.203)
    axis.set(xlim=(-.95, 23), ylim=(-1.3, 22), xticks=np.arange(0, 23, 2), yticks=np.arange(0, 21, 5),
             xlabel='One round (requests)', ylabel='Up to three rounds (requests)')
    axis.grid(axis='y')
    axis.plot([0, 22], [0, 22], color=SLATE, ls=DASH, lw=.84)
    axis.fill_between([0, 22], [0, 22], [0, 0], color=LIGHT, zorder=0)
    sizes = [2.4, 3.2, 4.1, 5.15, 6.6]
    limits = [1, 5, 15, 31, 256]
    assert counts.loc[counts.windows > 31, 'windows'].tolist() == [256]
    for entry in counts.itertuples():
        excess = entry.cost > entry.single_cost
        color = COPPER if excess else (INK if entry.cost == entry.single_cost else BLUE)
        diameter = sizes[np.searchsorted(limits, entry.windows)]
        axis.plot(entry.single_cost, entry.cost, '^' if excess else 'o', color=color, mew=.35,
                  mec='white', ms=diameter * np.sqrt(np.pi/2) if excess else diameter, clip_on=False)
    axis.text(1.15, 20.3, 'Windows', va='center', fontweight='bold', backgroundcolor='white')
    for location, scale, label in zip([1.7, 4.2, 7, 10.1, 13.2], sizes, ['1', '2–5', '6–15', '16–31', '256']):
        axis.plot(location, 18.1, 'o', color=BLUE, ms=scale, mew=.35, mec='white')
        axis.text(location, 16.1, label, va='center', ha='center', fontsize=8)
    output(figure, 'requests')


def forecasts():
    data = pd.read_csv(OUT / 'forecasts' / 'verification.csv')
    runs = data[data.model != 'transition'].groupby(['model', 'seed']).sum(numeric_only=True)
    assert runs.common_decision.min() == 1251 and runs.common_decision.max() == 1256
    assert runs.decision.min() == 1186 and runs.decision.max() == 1242
    runs[['decision', 'common_decision', 'winner', 'common_winner']].to_csv(OUT / 'forecast_comparison.csv')
    names = {'amplifier': 'Amplifier', 'xpatch': 'xPatch', 'patchmlp': 'PatchMLP', 'duet': 'DUET', 'timekan': 'TimeKAN'}
    ordered = runs.groupby(level='model').decision.mean().sort_values().index
    figure, axis = panel(1.91, left=.21, right=.954, bottom=.224, top=.849)
    locations = np.arange(5)[::-1]
    axis.set(xlim=(1180, 1260), ylim=(-.53, 4.6), xticks=np.arange(1180, 1261, 20),
             xlabel='Decision certificate requests')
    axis.set_yticks(locations, [names[key] for key in ordered])
    axis.grid(axis='x')
    axis.tick_params(axis='y', length=0, pad=5)
    axis.spines['left'].set_visible(False)
    for location in locations:
        axis.hlines(location, 1180, 1260, color=LIGHT, lw=1.05, zorder=0)
    for field, color, symbol, name in [('decision', BLUE, 'o', 'Own plan'),
                                      ('common_decision', COPPER, 's', 'Common plan')]:
        values = runs[field].unstack('seed').reindex(ordered)
        grouped_intervals(axis, values, locations, color, symbol, name)
    top_legend(axis, 2, 1.055, handlelength=1.0, columnspacing=1.4)
    output(figure, 'forecasts')


def weather():
    table = pd.read_csv(OUT / 'contact.csv').pivot(index=['period', 'start'], columns='mode', values='lower')
    table['service'] = table[['ceil', 'floor']].min(axis=1)
    table = table.sort_values(['service', 'snapshot']).reset_index()
    table['rank'] = np.arange(1, len(table) + 1)
    assert (table.service.sum(), table.snapshot.sum(), table.service.gt(0).sum()) == (1935, 3800, 34)
    table.to_csv(OUT / 'service_comparison.csv', index=False)
    changed = table[table.service != table.snapshot]
    figure, axis = panel(2.04, left=.168, right=.979, top=.851, bottom=.216)
    axis.set_yscale('function', functions=(lambda values: np.sign(values)*np.sqrt(np.abs(values)),
                                           lambda values: values*np.abs(values)))
    axis.set(xlim=(0, 43), ylim=(-372, 563), xticks=[1, 10, 20, 30, 42], yticks=[-300, -100, -25, 0, 25, 100, 300, 500],
             xlabel='Switches ranked by service bound', ylabel='Gain, lower bound (s)')
    axis.axhspan(-372, 0, color=SOFT, alpha=.65, zorder=0)
    axis.grid(axis='y')
    axis.axhline(0, color=SLATE, lw=.7)
    axis.vlines(changed['rank'], changed.service, changed.snapshot, lw=.8, color=SLATE)
    axis.plot(changed['rank'], changed.snapshot, '_', color=INK, ms=3.95, mew=1.0)
    for negative, color, symbol in [(False, BLUE, 'o'), (True, COPPER, 'v')]:
        group = table[table.service.lt(0) == negative]
        axis.plot(group['rank'], group.service, symbol, color=color, ms=3.1 if not negative else 4.1, mew=.3)
    marks = [Line2D([], [], ls='none', marker=symbol, color=color, ms=4.1, mfc=fill, mew=.8)
             for symbol, color, fill in [('_', INK, INK), ('o', BLUE, BLUE), ('v', COPPER, COPPER)]]
    top_legend(axis, 3, 1.065, handles=marks, labels=['Snapshot', 'Service ≥ 0', 'Service < 0'], handlelength=.9)
    output(figure, 'weather')

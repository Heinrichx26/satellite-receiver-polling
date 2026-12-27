import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from tmc_chart_style import BLUE, COPPER, INK, OUT, PALE, SLATE, exact_boundaries, output, panel, policies, top_legend
from tmc_outcome_figures import forecasts, requests, weather
from tmc_pass_figures import opportunities, pass_example, timing


def performance():
    table = policies()
    intervals = pd.read_csv(OUT / 'policy_intervals.csv')
    records = pd.read_csv(OUT / 'policy_windows.csv')
    multiple = records.slots.ge(2).groupby(records.seconds).sum().loc[table.seconds].to_numpy()
    assert multiple.tolist() == [627, 619, 597, 510, 377, 246, 119, 0]
    figure, axes = plt.subplots(1, 3, figsize=(7.16, 1.93))
    figure.subplots_adjust(left=.061, right=.982, top=.824, bottom=.218, wspace=.34)
    for axis, title in zip(axes, ['(a) Feasible windows', '(b) Requests saved (%)', '(c) Guaranteed gain (s)']):
        axis.grid(axis='y')
        axis.set_title(title, loc='left', fontsize=8.85, pad=5.6, fontweight='bold')
        axis.set_xscale('function', functions=(np.sqrt, np.square))
        axis.set_xticks(table.seconds)
        axis.set_xlim(.23, 164)
        axis.tick_params(axis='x', labelsize=7.9)
        axis.set_xlabel('Round duration (s)')
    first, middle, last = axes
    first.set(ylim=(-30, 692), yticks=[0, 200, 400, 600])
    first.fill_between(table.seconds, multiple, table.eligible, color=PALE, lw=0, zorder=0)
    first.plot(table.seconds, table.eligible, 'o-', color=BLUE, ms=3.45, mew=.7)
    first.plot(table.seconds, multiple, 's--', color=INK, mfc='white', ms=3.35, mew=.8)
    first.text(157, 641, 'At least one slot', color=BLUE, ha='right', fontsize=8.2)
    first.text(2, 124, 'At least two slots', color=INK, fontsize=8.2)
    middle.set(ylim=(-4, 83), yticks=[0, 20, 40, 60, 80])
    for tag, name, style, color in [('mozi', 'Mozi', 'o-', BLUE), ('transfer', 'Flying Laptop', 's--', COPPER)]:
        sample = intervals[intervals.period == tag]
        middle.fill_between(sample.seconds, 100*sample.low7, 100*sample.high7, color=color,
                            alpha=.22 if tag == 'mozi' else .125, lw=0)
        middle.plot(sample.seconds, 100*sample.relative, style, color=color, ms=3.4, lw=1.18, mew=.75,
                    mfc='white' if tag == 'transfer' else color, label=name)
    middle.legend(loc='upper right', bbox_to_anchor=(1, 1.015), frameon=True, framealpha=1, edgecolor='none')
    last.set(ylim=(-180, 4220), yticks=[0, 1000, 2000, 3000, 4000])
    last.plot(table.seconds, table.gain, 'o-', color=BLUE, ms=3.45, mew=.7)
    last.plot(table.seconds, table.loss, '^--', color=COPPER, mfc='white', ms=3.8, mew=.83)
    last.text(157, 3440, 'As received', color=BLUE, ha='right', fontsize=8.2)
    last.text(2.5, 1240, 'One reply lost', color=COPPER, fontsize=8.2)
    output(figure, 'rounds')


def overhead():
    table = policies()
    rows = []
    figure, axis = panel(2.06, left=.143, right=.968, top=.85, bottom=.205)
    labels = ['Three', 'Two', 'One']
    colors = [BLUE, PALE, 'white']
    edges = [BLUE, SLATE, SLATE]
    patterns = [None, None, '////']
    for position, row in enumerate(table.itertuples()):
        upper, lower = exact_boundaries(row)
        rows.append((row.seconds, lower, upper))
        for index, (left, right) in enumerate([(0, lower), (lower, upper), (upper, 60)]):
            if right > left:
                axis.barh(position, right-left, left=left, height=.72, color=colors[index],
                          edgecolor=edges[index], hatch=patterns[index], lw=.47, clip_on=False)
    pd.DataFrame(rows, columns=['seconds','three_to_two','two_to_one']).to_csv(OUT / 'setup_boundaries.csv', index=False)
    axis.set(xlim=(0, 60), ylim=(7.62, -.62), xticks=np.arange(0, 61, 10), ylabel='Round duration (s)',
             xlabel='Setup cost per round (request units)')
    axis.set_yticks(np.arange(len(table)), table.seconds)
    axis.tick_params(axis='y', length=0, pad=3)
    axis.spines['left'].set_visible(False)
    marks = [Patch(facecolor=fill, edgecolor=edge, hatch=hatch, lw=.62)
             for fill, edge, hatch in zip(colors, edges, patterns)]
    top_legend(axis, 3, 1.047, handles=marks, labels=labels, handlelength=1.24, columnspacing=1.85)
    output(figure, 'overhead')


def alternatives():
    sample = policies().query('seconds == 5').iloc[0]
    widths = [1, 2, 4, 8, 0]
    adaptive = np.array([sample[f'plans{width}'] for width in widths])
    single = np.array([sample[f'plans{width}_single'] for width in widths])
    saving = (1 - adaptive / single) * 100
    flexible = pd.read_csv(OUT / 'flexible.csv').query('seconds == 5')
    upper = (1 - np.array([sample.floor, flexible.minimum.sum()]) / single[[0, -1]]) * 100
    assert (upper >= saving[[0, -1]]).all() and saving[-1] < 0
    figure, axis = panel(1.88, left=.148, right=.96, bottom=.227, top=.912)
    axis.set(xlim=(-4, 81), ylim=(-.57, 4.56), ylabel='Allowed plans', xticks=[0, 20, 40, 60, 80],
             xlabel='Requests saved relative to one round (%)')
    axis.set_yticks(np.arange(5)[::-1], ['1', '2', '4', '8', 'All'])
    axis.tick_params(axis='y', length=0)
    axis.spines['left'].set_visible(False)
    axis.grid(axis='x')
    axis.axvline(0, color=INK, lw=.58)
    bound = {4: upper[0], 0: upper[1]}
    for position, pct in zip(np.arange(5)[::-1], saving):
        color = BLUE if pct > 0 else COPPER
        axis.hlines(position, 0, pct, color=color, lw=1.92)
        axis.plot(pct, position, 'o' if pct > 0 else 'v', color=color, ms=4.8, mew=.35)
        if position in bound:
            axis.vlines(bound[position], position-.28, position+.28, color=INK, lw=1.18)
        axis.text(bound.get(position, pct)+2.55, position, f'{pct:.1f}'.replace('-', '−'),
                  va='center', color=color, bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .65})
    output(figure, 'plans')


if __name__ == '__main__':
    pass_example()
    opportunities()
    timing()
    requests()
    forecasts()
    weather()
    performance()
    overhead()
    alternatives()

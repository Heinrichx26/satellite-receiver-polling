import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tmc_chart_style import BLUE, COLUMN, COPPER, DASH, INK, LIGHT, OUT, PALE, RAW, SKY, SLATE, output, panel, top_legend, traces


def pass_elevations():
    start = pd.Timestamp('2026-03-25 07:42:10')
    folder = RAW / 'flying'
    pairs = pd.read_parquet(folder / 'passes_5_10.parquet')
    pairs = pairs.loc[pairs.start == start]
    assert pairs.issued.nunique() == 1
    issued = pairs.issued.iloc[0]
    orbit = folder / f'orbit-{issued.date()}.json'
    if not orbit.exists():
        elevation = pd.read_csv(OUT / 'pass_elevations.csv', index_col='elapsed_s')
        return elevation, pairs.loc[pairs.left == 'BOS'].set_index('right')
    from sky_orbit import positions, reports
    record = json.loads(orbit.read_text())
    assert pd.Timestamp(record['issued']).tz_localize(None) == issued
    codes = ['BOS', 'LGA', 'BWI', 'JFK', 'EWR']
    assert all((RAW / (code + '-metar.gz')).is_file() for code in codes)
    sites = [reports(code)[0] for code in codes]
    _, sine, dark, _ = positions(start.normalize(), sites, 5, record)
    times = np.arange(-75, 476, 5)
    sample = (times + int((start-start.normalize()).total_seconds())) // 5
    assert dark[sample].all()
    elevation = pd.DataFrame(np.degrees(np.arcsin(sine[sample])), index=times, columns=codes)
    links = pairs.loc[pairs.left == 'BOS'].set_index('right')
    for partner, seconds in zip(codes[1:], (390, 325, 395, 385)):
        actual = elevation[(elevation.BOS >= 10) & (elevation[partner] >= 10)].index
        row = links.loc[partner]
        assert row.seconds == seconds
        np.testing.assert_array_equal(actual, np.arange(row.begin_s, row.begin_s + seconds, 5))
    records = pd.read_parquet(folder / 'arrivals.parquet')
    weather = records[records.epoch == start.floor('5min')].set_index('code')
    assert weather.loc[codes, 'cover'].tolist() == [0, 0, 3, -1, -1]
    replay = pd.read_csv(OUT / 'contact.csv', parse_dates=['start'])
    decision = replay[(replay.start == start) & (replay['mode'] == 'snapshot')].iloc[0]
    assert (decision.passive, decision.selected, decision.gain) == ('BOS BWI', 'BOS LGA', 390)
    elevation.to_csv(OUT / 'pass_elevations.csv', index_label='elapsed_s', float_format='%.6f')
    return elevation, links


def pass_example():
    elevation, links = pass_elevations()
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 2.19), sharex=True,
                                        gridspec_kw={'height_ratios': (3.15, 1.14)})
    figure.subplots_adjust(left=.147, right=.98, top=.857, bottom=.196, hspace=.06)
    top.set(xlim=(-75, 475), ylim=(0, 40), yticks=[0, 10, 20, 30, 40], ylabel='Elevation (degrees)')
    top.grid(axis='y')
    top.spines['bottom'].set_visible(False)
    top.tick_params(axis='x', bottom=False)
    top.axhspan(0, 10, color=LIGHT, zorder=0)
    top.axhline(10, lw=.75, ls=(0, (2, 2)), color=SLATE)
    for key, color, style, name in [('BOS', INK, '-', 'Boston'), ('LGA', BLUE, (0, (5, 1.6)), 'LaGuardia'),
                                    ('BWI', COPPER, (0, (1.3, 1.3)), 'Baltimore')]:
        top.plot(elevation.index, elevation[key], color=color, ls=style, lw=1.45, label=name)
    top_legend(top, 3, 1.07, handlelength=1.85)
    bottom.set(ylim=(-.55, 1.6), yticks=[], xlabel='Time from window start (s)', xticks=np.arange(0, 451, 100))
    bottom.spines['left'].set_visible(False)
    for partner, position, color, fill, name in [('LGA', 1, BLUE, BLUE, 'LaGuardia (switch)'),
                                                 ('BWI', 0, COPPER, 'white', 'Baltimore (plan)')]:
        row = links.loc[partner]
        middle = row.begin_s + row.seconds / 2
        for side in [row.begin_s, row.begin_s + row.seconds]:
            top.vlines(side, 0, 10, color=color, lw=.7, ls=(0, (2, 1.5)))
            top.plot(side, 10, 'o' if position else 's', color=color, ms=3.1, mew=.8,
                     mfc=color if position else 'white', zorder=4)
        bottom.barh(position, row.seconds, left=row.begin_s, height=.84, facecolor=fill, edgecolor=color, lw=.78)
        bottom.text(middle, position, f'{name}   {int(row.seconds)} s', ha='center', va='center',
                    fontsize=8.1, color='white' if position else COPPER)
    output(figure, 'pass')


def opportunities():
    windows = traces()
    figure, axis = panel(1.76, left=.158, right=.976, bottom=.24, top=.946)
    axis.set(xlim=(0, 235), ylim=(0, 103), xticks=np.arange(0, 231, 50), yticks=np.arange(0, 101, 25),
             xlabel='Candidate pairs per window', ylabel='Windows above count (%)')
    axis.grid(axis='y')
    records = []
    for tag, folder, name, color, style in [('mozi', RAW, 'Mozi', BLUE, '-'),
                                            ('transfer', RAW / 'flying', 'Flying Laptop', COPPER, DASH)]:
        pairs = pd.read_parquet(folder / 'passes_5_10.parquet')
        subset = windows[windows.period == tag]
        counts = pairs[pairs.region == 'US'].groupby('start').size().loc[subset.start]
        assert len(counts) == len(subset) and counts.sum() == (22323 if tag == 'mozi' else 20201)
        records.append(counts.rename('pairs').to_frame().assign(period=tag))
        cutoffs = np.arange(counts.max() + 1)
        tail = np.mean(counts.values[:, None] > cutoffs, axis=0)
        axis.step(cutoffs, 100 * tail, where='post', color=color, ls=style, label=name)
        axis.plot(100, 100 * tail[100], 'o' if tag=='mozi' else 's', color=color, ms=3.9,
                  mfc=color if tag=='mozi' else 'white', mew=1)
    axis.legend(loc='upper right', bbox_to_anchor=(.987, .95), frameon=True, framealpha=1, edgecolor='none')
    pd.concat(records).to_csv(OUT / 'pairs_per_window.csv')
    output(figure, 'opportunities')


def timing():
    passive = pd.concat([pd.read_csv(SKY / (tag + '_passive.csv'), parse_dates=['start']) for tag in ('mozi', 'transfer')])
    joint = passive.merge(traces(), on=['start', 'period'], validate='one_to_one')
    assert len(joint) == 638 and joint.complete.le(joint.settled).all()
    cuts = np.sort(np.append(np.arange(0, 301, 30), 132))
    group = joint.groupby(pd.cut(joint.span, cuts, right=False), observed=True)
    total = group[['settled', 'complete', 'single_cost', 'cost', 'gain', 'eligible']].sum().assign(windows=group.size())
    assert total.windows.sum() == 638 and total.iloc[:5].single_cost.sum() == 2962
    total.to_csv(OUT / 'deadline_rates.csv')
    mean = total.div(total.windows, axis=0)
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 2.47), sharex=True)
    figure.subplots_adjust(left=.151, right=.962, top=.958, bottom=.174, hspace=.17)
    for axis in (top, bottom):
        axis.grid(axis='y')
        axis.set(xlim=(0, 300), xticks=np.arange(0, 301, 60))
        axis.axvline(132, ls=(0, (3, 2)), color=INK, lw=.85, zorder=4)
    top.stairs(100 * mean.settled, cuts, baseline=100 * mean.complete, fill=True, color=PALE,
               edgecolor=BLUE, lw=.74, label='Partial reports')
    top.stairs(100 * mean.complete, cuts, fill=True, color=BLUE, edgecolor=BLUE, lw=.74, label='All reports')
    top.set(ylim=(0, 83), yticks=[0, 20, 40, 60, 80], ylabel='Settled windows (%)')
    top.legend(loc='upper left', bbox_to_anchor=(.016, .97), handlelength=1.1, frameon=True, framealpha=1, edgecolor='none')
    top.text(123, 13, '132 s', ha='right', va='center')
    for key, color, style in [('single_cost', SLATE, DASH), ('cost', BLUE, '-')]:
        bottom.stairs(mean[key], cuts, color=color, lw=1.35, ls=style, baseline=None)
    bottom.set(ylim=(0, 12), yticks=[0, 4, 8, 12], ylabel='Mean requests', xlabel='Observation to deadline (s)')
    bottom.text(192, 9.5, 'One round', va='center', color=SLATE)
    bottom.plot([165, 187], [9.5, 9.5], color=SLATE, ls=DASH)
    bottom.text(192, 6.5, 'Up to three', va='center', color=BLUE)
    bottom.plot([165, 187], [6.5, 6.5], color=BLUE)
    output(figure, 'deadlines')

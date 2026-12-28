import argparse

import numpy as np
import pandas as pd

from tmc_reporting_replay import LASER, OUT, european, summarize


RULES = ['predicted', 'pair', 'plan', 'longest', 'predicted_hybrid', 'predicted_fanout', 'predicted_charged', 'gated']


def feasible(frame, slot):
    part = frame[frame.span >= slot].copy()
    single = part.span < 2*slot
    part['two'] = ~single
    for field in RULES:
        part.loc[single, field] = part.loc[single, 'one']
    for field in ['protected', 'worst']:
        part.loc[single, field] = 2*part.loc[single, 'one']
    for rule in ['plan', 'longest', 'pair', 'predicted']:
        for suffix in ['reserved', 'flags', 'second', 'recipients', 'polls']:
            part.loc[single, rule + '_' + suffix] = 0
        for suffix in ['initial', 'uplink', 'charged', 'fanout', 'hybrid']:
            part.loc[single, rule + '_' + suffix] = part.loc[single, 'one']
    part.loc[single, ['cache_second', 'cache_flags', 'admit', 'bound', 'cache_bound',
                      'shared_split', 'shared_saving', 'override']] = 0
    for field in ['shared', 'adaptive']:
        part.loc[single, field] = part.loc[single, 'one']
    for field in ['cache_initial', 'cache_feedback', 'cache_select', 'cache_paid']:
        part.loc[single, field] = part.loc[single, 'filtered']
    part.loc[single, 'requests'] = part.loc[single, 'essential']
    part.loc[single, 'erasure_checks'] = 1 + 2 * part.loc[single, 'one']
    part.loc[single, 'poll'] = part.loc[single, 'essential'] + part.loc[single, 'both']
    part['assigned'] = part.predicted + part.predicted_reserved
    part['repeat'] = 2*part.predicted
    part['robust_one'] = 2*part.one
    assert (part.predicted == part.predicted_initial + part.predicted_second + part.predicted_flags).all()
    assert (part.one >= part.predicted - part.predicted_flags).all()
    return part


def curve(data):
    grid = np.unique(np.r_[data.span, data.span/2])
    for limit in grid[grid > 0]:
        sample = feasible(data, limit)
        yield dict(slot=limit, windows=len(sample), two=int(sample.two.sum()),
                   **{key:int(sample[key].sum()) for key in ['gain','all_reports','one','predicted','assigned','gated','admit',
                                                           'protected','worst','predicted_flags','filtered','adaptive',
                                                           'override','shared','cache_select','cache_paid']})


def run(full):
    folder = OUT if full else OUT/'reporting_pilot'
    data = pd.read_csv(folder/'reporting.csv', parse_dates=['start'])
    laser = pd.read_csv(folder/'reporting_laser.csv')
    assert data.groupby(['period', 'start']).size().eq(1).all()
    assert laser.groupby(['level', 'start']).size().eq(1).all()
    table = feasible(data, 5)
    transfer = feasible(laser, 5)
    cases = pd.DataFrame(curve(data))
    assert (cases[['windows', 'two', 'gain']].diff().dropna() <= 0).all().all()
    cases.to_csv(folder/'reporting_curve.csv', index=False)
    table.to_csv(folder/'reporting_deadline.csv', index=False)
    summarize(table, full).to_csv(folder/'reporting_timed_intervals.csv', index=False)
    level_table(transfer, folder, 'reporting_levels')
    print(len(cases), 'breakpoints;', len(table), 'eligible,', int(table.two.sum()), 'two stages')
    print(table.groupby('period')[['one','predicted','assigned','gated','admit','protected','worst','gain']].sum())


def level_table(transfer, folder, stem):
    results = []
    for label, subset in [('all', transfer), ('isolated', transfer[transfer.isolated]),
                          ('small', transfer[transfer.sites <= 4]), ('larger', transfer[transfer.sites > 4])]:
        groups = subset.groupby('level')
        totals = groups[['all_reports','one','predicted','predicted_fanout','assigned','gated','admit','filtered','changes',
                         'repeat','protected','worst','gain','pair','predicted_charged','predicted_flags',
                         'cache_feedback','cache_flags','cache_select','cache_paid','shared','override','adaptive']].sum()
        totals['windows'] = groups.size()
        totals['subset'] = label
        results.append(totals.reset_index())
    pd.concat(results).to_csv(folder/(stem+'.csv'), index=False)
    print(results[0].eval('1 - predicted/one').agg(['min','median','max']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--transfer', action='store_true')
    args = parser.parse_args()
    if args.transfer:
        folder = OUT if args.all else OUT/'reporting_pilot'
        folder.mkdir(parents=True, exist_ok=True)
        sample = pd.DataFrame(european(args.all, LASER/'flying'))
        sample['isolated'] = ~sample.duplicated(['level', 'epoch'], keep=False)
        sample.to_csv(folder/'reporting_flying.csv', index=False)
        level_table(feasible(sample, 5), folder, 'reporting_flying_levels')
    else:
        run(args.all)

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from sky_guard import switch
from tmc_reporting_replay import BASE, OUT, SPLIT, american, estimate
from tmc_split import input_witness, instance
from tmc_terminal import report_masks


def availability():
    train = pd.read_parquet(BASE/'surface.parquet').asfreq('5min')
    train = train[train.index < SPLIT.floor('D')]
    previous = train.shift()
    components = {}
    for state, condition in enumerate([previous.ge(3), previous.lt(3), previous.isna()]):
        condition = condition.iloc[1:]
        components[state+3] = (1+(train.iloc[1:].notna() & condition).sum())/(2+condition.sum())
    return estimate().join(pd.DataFrame(components))


def verify(edges, values, previous, cached, prior, live, known):
    case = instance(edges, values, previous, cached, prior[:,:3])
    present = prior[np.arange(len(prior)),3+np.where(cached,previous.astype(int),2)]
    ternary = np.column_stack((present*case.forecast,present*(1-case.forecast)))
    _, gain = switch(edges, case.duration, case.plan, known, live)
    bounds = {}
    for column, menu in [('floor', (case.plan,)), ('backup_floor', (case.plan, 0)), ('menu_floor', (0, *edges))]:
        roles = report_masks(edges, case.duration, menu, (1 << len(previous))-1, 0, 0)
        floor, first = input_witness(edges, case.duration, menu, roles, live, known)
        assert case.play(first, live, known, menu, roles) == (floor, floor, floor, floor, 0, 0)
        bounds[column] = floor
        bounds[column.replace('floor', 'one')] = case.play(roles, live, known, menu, roles)[0]
    assert bounds['floor'] <= bounds['backup_floor'] <= bounds['menu_floor']
    floor = bounds['floor']
    plans = (case.plan, 0)
    roles = report_masks(edges, case.duration, plans, (1 << len(previous))-1, 0, 0)
    expanded = replace(case, wins=roles[0], fails=roles[1], higher=len(edges))
    confirmed, duration = switch(edges, case.duration, 0, known, live)
    result = dict(plan=case.plan, gain=gain, **bounds, confirmed=confirmed, seconds=duration)
    for key, grouped in [('station', True), ('outcome', False)]:
        offer, cost, stats = expanded.optimize(0, grouped=grouped)
        result[key] = case.play(offer, live, known, plans, roles)[0]
        result[key+'_expected'] = cost
        assert result[key] >= floor and result[key] >= 2 * bool(confirmed)
        for prefix, task, menu, signs in [('fixed', case, (case.plan,), (case.wins,case.fails)),
                                            ('backup', expanded, plans, roles)]:
            name = prefix+'_'+key
            policy, price, stats = task.optimize(0,grouped=grouped,prior=ternary)
            result[name] = task.play(policy,live,known,menu,signs)[0]
            result[name+'_expected'] = price
            assert result[name] >= floor
    for prefix in ['', 'fixed_', 'backup_']:
        assert result[prefix+'outcome_expected'] <= result[prefix+'station_expected']+1e-8
    return result


def run(full):
    records = pd.DataFrame(american(full, verify, availability()))
    data = records.loc[records.span >= 5].copy()
    single = data.span < 10
    for prefix in ['', 'backup_', 'menu_']:
        data.loc[single, prefix+'floor'] = data.loc[single, prefix+'one']
    for prefix in ['', 'fixed_', 'backup_']:
        for key in ['station','outcome']:
            data.loc[single, prefix+key] = data.loc[single, 'one' if prefix == 'fixed_' else 'backup_one']
    folder = OUT if full else OUT/'split_pilot'
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder/'split_service.csv', index=False, float_format='%.12g')
    print(data.groupby('period')[['floor','one','backup_one','station','outcome','fixed_station','fixed_outcome',
                                  'backup_station','backup_outcome']].sum().T)
    print(data.groupby([data.gain.gt(0),data.confirmed.gt(0)])[['one','backup_one','station','outcome']].sum())
    print('windows with confirmed pair:',data.confirmed.gt(0).sum())
    print(data[['floor','backup_floor','menu_floor','one','backup_one','menu_one']].sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    run(parser.parse_args().all)

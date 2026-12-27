import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from sky_adaptive import union
from sky_archive import BASE
from sky_choice import vertices
from sky_commit import samples, trace
from sky_guard import switch
from sky_margin import essential
from sky_predict import estimate
from sky_projection import state_of
from sky_summary import paired
from tmc_replay import DEST
from tmc_testscores import select


def compare(edges, values, current, previous, deadline, transitions, record):
    duration = dict(zip(edges, map(int, values)))
    duration[0] = 0
    universe = union(edges)
    known = state_of(current[2].available.values)
    observed = current[2].cover.values < 3
    passed = state_of(observed) & known
    prior = previous[2].cover.values < 3
    left, right = np.array([vertices(edge) for edge in edges]).T

    @lru_cache(None)
    def state(stage):
        moment = deadline - stage * record.seconds
        delivered = current[-1] <= moment
        history = np.where(previous[-1] <= moment, prior.astype(int), 2)
        estimates = transitions[np.arange(len(history)), history]
        probability = np.where(delivered, observed, estimates)
        scores = values * probability[left] * probability[right]
        return state_of(delivered), edges[scores.argmax()] if scores.max() > 0 else 0, estimates

    pushed, launch, _ = state(1)
    final, baseline, _ = state(0)
    target = switch(edges, duration, baseline, known, passed)
    assert target[1] == record.gain

    @lru_cache(None)
    def batch(stage, queried, rule, variant):
        available, provisional, estimates = state(stage)
        free = universe & ~(available | queried)
        yes = passed & ~free
        no = (known & ~free) & ~yes
        chosen = select(edges, duration, provisional, free, yes, no, estimates, rule, variant)
        assert not chosen & ~free
        if variant != 'one':
            positive = state_of(estimates >= .5) & chosen
            assert not essential(edges, duration, provisional, free ^ chosen, yes | positive, no | (chosen ^ positive))
        return chosen

    for rule in ['split', 'cut']:
        for variant in ['one', 'batch', 'trim']:
            queried = rounds = 0
            for stage in range(min(3, int(record.deferred)), 1, -1):
                chosen = batch(stage, queried, rule, variant)
                if not chosen:
                    break
                queried |= chosen
                rounds += 1
            free = universe & ~(pushed | queried)
            ask = essential(edges, duration, launch, free, passed & ~free, known & ~passed & ~free)
            evidence = final | (known & (queried | ask))
            actual = switch(edges, duration, baseline, evidence, passed & evidence)
            assert switch(edges, duration, launch, known, passed) == switch(edges, duration, launch, evidence, passed & evidence)
            assert actual == target
            total = (queried | ask).bit_count()
            assert total >= record.floor
            yield dict(rule=rule, variant=variant, requests=total, early=queried.bit_count(), rounds=rounds+bool(ask),
                       gain=actual[1], reference=record.cost, lower=record.floor)


def evaluate(full):
    windows = pd.read_csv(DEST / 'policy_windows.csv', parse_dates=['start']).query('seconds == 5 and eligible == 1')
    rates = estimate()
    results = []
    for period, folder in [('mozi', BASE), ('transfer', BASE / 'flying')]:
        sample = windows[windows.period == period]
        if not full:
            sample = pd.concat([sample.head(8), sample.nlargest(3, 'early'), sample.nlargest(3, 'gain')]).drop_duplicates('start')
        records = {row.start:row for row in sample.itertuples()}
        for start, metric, names, edges, due, history, pairs in trace(True, folder):
            if metric != 'seconds' or start not in records:
                continue
            current, previous, _ = samples(history, min(due), 'received')
            for value in compare(edges, pairs.seconds.values, current, previous, min(due), rates.loc[names].values, records[start]):
                results.append(dict(period=period, start=start, seconds=5, **value))
            del records[start]
            if not records:
                break
        assert not records
    table = pd.DataFrame(results)
    assert len(table) == 6 * len(windows) if full else len(table) > 0
    assert not table.duplicated(['period','start','rule','variant']).any()
    print(table.groupby(['rule','variant'])[['requests','early','rounds','gain','reference','lower']].sum().to_string())
    table.to_csv(DEST / ('testing.csv' if full else 'testing_smoke.csv'), index=False)
    if full:
        intervals = []
        for (rule, variant, period), group in table.groupby(['rule','variant','period']):
            stats = paired(group.assign(metric='seconds'), 'reference', 'requests', 10000, True)
            intervals.append(dict(rule=rule,variant=variant,period=period,**stats))
        pd.DataFrame(intervals).to_csv(DEST/'test_intervals.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    evaluate(parser.parse_args().all)

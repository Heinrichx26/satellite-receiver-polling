import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from sky_adaptive import union
from sky_archive import BASE
from sky_certificate import cover
from sky_choice import vertices
from sky_commit import samples, trace
from sky_guard import switch
from sky_margin import essential
from sky_predict import estimate
from sky_projection import state_of
from tmc_floor import certificate
from tmc_replay import DEST


def matching_cover(forced, edges, prune=True):
    neighbors = defaultdict(list)
    chosen = forced
    order = []
    for left, right in edges:
        pair = (1 << left) | (1 << right)
        if pair & forced:
            continue
        neighbors[left].append(right)
        neighbors[right].append(left)
        if not pair & chosen:
            chosen |= pair
            order.extend([left, right])
    if prune:
        for site in reversed(order):
            if all(chosen & (1 << other) for other in neighbors[site]):
                chosen ^= 1 << site
    return chosen


def compare(edges, values, current, previous, deadline, probabilities, record):
    universe = union(edges)
    duration = dict(zip(edges, map(int,values)))
    duration[0] = 0
    actual = current[2].cover.values < 3
    known = state_of(current[2].available.values)
    passed = state_of(actual) & known
    prior = previous[2].cover.values < 3
    left, right = np.array([vertices(edge) for edge in edges]).T

    def plan(moment):
        pushed = current[-1] <= moment
        lag = np.where(previous[-1] <= moment, prior.astype(int), 2)
        probability = probabilities[np.arange(len(prior)),lag]
        scores = np.where(pushed, actual, probability)
        weights = values*scores[left]*scores[right]
        return state_of(pushed), state_of(probability>=.5), edges[weights.argmax()] if weights.max()>0 else 0

    latest, _, planned = plan(deadline-record.seconds)
    final, _, baseline = plan(deadline)
    target = switch(edges,duration,baseline,known,passed)
    assert target[1]==record.gain
    output = {}
    for policy in ['exact','matching','trimmed']:
        queried = batches = 0
        for stage in range(min(3,int(record.deferred)),1,-1):
            pushed, predicted, provisional = plan(deadline-stage*record.seconds)
            free = universe & ~(pushed | queried)
            positive = (passed & ~free) | (predicted & free)
            negative = (known | free) & ~positive
            arguments = (edges,duration,provisional,free,positive,negative)
            reference = certificate(*arguments,solve=cover)
            if policy=='exact':
                batch = reference
            else:
                batch = certificate(*arguments,solve=lambda forced, pairs:matching_cover(forced,pairs,policy=='trimmed'))
                assert reference.bit_count() <= batch.bit_count() <= 2*reference.bit_count()
            assert not (batch & ~free)
            assert not essential(edges,duration,provisional,free & ~batch,positive & (~free | batch),negative & (~free | batch))
            if not batch:
                break
            queried |= batch
            batches += 1
        observed = latest | (queried & known)
        ask = essential(edges,duration,planned,universe & ~(latest | queried),observed & passed,observed & ~passed)
        observed = final | ((queried | ask) & known)
        assert switch(edges,duration,baseline,observed,observed & passed)==target
        output[policy] = (queried | ask).bit_count()
        output[policy+'_early'] = queried.bit_count()
        output[policy+'_rounds'] = batches+bool(ask)
        assert output[policy]>=record.floor
    assert output['exact']==record.cost
    return output


def run(full):
    rows = []
    prior = estimate()
    windows = pd.read_csv(DEST/'policy_windows.csv',parse_dates=['start']).query('eligible==1')
    for period,folder in [('mozi',BASE),('transfer',BASE/'flying')]:
        periods = windows[windows.period==period]
        if not full:
            keep = periods.query('seconds==5 and early>0').head(12).start
            periods = periods[periods.start.isin(keep)]
        batches = dict(list(periods.groupby('start')))
        for start, metric, names, edges, due, history, pairs in trace(True,folder):
            if metric!='seconds' or start not in batches:
                continue
            current, previous, _ = samples(history,min(due),'received')
            probabilities = prior.loc[names].values
            for record in batches[start].itertuples():
                result = compare(edges,pairs.seconds.values,current,previous,min(due),probabilities,record)
                rows.append(dict(period=period,start=start,seconds=record.seconds,**result))
    result = pd.DataFrame(rows)
    assert len(result)==len(windows) if full else len(result)>0
    print(result.groupby('seconds').sum(numeric_only=True).to_string())
    print('request differences', (result.trimmed-result.exact).value_counts().to_dict())
    result.to_csv(DEST/('covers.csv' if full else 'covers_smoke.csv'), index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    run(parser.parse_args().all)

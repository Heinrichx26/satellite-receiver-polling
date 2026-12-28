import argparse
import json
from itertools import islice

import numpy as np
import pandas as pd

from sky_archive import BASE, ROOT
from sky_choice import vertices
from sky_commit import samples, trace
from sky_evidence import lifetime
from sky_guard import switch
from sky_imagery import SPLIT
from sky_predict import estimate
from sky_projection import state_of
from sky_summary import paired
from tmc_assignment import expected_saving, public_schedule
from tmc_feedback import cached_feedback, expected_changes, groups, report, verify_feedback
from tmc_terminal import menu_batch
from tmc_repair import evaluate_protection, exhaustive


OUT = ROOT/'results/tmc'
LASER = ROOT/'data/tmc/laser'


def record(edges, values, previous, cached, prior, live, known):
    size = len(prior)
    sites = (1 << size) - 1
    duration = dict(zip(edges, map(int, values)))
    duration[0] = 0
    probabilities = prior[np.arange(size), np.where(cached, previous.astype(int), 2)]
    left, right = np.array([vertices(edge) for edge in edges]).T
    plan = edges[np.argmax(values * probabilities[left] * probabilities[right])]
    guess = state_of(probabilities >= .5)
    winners, invalidations, partitions = groups(edges, duration, plan, sites, guess)
    offered = winners | invalidations
    useful = (winners & live) | (invalidations & known & ~live)
    assert switch(edges, duration, plan, useful, useful & live) == switch(edges, duration, plan, known, live)
    gain = switch(edges, duration, plan, known, live)[1]
    prior_known = state_of(cached)
    old = state_of(cached & previous)
    change = (prior_known ^ known) | (old ^ live)
    filtered = ((live ^ old) & winners) | (((known & ~live) ^ (prior_known & ~old)) & invalidations)
    recovered = (prior_known & ~filtered) | (known & filtered)
    corrected = (old & ~filtered) | (live & filtered)
    assert switch(edges, duration, plan, recovered, corrected) == switch(edges, duration, plan, known, live)

    received = (known & change)
    naive = switch(edges, duration, plan, received, received & live)
    different = ((live ^ guess) & winners) | (((known & ~live) ^ ~guess) & invalidations)
    positive = (guess & ~different) | (live & different)
    decoded = (sites & ~different) | (known & different)
    assert switch(edges, duration, plan, decoded, positive) == switch(edges, duration, plan, known, live)
    row = dict(sites=size, edges=len(edges), gain=gain,
               all_reports=known.bit_count(), changes=change.bit_count(), exceptions=different.bit_count(),
               filtered=filtered.bit_count(), naive_misses=int(naive != switch(edges, duration, plan, known, live)),
               naive_gain=naive[1],
               essential=offered.bit_count(), both=(known & offered).bit_count(), one=useful.bit_count())
    for rule, first in partitions.items():
        trial = report(edges, duration, plan, sites, live, known, (winners, invalidations), first)
        for field, value in trial.items():
            row[rule+'_'+field] = value
        row[rule] = trial['initial'] + trial['second'] + trial['flags']
        row[rule+'_uplink'] = trial['initial'] + trial['second']
        if first and first != offered:
            row[rule+'_charged'] = trial['initial'] + trial['second'] + 1
        else:
            row[rule+'_charged'] = row['one']
        row[rule+'_fanout'] = trial['initial'] + trial['second'] + trial['recipients']
        assert trial['initial'] + trial['second'] <= row['one']
    first = partitions['predicted']
    row.update(cached_feedback(edges, duration, plan, (winners, invalidations), first,
                               live, known, old, prior_known))
    assert row['cache_feedback'] <= row['filtered'] + row['cache_flags']
    assert not menu_batch(edges, duration, [plan], sites & ~first, first & guess, first & ~guess)
    match = np.prod([max(probabilities[index], 1-probabilities[index]) for index in vertices(first)])
    roles = (winners, invalidations)
    row['bound'] = expected_saving(roles, offered & ~first, match, probabilities)
    row['admit'] = int(row['predicted_reserved'] and row['bound'] > 1)
    row['gated'] = row['predicted'] + 1 if row['admit'] else row['one']
    shared, saving = public_schedule(edges, duration, plan, roles, partitions['pair'], prior[:, 2], probabilities)
    row['shared'] = row['pair'] if shared else row['one']
    row['shared_split'] = int(shared)
    row['shared_saving'] = saving
    row['override'] = int(row['predicted_reserved'] and row['bound'] > 1 + saving)
    row['adaptive'] = row['predicted'] + 1 if row['override'] else row['shared']
    unreported = expected_changes((winners, invalidations), offered & ~first, old, prior_known, probabilities)
    row['cache_bound'] = float(match * unreported - (1-match))
    for key, fee in [('cache_select', 0), ('cache_paid', 1)]:
        split = row['predicted_reserved'] and row['cache_bound'] > fee
        row[key] = row['cache_feedback'] + fee if split else row['filtered']
    second = menu_batch(edges, duration, [plan], sites & ~first, first & live, first & known & ~live)
    requests = first | second
    answers = requests & known
    assert switch(edges, duration, plan, answers, answers & live) == switch(edges, duration, plan, known, live)
    row.update(evaluate_protection(edges, duration, plan, (winners, invalidations), first, live, known))
    row['poll'] = requests.bit_count() + answers.bit_count()
    row['requests'] = requests.bit_count()
    return row


def american(full, policy=record, priors=None):
    prior = estimate() if priors is None else priors
    cutoff = lifetime()
    seen = set()
    for period, folder in [('mozi', BASE), ('transfer', BASE/'flying')]:
        inputs = (item for item in trace(True, folder) if item[1] == 'seconds' and (period != 'mozi' or item[0] < cutoff))
        for start, _, names, edges, due, history, block in islice(inputs, None if full else 10):
            deadline = int(min(due))
            current, old, _ = samples(history, deadline, 'received')
            stamp = current[1]
            epoch = int(stamp.value//10**9)
            available = current[2].available.values
            live = state_of(available & (current[2].cover.values < 3))
            cached = old[-1] < epoch
            row = policy(edges, block.seconds.values, old[2].cover.values < 3, cached,
                         prior.loc[names].values, live, state_of(available))
            keys = {(stamp, name) for name in names}
            row['reused'] = len(keys & seen)
            seen.update(keys)
            yield dict(period=period, start=start, epoch=stamp, span=deadline-epoch, **row)


def european(full, source=None, policy=record):
    folder = LASER if full or LASER.exists() else LASER.with_name('laser_pilot')
    if source is not None:
        folder = source
    frame = pd.read_parquet(folder/'passes.parquet')
    clouds = pd.read_parquet(folder/'clouds.parquet')
    rises = pd.read_parquet(folder/'rises.parquet').groupby('start').rise.min()
    train = clouds.loc[clouds.index < SPLIT.normalize()].to_numpy()
    cases = []
    for start, block in islice(frame.groupby('start'), None if full else 6):
        stamp = rises[start].floor('h')
        span = int((rises[start] - stamp).total_seconds())
        names = pd.Index(sorted(set(block.left) | set(block.right)))
        indices = clouds.columns.get_indexer(names)
        assert indices.min() >= 0 and stamp >= SPLIT.normalize()
        ordered = block.sort_values('seconds', ascending=False, kind='stable')
        edges = tuple(1 << int(left) | 1 << int(right) for left, right in zip(names.get_indexer(ordered.left), names.get_indexer(ordered.right)))
        now = clouds.loc[stamp].values[indices]
        old = clouds.loc[stamp-pd.Timedelta(hours=1)].values[indices]
        cases.append((start, stamp, span, indices, edges, ordered.seconds.values, now, old))
    for level in (range(100) if full else [0, 50, 99]):
        passed = train <= level
        previous = passed[:-1]
        conditional = [(1 + (passed[1:] & status).sum(axis=0))/(2 + status.sum(axis=0))
                       for status in [~previous, previous]]
        prior = np.array(conditional + [(1 + passed.sum(axis=0))/(2 + len(passed))]).T
        for start, stamp, span, indices, edges, values, now, old in cases:
            row = policy(edges, values, old <= level, np.ones(len(old), dtype=bool), prior[indices],
                         state_of(now <= level), (1 << len(old)) - 1)
            yield dict(level=level, start=start, epoch=stamp, span=span, **row)


def summarize(data, full):
    rows = []
    for period, group in data.groupby('period'):
        comparisons = [(name, 'one') for name in ['predicted', 'predicted_hybrid', 'plan', 'longest',
                                                   'pair', 'poll', 'gated', 'shared', 'adaptive']]
        comparisons += [('adaptive','shared'), ('cache_select','filtered'), ('cache_paid','filtered')]
        for rule, baseline in comparisons:
            result = paired(group.assign(metric='messages'), rule, baseline, 10000 if full else 100, decrease=True)
            rows.append(dict(period=period, **result))
    return pd.DataFrame(rows)


def run(full):
    target = OUT if full else OUT/'reporting_pilot'
    target.mkdir(parents=True, exist_ok=True)
    proofs = verify_feedback(full)
    proofs['repair'] = exhaustive(full)
    print(proofs, flush=True)
    (target/'reporting_checks.json').write_text(json.dumps(proofs, indent=2))
    data = pd.DataFrame(american(full))
    data['isolated'] = ~data.duplicated(['period', 'epoch'], keep=False)
    fields = ['sites', 'all_reports', 'changes', 'exceptions', 'both', 'one', 'predicted', 'predicted_charged',
              'predicted_hybrid', 'predicted_fanout', 'poll', 'plan', 'longest', 'pair', 'gain', 'protected', 'worst']
    print(data.groupby('period')[fields].sum().T, flush=True)
    data.to_csv(target/'reporting.csv', index=False)
    summarize(data, full).to_csv(target/'reporting_intervals.csv', index=False)
    transfer = pd.DataFrame(european(full))
    transfer['isolated'] = ~transfer.duplicated(['level', 'epoch'], keep=False)
    transfer.to_csv(target/'reporting_laser.csv', index=False)
    totals = transfer.groupby('level')[fields].sum()
    print(totals.agg(['min','median','max']).T, flush=True)
    if full:
        assert len(data) == 638 and transfer.level.nunique() == 100


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    run(parser.parse_args().all)

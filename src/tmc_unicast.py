import argparse
from itertools import product
from math import prod

import numpy as np
import pandas as pd

from sky_choice import vertices
from sky_guard import switch
from tmc_dependence import check_extremes, largest_probability
from tmc_reporting_replay import LASER, OUT, american, european
from tmc_terminal import report_masks


def residual(edges, duration, plan, remaining, passed, failed):
    winners, failures = report_masks(edges, duration, [plan], remaining, passed, failed)
    assert not failures and not (remaining & plan)
    return winners


def on_request(edges, duration, plan, roles, first, prior, forecast):
    winners, failures = roles
    remaining = (winners | failures) & ~first
    if not remaining:
        return 0, 0, False, False, False
    indices = vertices(first)
    assert len(indices) <= 4
    needed = np.zeros(len(prior))
    recent = np.zeros(len(prior))
    events = []
    for signs in product((0,1), repeat=len(indices)):
        clear = sum(1 << site for site, sign in zip(indices, signs) if sign)
        probability = prod(prior[site] if sign else 1-prior[site] for site, sign in zip(indices, signs))
        updated = prod(forecast[site] if sign else 1-forecast[site] for site, sign in zip(indices, signs))
        required = residual(edges, duration, plan, remaining, clear & winners, (first ^ clear) & failures)
        events.append(required)
        for site in vertices(required):
            needed[site] += probability
            recent[site] += updated
    independent = robust = 0
    bounds = {}
    independent_cost = robust_cost = exposure = 0.0
    for site in vertices(remaining):
        event = tuple((value >> site) & 1 for value in events)
        if event not in bounds:
            bounds[event] = largest_probability(prior[indices], event), largest_probability(forecast[indices], event)
        habitual, current = bounds[event]
        if needed[site]*(1+prior[site]) < prior[site]:
            independent |= 1 << site
        if 2*habitual < prior[site]-1e-10:
            robust |= 1 << site
        independent_cost += recent[site]*(1+forecast[site])-forecast[site]
        benefit = max(0.0, forecast[site] - current)
        robust_cost += current - benefit
        exposure = max(exposure, benefit)
    return independent, robust, independent_cost < -1e-10, robust_cost < -1e-10, robust_cost+exposure < -1e-10


def individual(edges, values, previous, cached, prior, live, known):
    size = len(prior)
    sites = (1 << size) - 1
    duration = dict(zip(edges, map(int, values)))
    duration[0] = 0
    forecast = prior[np.arange(size), np.where(cached, previous.astype(int), 2)]
    left, right = np.array([vertices(edge) for edge in edges]).T
    plan = edges[np.argmax(values * forecast[left] * forecast[right])]
    roles = report_masks(edges, duration, [plan], sites, 0, 0)
    winners, failures = roles
    first = (winners | failures) & (plan | edges[0])
    remaining = (winners | failures) & ~first
    sent = (live & winners) | (known & ~live & failures)
    initial = sent & first
    required = residual(edges, duration, plan, remaining, initial & live, initial & ~live)
    delayed, cautious, mode, safe, stale = on_request(edges, duration, plan, roles, first, prior[:,2], forecast)
    fixed = sent & ~delayed
    asked = residual(edges, duration, plan, delayed, fixed & live, fixed & ~live)
    assert not (asked & ~required)
    response = asked & live
    oracle = switch(edges, duration, plan, known, live)
    early = sent & ~cautious
    polls = residual(edges, duration, plan, cautious, early & live, early & ~live)
    assert not (polls & ~required)
    answers = polls & live
    for messages in [initial | (required & live), fixed | response, early | answers]:
        assert switch(edges, duration, plan, messages, messages & live) == oracle
    basic = fixed.bit_count() + (delayed & required).bit_count() + (delayed & required & live).bit_count()
    return dict(one=sent.bit_count(), gain=oracle[1], immediate=fixed.bit_count(), basic=basic,
                mode=int(mode), safe=int(safe), stale=int(stale),
                requests=asked.bit_count(), replies=response.bit_count(),
                early=early.bit_count(), polls=polls.bit_count(), answers=answers.bit_count(),
                all_polled=initial.bit_count()+required.bit_count()+(required & live).bit_count())


def evaluate(rows):
    frame = pd.DataFrame(rows)
    frame = frame.loc[frame.span >= 5].copy()
    single = frame.span < 10
    frame.loc[single,['requests','replies','polls','answers','mode','safe','stale']] = 0
    for label in ['immediate','basic','all_polled','early']:
        frame.loc[single,label] = frame.loc[single,'one']
    frame['selective'] = frame.immediate + frame.requests + frame.replies
    frame['robust'] = frame.early + frame.polls + frame.answers
    frame['flag'] = np.where(frame['mode'],frame.all_polled,frame.one)
    frame['cautious'] = np.where(frame.safe,frame.all_polled,frame.one)
    frame['guarded'] = np.where(frame.stale,frame.all_polled,frame.one)
    assert frame.safe.le(frame['mode']).all() and frame.stale.le(frame.safe).all()
    assert frame.selective.le(frame.basic).all()
    return frame


def run(full):
    print('Independent linear programs verified:',check_extremes(full), flush=True)
    folder = OUT if full else OUT/'reporting_pilot'
    folder.mkdir(exist_ok=True)
    data = evaluate(american(full, individual))
    keys = ['one','immediate','requests','replies','selective','basic','all_polled','gain']
    keys += ['early','polls','answers','robust']
    keys += ['mode','safe','stale','flag','cautious','guarded']
    print(data.groupby('period')[keys].sum().to_string())
    data.to_csv(folder/'unicast.csv', index=False)
    levels = []
    for name, source in [('mozi',LASER), ('transfer',LASER/'flying')]:
        frame = evaluate(european(full, source, individual))
        totals = frame.groupby('level')[keys].sum()
        totals['period'] = name
        levels.append(totals.reset_index())
        for rule in ['cautious','guarded']:
            saving = 1-totals[rule]/totals.one
            print(name, rule, saving.agg(['min','median','max']).to_dict(), 'worse', int((saving<0).sum()))
    pd.concat(levels).to_csv(folder/'unicast_levels.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    run(parser.parse_args().all)

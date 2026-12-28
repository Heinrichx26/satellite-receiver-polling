import argparse
import json
from collections import Counter
from itertools import combinations, product
from math import prod
from pathlib import Path

import numpy as np

from sky_adaptive import union
from sky_guard import switch
from tmc_split import Instance, deliver, input_witness, residual
from tmc_terminal import mask, report_masks


def subsets(pool):
    current = pool
    while True:
        yield current
        if not current:
            break
        current = (current-1) & pool


def brute(case, plans, roles):
    check = Counter()
    size = len(case.forecast)
    sites = (1 << size)-1
    positive, negative = roles
    answers = {}
    probability = {}
    for reply in product(range(3),repeat=size):
        passed, failed = mask(reply,0),mask(reply,1)
        answers[passed,failed] = tuple(switch(case.edges,case.duration,plan,passed|failed,passed) for plan in plans)
        if case.forecast.ndim == 2:
            probability[passed,failed] = prod(chance[state] if state < 2 else 1-sum(chance)
                                                 for state,chance in zip(reply,case.forecast))
        elif passed | failed == sites:
            probability[passed,failed] = prod(1-chance if state else chance for state,chance in zip(reply,case.forecast))
    minima = np.full((2,3),np.inf)
    floors = {state: size+1 for state in answers}
    for early, failures in product(subsets(positive),subsets(negative)):
        seen = {}
        for (passed,failed), target in answers.items():
            first = passed & early, failed & failures
            witnesses = seen.setdefault(first,[0,0])
            for sign, pool in enumerate([passed & ~early,failed & ~failures]):
                while pool:
                    bit = pool & -pool
                    if answers[passed & ~bit,failed & ~bit] != target:
                        witnesses[sign] |= bit
                    pool ^= bit
        for first, actual in seen.items():
            result = residual(case.edges,case.duration,plans,positive ^ early,negative ^ failures,*first)
            assert tuple(actual) == result, (case,plans,first,actual,result)
        check['filters'] += 1
        check['transcripts'] += len(seen)
        if case.forecast.ndim == 1:
            for passed, failed in answers:
                first = passed & early, failed & failures
                if not any(seen[first]):
                    floors[passed,failed] = min(floors[passed,failed], (first[0] | first[1]).bit_count())
        if len(plans) > 1 and plans[0] == 0:
            continue
        expected = np.zeros(3)
        for (passed,failed), chance in probability.items():
            first = passed & early, failed & failures
            prompts = seen[first]
            count = (first[0] | first[1]).bit_count()
            any_query = (prompts[0] | prompts[1]).bit_count()
            count += ((prompts[0] & passed) | (prompts[1] & failed)).bit_count()
            total = ((positive & passed) | (negative & failed)).bit_count()
            expected += chance*np.array([total+1 if any_query else count,count+bool(any_query),count+any_query])
        minima[0] = np.minimum(minima[0],expected)
        if not (early ^ failures) & positive & negative:
            minima[1] = np.minimum(minima[1],expected)
        for channel in range(3):
            value = case.optimize(channel,early=(early,failures))[1]
            assert abs(expected[channel]-value)<1e-8,(case,early,failures,channel,expected,value)
            check['scores'] += 1
    if case.forecast.ndim == 1:
        for (passed, failed), minimum in floors.items():
            bound, early = input_witness(case.edges, case.duration, plans, roles, passed, passed | failed)
            assert bound == minimum
            assert case.play(early, passed, passed | failed, plans, roles) == (bound, bound, bound, bound, 0, 0)
            check['input_bounds'] += 1
    if len(plans) == 1 or plans[0] != 0:
        assert (minima[1] - minima[0] <= (positive & negative).bit_count()+1e-8).all()
        for grouped, channel in product(range(2),range(3)):
            early, achieved, details = case.optimize(channel,grouped=grouped)
            direct = case.optimize(channel,early=early)[1]
            assert abs(achieved-minima[grouped,channel]) < 1e-8 and abs(direct-achieved) < 1e-8
            if grouped:
                assert not (early[0] ^ early[1]) & positive & negative
            check['optima'] += 1
    return check


def sharp_examples(max_plans):
    for count in range(1,max_plans+1):
        size = 2*count+2
        sites = (1<<size)-1
        edges = tuple(1<<left | 1<<right for left,right in combinations(range(size),2))
        duration = {edge:1+int(edge==3) for edge in edges}
        duration[0] = 0
        plans = tuple(3<<(2*index+2) for index in range(count))
        roles = report_masks(edges,duration,plans,sites,0,0)
        passes, fails = roles
        assert passes==sites and fails==sites-3
        minima = [2*size+1]*3
        station = minima.copy()
        for first in product(subsets(passes),subsets(fails)):
            costs = deliver(edges,duration,plans,roles,first,sites,sites)[:3]
            minima = list(map(min,minima,costs))
            if not (first[0]^first[1]) & fails:
                station = list(map(min,station,costs))
        assert minima == [2]*3 and station == [size,3,size]


def run(full):
    generator = np.random.default_rng(8415)
    checks = Counter()
    sharp_examples(4 if full else 2)
    complete = (3, 5, 9, 6, 10, 12)
    weights = {edge: len(complete)-rank for rank, edge in enumerate(complete)}
    weights[0] = 0
    forecast = np.ones(4)
    example = Instance(complete,weights,3,15,3,0,0,forecast,forecast)
    for channel in range(3):
        assert example.optimize(channel)[1] == 0
        assert example.optimize(channel,grouped=True)[1] == 2
    for size in range(2,5 if full else 4):
        sites = (1<<size)-1
        pairs = [1 << left | 1 << right for left,right in combinations(range(size),2)]
        for subset in range(1,1 << len(pairs)):
            edges = tuple(edge for index,edge in enumerate(pairs) if subset>>index & 1)
            if union(edges) != sites:
                continue
            checks['graphs'] += 1
            for step in (1,2):
                duration = {edge:1+(len(edges)-index-1)//step for index,edge in enumerate(edges)}
                duration[0] = 0
                menus = [(plan,) for plan in (0,*edges)] + [(0,*edges)] + [(plan,0) for plan in edges]
                for plans in menus:
                    roles = report_masks(edges,duration,plans,sites,0,0)
                    probabilities = generator.random(size)
                    higher = sum(duration[edge] > min(duration[plan] for plan in plans) for edge in edges)
                    case = Instance(edges,duration,plans[0],*roles,higher,0,probabilities,probabilities)
                    checks.update(brute(case,plans,roles))
                    if len(plans) == 1 or plans[0]:
                        case.forecast = generator.dirichlet(np.ones(3),size)[:,:2]
                        ternary = brute(case,plans,roles)
                        checks['ternary_optima'] += ternary['optima']
                        checks['ternary_scores'] += ternary['scores']
    folder = Path(__file__).resolve().parents[1]/'results'/'tmc'
    if not full:
        folder = folder/'split_pilot'
    folder.mkdir(exist_ok=True, parents=True)
    print(dict(checks))
    (folder/'split_checks.json').write_text(json.dumps(checks,indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    run(parser.parse_args().all)

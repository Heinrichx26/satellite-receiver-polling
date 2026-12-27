from collections import defaultdict

import numpy as np

from sky_choice import vertices
from sky_guard import switch
from sky_margin import essential


def masses(edges, durations, plan, free, passed, failed, prior):
    columns = len(prior)
    totals = defaultdict(lambda: np.zeros(1 + columns))
    vector = np.ones(1 + columns)
    vector[1:] = prior

    def visit(left, yes, no, weight):
        relevant = essential(edges, durations, plan, left, yes, no)
        if not relevant:
            label = switch(edges, durations, plan, yes | no, yes)
            totals[label] += weight * vector
            return
        mask = relevant & plan
        if not mask:
            mask = next(edge & relevant for edge in edges if edge & relevant and not edge & ~(yes | left))
        bit = mask & -mask
        column = bit.bit_length()
        chance = prior[column - 1]
        vector[column] = 0
        visit(left ^ bit, yes, no | bit, weight * (1 - chance))
        vector[column] = 1
        visit(left ^ bit, yes | bit, no, weight * chance)
        vector[column] = chance

    visit(free, passed, failed, 1.)
    return totals


def choose(edges, durations, plan, free, passed, failed, prior, active, rule):
    sites = vertices(active)
    if len(sites) == 1:
        return sites[0]
    chances = prior[sites]
    if rule == 'split':
        return sites[np.argmax(np.minimum(chances, 1 - chances))]
    assert rule == 'cut'
    labels = np.array(list(masses(edges, durations, plan, free, passed, failed, prior).values()))
    positive = labels[:, 1:][:, sites]
    negative = labels[:, :1] - positive
    after_pass = chances**2 - (positive**2).sum(axis=0)
    after_fail = (1 - chances)**2 - (negative**2).sum(axis=0)
    residual = chances * after_pass + (1 - chances) * after_fail
    return sites[np.argmin(residual)]


def select(edges, durations, plan, free, passed, failed, prior, rule, variant):
    guess = sum(1 << index for index in vertices(free) if prior[index] >= .5)

    def active(batch):
        return essential(edges, durations, plan, free ^ batch, passed | (batch & guess), failed | (batch & ~guess))

    picked = 0
    order = []
    while candidates := active(picked):
        site = choose(edges, durations, plan, free ^ picked, passed | (picked & guess), failed | (picked & ~guess),
                      prior, candidates, rule)
        order.append(1 << site)
        picked |= order[-1]
        if variant == 'one':
            break
    if variant == 'trim':
        for bit in reversed(order):
            if not active(picked ^ bit):
                picked ^= bit
    return picked


def verify():
    from itertools import combinations
    generator = np.random.default_rng(5683)
    checks = 0
    for count in range(2, 8):
        universe = (1 << count) - 1
        choices = [1 << left | 1 << right for left, right in combinations(range(count), 2)]
        for case in range(80):
            edges = [int(edge) for edge in generator.permutation(choices)[:1 + case % len(choices)]]
            durations = {edge: 1 + (len(edges) - 1 - index) // 2 for index, edge in enumerate(edges)}
            durations[0] = 0
            plan = int(generator.choice(edges + [0]))
            prior = generator.uniform(.01, .99, count)
            free = int(generator.integers(universe + 1)) if case % 2 else universe
            passed = int(generator.integers(universe + 1)) & ~free
            failed = int(generator.integers(universe + 1)) & ~(free | passed)
            direct = defaultdict(lambda: np.zeros(count + 1))
            subset = free
            while True:
                label = switch(edges, durations, plan, passed | failed | free, passed | subset)
                vector = np.r_[1., prior]
                weight = 1.
                for index in vertices(free):
                    vector[index + 1] = bool(subset & (1 << index))
                    weight *= prior[index] if vector[index + 1] else 1 - prior[index]
                direct[label] += weight * vector
                if not subset:
                    break
                subset = (subset - 1) & free
            compressed = masses(edges, durations, plan, free, passed, failed, prior)
            assert direct.keys() == compressed.keys()
            for label in direct:
                np.testing.assert_allclose(compressed[label], direct[label], atol=1e-12, rtol=0)
            checks += 1
    print('Direct probability comparisons:', checks)


if __name__ == '__main__':
    verify()

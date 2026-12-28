from itertools import combinations, product

from sky_adaptive import union
from sky_guard import switch
from tmc_floor import certificate
from tmc_terminal import mask, menu_batch, report_masks


def groups(edges, duration, plan, sites, guess):
    winners, invalidations = report_masks(edges, duration, [plan], sites, 0, 0)
    offered = winners | invalidations
    predicted = certificate(edges, duration, plan, sites, guess, sites & ~guess)
    return winners, invalidations, dict(
        plan=offered & plan, longest=offered & edges[0],
        pair=offered & (plan | edges[0]), predicted=offered & predicted)


def report(edges, duration, plan, sites, live, known, masks, first):
    winners, invalidations = masks
    offered = winners | invalidations
    sent = (live & winners) | (known & ~live & invalidations)
    initial = sent & first
    free = offered & ~first
    passed = initial & live
    failed = initial & ~live
    ask = menu_batch(edges, duration, [plan], free, passed, failed)
    broadcast = bool(ask)
    second = sent & free if broadcast else 0
    outcome = switch(edges, duration, plan, initial | second, (initial | second) & live)
    oracle = switch(edges, duration, plan, known, live)
    assert outcome == oracle
    hybrid = initial | (ask & known)
    assert switch(edges, duration, plan, hybrid, hybrid & live) == oracle
    return dict(initial=initial.bit_count(), second=second.bit_count(),
                flags=int(bool(first) and broadcast), recipients=free.bit_count() if first and broadcast else 0,
                reserved=int(bool(first and free)), polls=ask.bit_count(),
                hybrid=hybrid.bit_count() + ask.bit_count())


def cached_feedback(edges, duration, plan, roles, first, live, known, previous, prior_known):
    winners, invalidations = roles
    rest = (winners | invalidations) & ~first
    changed = ((live ^ previous) & winners) | (((known & ~live) ^ (prior_known & ~previous)) & invalidations)
    initial = first & changed
    passed = first & winners & ((live & initial) | (previous & ~initial))
    failed = first & invalidations & ((known & ~live & initial) | (prior_known & ~previous & ~initial))
    ongoing = bool(menu_batch(edges, duration, [plan], rest, passed, failed))
    second = (rest & changed) if ongoing else 0
    if ongoing:
        passed |= rest & winners & ((live & second) | (previous & ~second))
        failed |= rest & invalidations & ((known & ~live & second) | (prior_known & ~previous & ~second))
    assert switch(edges, duration, plan, passed | failed, passed) == switch(edges, duration, plan, known, live)
    flags = int(ongoing and bool(first))
    return dict(cache_initial=initial.bit_count(), cache_second=second.bit_count(), cache_flags=flags,
                cache_feedback=(initial | second).bit_count() + flags)


def expected_changes(roles, rest, previous, prior_known, probabilities):
    winners, invalidations = roles
    prior_pass = winners & previous
    prior_fail = invalidations & prior_known & ~previous
    need_pass = (prior_pass ^ winners) | prior_fail
    need_fail = prior_pass | (prior_fail ^ invalidations)
    return sum((probability if (1 << index) & rest & need_pass else 0) +
               (1-probability if (1 << index) & rest & need_fail else 0)
               for index, probability in enumerate(probabilities))


def verify_feedback(full):
    checks = dict(graphs=0, vectors=0, protocols=0, symbols=0)
    for size in range(2, 5 if full else 4):
        sites = (1 << size) - 1
        pairs = [1 << left | 1 << right for left, right in combinations(range(size), 2)]
        for subset in range(1, 1 << len(pairs)):
            edges = [edge for index, edge in enumerate(pairs) if subset >> index & 1]
            if union(edges) != sites:
                continue
            checks['graphs'] += 1
            for step in (1, 2):
                duration = {edge: 1 + (len(edges)-index-1)//step for index, edge in enumerate(edges)}
                duration[0] = 0
                for plan in [0] + edges:
                    masks = report_masks(edges, duration, [plan], sites, 0, 0)
                    observed = [0, 0]
                    for reply in product(range(3), repeat=size):
                        checks['vectors'] += 1
                        live = mask(reply, 0)
                        known = live | mask(reply, 1)
                        result = switch(edges, duration, plan, known, live)
                        for index, value in enumerate(reply):
                            if value == 2:
                                continue
                            bit = 1 << index
                            if switch(edges, duration, plan, known & ~bit, live & ~bit) != result:
                                observed[value] |= bit
                        for first in range(1 << size):
                            report(edges, duration, plan, sites, live, known, masks, first & union(masks))
                            checks['protocols'] += 1
                    assert tuple(observed) == masks
                    checks['symbols'] += 2*size
    return checks

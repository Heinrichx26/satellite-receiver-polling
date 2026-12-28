from itertools import combinations, product

from sky_adaptive import union
from sky_choice import vertices
from sky_guard import switch
from tmc_terminal import mask, report_masks


def schedule(edges, duration, plan, roles, first, received, passed):
    rest = union(roles) & ~first
    failed = received & ~passed
    twice = report_masks(edges, duration, [plan], rest, passed, failed)
    once = [0, 0]
    for index in vertices(first & ~received):
        bit = 1 << index
        pivotal = report_masks(edges, duration, [plan], rest | bit, passed, failed)
        for sign in (0, 1):
            if not (bit & pivotal[sign] & roles[sign]):
                continue
            once[sign] |= bit
            conditional = report_masks(edges, duration, [plan], rest,
                                       passed | (bit if sign == 0 else 0),
                                       failed | (bit if sign == 1 else 0))
            for value in (0, 1):
                once[value] |= conditional[value]
    single = tuple(once[value] & ~twice[value] for value in (0, 1))
    return single, twice


def sent(roles, known, live):
    return (roles[0] & live) | (roles[1] & known & ~live)


def evaluate_protection(edges, duration, plan, roles, first, live, known):
    initial = first & sent(roles, known, live)
    optimum = switch(edges, duration, plan, known, live)
    paths = []
    checks = 0
    for erased in [0] + [1 << index for index in vertices(initial)]:
        received = initial & ~erased
        single, twice = schedule(edges, duration, plan, roles, first, received, received & live)
        assert not (union(single) & received or union(twice) & first)
        control = 2 if union(single) | union(twice) else 0
        singles = sent(single, known, live)
        doubles = sent(twice, known, live)
        observed = received | singles | doubles
        assert switch(edges, duration, plan, observed, observed & live) == optimum
        checks += 1
        if not erased:
            checks += control + 2*doubles.bit_count()
            for index in vertices(singles):
                remaining = observed & ~(1 << index)
                assert switch(edges, duration, plan, remaining, remaining & live) == optimum
                checks += 1
        paths.append(initial.bit_count() + control + singles.bit_count() + 2*doubles.bit_count())
    return dict(protected=paths[0], worst=max(paths), erasure_checks=checks)


def exhaustive(full):
    cases = 0
    signatures = 0
    for size in range(2, 5 if full else 4):
        sites = (1 << size) - 1
        pairs = [1 << left | 1 << right for left, right in combinations(range(size), 2)]
        for subset in range(1, 1 << len(pairs)):
            edges = [edge for index, edge in enumerate(pairs) if subset >> index & 1]
            if union(edges) != sites:
                continue
            for step in (1, 2):
                duration = {edge: 1 + (len(edges)-index-1)//step for index, edge in enumerate(edges)}
                duration[0] = 0
                for plan in [0] + edges:
                    roles = report_masks(edges, duration, [plan], sites, 0, 0)
                    replies = [(mask(reply, 0), mask(reply, 1)) for reply in product(range(3), repeat=size)]
                    outputs = {(live, fail): switch(edges, duration, plan, live | fail, live) for live, fail in replies}
                    for first in range(1 << size):
                        if first & ~union(roles):
                            continue
                        observed = {}
                        for live, fail in replies:
                            known = live | fail
                            cases += evaluate_protection(edges, duration, plan, roles, first, live, known)['erasure_checks']
                            initial = first & sent(roles, known, live)
                            for loss in [0] + [1 << index for index in vertices(initial)]:
                                received = initial & ~loss
                                key = received, received & live
                                demand = observed.setdefault(key, [[0, 0], [0, 0]])
                                for value, bits in enumerate([live, fail]):
                                    for index in vertices(bits & ~received):
                                        bit = 1 << index
                                        if outputs[live, fail] != outputs[live & ~bit, fail & ~bit]:
                                            demand[int(not loss)][value] |= bit
                        for (received, passed), (single, twice) in observed.items():
                            lower = tuple(one & ~two for one, two in zip(single, twice)), tuple(twice)
                            answer = schedule(edges, duration, plan, roles, first, received, passed)
                            assert lower == answer, (lower, answer, first, received, passed)
                            signatures += 1
    return dict(checks=cases, transcripts=signatures)

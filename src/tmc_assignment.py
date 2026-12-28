from itertools import product
from math import prod

from sky_adaptive import union
from sky_choice import vertices
from tmc_terminal import menu_batch


def expected_saving(roles, remaining, stop, probabilities):
    winners, invalidations = roles
    count = sum(probabilities[index] for index in vertices(winners & remaining))
    count += sum(1-probabilities[index] for index in vertices(invalidations & remaining))
    return float(stop * count - (1-stop))


def public_schedule(edges, duration, plan, roles, first, historical, forecasts):
    remaining = union(roles) & ~first
    if not first or not remaining:
        return False, 0.0
    indices = vertices(first)
    assert len(indices) <= 4
    saving = [0.0, 0.0]
    for signs in product((0, 1), repeat=len(indices)):
        live = sum(1 << index for index, sign in zip(indices, signs) if sign)
        if menu_batch(edges, duration, [plan], remaining, live & roles[0], (first ^ live) & roles[1]):
            continue
        for scenario, probabilities in enumerate((historical, forecasts)):
            saving[scenario] += prod(probabilities[index] if sign else 1-probabilities[index]
                                     for index, sign in zip(indices, signs))
    public = expected_saving(roles, remaining, saving[0], historical)
    updated = expected_saving(roles, remaining, saving[1], forecasts)
    return public > 0, updated if public > 0 else 0.0

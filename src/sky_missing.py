from sky_adaptive import restrict
from sky_certificate import cover
from sky_choice import vertices


def minimum(items, observed):
    selected = 0
    forced = 0
    remaining = []
    for pair in items:
        blocked = pair & ~observed
        if not blocked:
            selected = pair
            break
        if blocked.bit_count() == 2:
            remaining.append(vertices(pair))
        else:
            forced |= blocked
    witness = selected | cover(forced, remaining)
    assert not restrict(items, witness, observed & witness)
    return witness

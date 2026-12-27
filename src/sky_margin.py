


def essential(items, durations, forecast, free, live, negative):
    possible = live | free
    shared = forecast
    singles = 0
    needed = 0
    for edge in items:
        if edge & ~possible:
            continue
        shared &= edge
        unseen = edge & free
        if not unseen:
            break
        if unseen & singles:
            continue
        cap = 0 if forecast & (negative | (free & ~edge)) else durations[forecast]
        if durations[edge]>cap:
            needed |= unseen
        if unseen.bit_count()==1:
            singles |= unseen
    if not forecast & negative:
        needed |= forecast & free & ~shared
    return needed

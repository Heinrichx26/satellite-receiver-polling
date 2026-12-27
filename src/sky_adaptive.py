


def union(items):
    active = 0
    for item in items:
        active |= item
    return active


def restrict(items,known,positive):
    result = []
    direct = 0
    negative = known & ~positive
    for edge in items:
        if edge & negative:
            continue
        reduced = edge & ~positive
        if not reduced:
            break
        if direct & reduced:
            continue
        if reduced & (reduced-1)==0:
            direct |= reduced
        result.append(reduced)
    return tuple(result)

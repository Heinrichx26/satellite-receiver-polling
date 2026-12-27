


def greedy(items, guess):
    picked = 0
    for term in items:
        if term & picked:
            continue
        blocked = term & ~guess
        if not blocked:
            return picked | term
        picked |= blocked & -blocked
    return picked


def prefix(items, guess):
    selected = 0
    for term in items:
        selected |= term
        if not (term & ~guess):
            break
    return selected

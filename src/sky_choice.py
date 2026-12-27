


def vertices(mask):
    selected = []
    while mask:
        pick = mask & -mask
        selected.append(pick.bit_length() - 1)
        mask ^= pick
    return selected

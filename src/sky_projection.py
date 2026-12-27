


def state_of(values):
    return sum(int(bit) << idx for idx, bit in enumerate(values))

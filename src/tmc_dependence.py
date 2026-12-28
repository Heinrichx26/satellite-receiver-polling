from functools import lru_cache
from itertools import combinations, product

import numpy as np


@lru_cache(maxsize=None)
def design(size):
    assert 0 <= size <= 4
    signs = list(product((0,1),repeat=size))
    return np.array([(1, *row) for row in signs], dtype=float)


@lru_cache(maxsize=None)
def bases(size):
    matrix = design(size)
    active = np.array(list(combinations(range(len(matrix)), size+1)))
    active = active[np.abs(np.linalg.det(matrix[active])) > 0.5]
    return active, np.linalg.inv(matrix[active])


@lru_cache(maxsize=None)
def majorants(size, event):
    active, inverse = bases(size)
    target = np.array(event, dtype=float)
    planes = np.einsum('bij,bj->bi', inverse, target[active])
    planes = planes[(planes @ design(size).T >= target-1e-10).all(axis=1)]
    return np.unique(planes.round(12),axis=0)


def largest_probability(probabilities, event):
    if all(event) or not any(event):
        return float(event[0])
    planes = majorants(len(probabilities), event)
    return float(np.min(planes @ np.array([1,*probabilities])))


def check_extremes(full):
    from scipy.optimize import linprog
    generator = np.random.default_rng(4101)
    count = 0
    for size in range(1,5):
        matrix = design(size)
        patterns = product((0,1),repeat=len(matrix)) if full and size <= 3 else (
            tuple(generator.integers(0,2,len(matrix))) for record in range(100 if full else 3))
        for event in patterns:
            marginals = generator.random(size)
            upper = largest_probability(marginals, event)
            solved = linprog(-np.array(event), A_eq=matrix.T, b_eq=[1,*marginals], method='highs')
            assert solved.success and abs(solved.fun + upper) < 1e-8
            count += 1
    majorants.cache_clear()
    return count

from functools import lru_cache
from sky_choice import vertices


def cover(forced,edges):
    adjacency = {}
    for left,right in edges:
        if (forced>>left)&1 or (forced>>right)&1:
            continue
        adjacency[left] = adjacency.get(left,0) | (1<<right)
        adjacency[right] = adjacency.get(right,0) | (1<<left)
    @lru_cache(maxsize=None)
    def split(remaining):
        if not remaining:
            return 0
        selected = max(vertices(remaining),key=lambda site:(remaining & adjacency[site]).bit_count())
        neighbors = remaining & adjacency[selected]
        if not neighbors:
            return 0
        skip = neighbors | split(remaining & ~neighbors & ~(1<<selected))
        if neighbors.bit_count()==1:
            return skip
        take = (1<<selected) | split(remaining & ~(1<<selected))
        return min((take,skip),key=int.bit_count)
    answer = forced | split(sum(1<<site for site in adjacency))
    split.cache_clear()
    return answer

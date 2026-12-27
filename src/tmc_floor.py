from itertools import combinations, product

from sky_adaptive import union
from sky_certificate import cover
from sky_choice import vertices
from sky_guard import switch
from tmc_terminal import mask


def certificate(edges, duration, default, free, positive, negative, solve=cover):
    winner, gain = switch(edges,duration,default,positive | negative,positive)
    must = (winner & free) if gain else 0
    incumbent = None
    offers = default & free
    selected = offers
    while True:
        fixed = selected | must
        remaining = free & ~fixed
        failed = negative & ~remaining
        blocked = ~(positive | remaining)
        invalid = bool(default & failed)
        uncertain = default & remaining
        feasible = True
        if gain:
            feasible = (invalid==bool(default & negative)) and (invalid or not uncertain)
        pairs = []
        forced = 0
        if feasible:
            for edge in edges:
                if gain and edge==winner:
                    break
                if edge & blocked:
                    continue
                if not gain and duration[edge]<=duration[default] and not invalid and not uncertain & ~edge:
                    continue
                choices = edge & remaining & ~positive & ~default
                if not choices:
                    feasible = False
                    break
                if choices.bit_count()==2:
                    pairs.append(vertices(choices))
                else:
                    forced |= choices
        if feasible:
            candidate = fixed | solve(forced,pairs)
            if incumbent is None or candidate.bit_count()<incumbent.bit_count():
                incumbent = candidate
        if not selected:
            break
        selected = (selected-1) & offers
    assert incumbent is not None and not incumbent & ~free
    return incumbent


def verify(full):
    instances = 0
    for size in range(2,5 if full else 4):
        pairs = [1<<left | 1<<right for left,right in combinations(range(size),2)]
        for subset in range(1,1<<len(pairs)):
            edges = [edge for index,edge in enumerate(pairs) if subset >> index & 1]
            if union(edges)!=(1<<size)-1:
                continue
            for step in (1,2):
                duration = {edge:1+(len(edges)-index-1)//step for index,edge in enumerate(edges)}
                duration[0] = 0
                for default in [0]+edges:
                    replies = list(product(range(3),repeat=size))
                    outputs = {}
                    for reply in replies:
                        passed,failed = mask(reply,0),mask(reply,1)
                        outputs[reply] = switch(edges,duration,default,passed | failed,passed)
                    for reply in replies:
                        passed,failed = mask(reply,0),mask(reply,1)
                        differences = {sum(1<<index for index in range(size) if reply[index]!=other[index]) for other in replies if outputs[other]!=outputs[reply]}
                        for free in range(1<<size):
                            answer = certificate(edges,duration,default,free,passed,failed)
                            changes = [delta for delta in differences if not delta & ~free]
                            assert all(answer & delta for delta in changes)
                            trials = free
                            while True:
                                if trials.bit_count()<answer.bit_count():
                                    assert any(not trials & delta for delta in changes)
                                if not trials:
                                    break
                                trials = (trials-1) & free
                            instances += 1
    return instances

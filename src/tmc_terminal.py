from itertools import combinations, permutations, product

from sky_adaptive import restrict, union
from sky_guard import switch
from sky_margin import essential


def all_defaults(edges, free, passed, failed):
    reachable = passed | free
    candidates = []
    common = free
    incident = 0
    for edge in edges:
        if not (edge & failed):
            incident |= edge
        if not (edge & ~reachable):
            candidates.append(edge)
            common &= edge
    winners = union(restrict(candidates, passed, passed))
    return winners | (incident & free & ~common)


def report_masks(edges, duration, menu, free, passed, failed):
    incident = union(edge for edge in menu if not edge & failed) & free
    lowest = min(0 if edge & failed else duration[edge] for edge in menu)
    reachable = passed | free
    common = free
    single = 0
    needed = 0
    for edge in edges:
        if edge & ~reachable:
            continue
        common &= edge
        unseen = edge & free
        if not unseen:
            break
        if unseen & single:
            continue
        if duration[edge]>lowest or incident & ~edge:
            needed |= unseen
        if unseen.bit_count()==1:
            single |= unseen
    return needed, incident & ~common


def menu_batch(edges, duration, menu, free, passed, failed):
    winners, invalidations = report_masks(edges, duration, menu, free, passed, failed)
    return winners | invalidations


def mask(status, value):
    return sum(1 << index for index, state in enumerate(status) if state == value)


def verify(full):
    max_size = 4 if full else 3
    graphs = histories = evaluations = menus = 0
    for size in range(2,max_size+1):
        pairs = [1 << left | 1 << right for left,right in combinations(range(size),2)]
        for subset in range(1,1 << len(pairs)):
            base = [edge for index,edge in enumerate(pairs) if subset >> index & 1]
            if union(base) != (1 << size)-1:
                continue
            for edges in (permutations(base) if size<=3 else [tuple(base),tuple(reversed(base))]):
                graphs += 1
                for status in product(range(4),repeat=size):
                    histories += 1
                    passed, failed, free = (mask(status, kind) for kind in [0,1,2])
                    computed = all_defaults(edges,free,passed,failed)
                    required = 0
                    for step in (1,2):
                        duration = {edge:1+(len(edges)-index-1)//step for index,edge in enumerate(edges)}
                        duration[0] = 0
                        singles = {}
                        for default in (0,)+edges:
                            expected = essential(edges,duration,default,free,passed,failed)
                            singles[default] = expected
                            assert not (expected & ~computed)
                            required |= expected
                            possible = [range(3) if value==2 else [2] for value in status]
                            outcomes = {}
                            for reply in product(*possible):
                                positive = passed | mask(reply,0)
                                known = positive | failed | mask(reply,1)
                                result = switch(edges,duration,default,known,positive)
                                outcomes[reply] = result
                                evaluations += 1
                            changed = 0
                            for reply,result in outcomes.items():
                                for index,kind in enumerate(reply):
                                    if kind!=2 and outcomes[reply[:index]+(2,)+reply[index+1:]]!=result:
                                        changed |= 1 << index
                            assert changed==expected
                        for length in range(1,len(singles)+1):
                            for menu in combinations(singles,length):
                                assert menu_batch(edges,duration,menu,free,passed,failed)==union(singles[item] for item in menu)
                                menus += 1
                    assert required==computed
    return dict(graphs=graphs,histories=histories,evaluations=evaluations,menus=menus)

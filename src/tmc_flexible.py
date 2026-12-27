import argparse
from itertools import combinations,product

import pandas as pd

from sky_adaptive import union
from sky_archive import BASE, OUT
from sky_certificate import cover
from sky_choice import vertices
from sky_commit import samples, trace
from sky_evidence import lifetime
from sky_guard import switch
from sky_projection import state_of
from tmc_replay import DEST
from tmc_terminal import mask


def flexible(edges,free,positive,negative):
    winner = next((edge for edge in edges if not edge & ~positive),0)
    forced = winner & free
    constraints = []
    for edge in edges:
        if edge==winner:
            break
        constraints.append(edge & ~positive)
    if winner:
        for edge in edges:
            if edge & negative:
                constraints.append(edge & negative)
            else:
                forced |= edge & free
    pairs = []
    for choice in constraints:
        assert choice
        if choice & ~free:
            continue
        if choice.bit_count()==1:
            forced |= choice
        else:
            pairs.append(vertices(choice))
    return cover(forced,pairs)


def verify(full):
    instances = 0
    for size in range(2,5 if full else 4):
        pairs = [1<<left | 1<<right for left,right in combinations(range(size),2)]
        for subset in range(1,1 << len(pairs)):
            edges = [edge for index,edge in enumerate(pairs) if subset >> index & 1]
            if union(edges)!=(1<<size)-1:
                continue
            duration = {edge:1+(len(edges)-index-1)//2 for index,edge in enumerate(edges)}
            duration[0] = 0
            outcomes = {}
            for reply in product(range(3),repeat=size):
                passed,failed = mask(reply,0),mask(reply,1)
                outcomes[reply] = tuple(switch(edges,duration,default,passed|failed,passed) for default in [0]+edges)
            for reply in outcomes:
                passed,failed = mask(reply,0),mask(reply,1)
                differences = {sum(1<<index for index in range(size) if reply[index]!=other[index]) for other in outcomes if outcomes[other]!=outcomes[reply]}
                for free in range(1<<size):
                    order = flexible(edges,free,passed,failed)
                    changes = [delta for delta in differences if not delta & ~free]
                    assert all(order & delta for delta in changes)
                    proposals = [query for query in range(1<<size) if not query & ~free and all(query & delta for delta in changes)]
                    assert order.bit_count()==min(query.bit_count() for query in proposals)
                    instances += 1
    return instances


def run(full):
    print('exhaustive checks',verify(full),flush=True)
    records = []
    cutoff = lifetime()
    table = pd.read_csv(DEST/'policy_windows.csv',parse_dates=['start']).query('eligible==1')
    groups = {key:part for key,part in table.groupby(['period','start'])}
    for period in ['mozi','transfer']:
        folder = BASE if period=='mozi' else BASE/'flying'
        seen = 0
        for start,metric,names,edges,due,history,block in trace(True,folder):
            if metric!='seconds' or (period=='mozi' and start>=cutoff) or (period,start) not in groups:
                continue
            deadline = min(due)
            current,_,_ = samples(history,deadline,'received')
            positive = state_of(current[2].available.values & (current[2].cover.values<3))
            negative = state_of(current[2].available.values) & ~positive
            for row in groups[period,start].itertuples():
                available = state_of(current[-1]<=deadline-row.seconds)
                order = flexible(edges,union(edges) & ~available,positive,negative)
                assert row.floor<=order.bit_count()<=min(row.plans0,row.plans0_single)
                records.append(dict(period=period,start=start,seconds=row.seconds,minimum=order.bit_count(),
                                    single=row.plans0_single,adaptive=row.plans0,success=int(any(not edge & ~positive for edge in edges))))
            seen += 1
            if not full and seen==10:
                break
    data = pd.DataFrame(records)
    print(data.groupby('seconds').sum(numeric_only=True).to_string())
    if full:
        assert len(data)==len(table)
    data.to_csv(DEST/('flexible.csv' if full else 'flexible_smoke.csv'),index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    run(parser.parse_args().all)

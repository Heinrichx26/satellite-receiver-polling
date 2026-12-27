import argparse
from functools import lru_cache
from time import perf_counter_ns

import numpy as np
import pandas as pd

from sky_adaptive import union
from sky_archive import BASE, OUT
from sky_choice import vertices
from sky_commit import samples, trace
from sky_evidence import lifetime, selects
from sky_guard import switch
from sky_margin import essential
from sky_predict import estimate
from sky_projection import state_of
from sky_summary import paired
from tmc_floor import certificate
from tmc_replay import DEST, POLICIES
from tmc_terminal import all_defaults, menu_batch


def evaluate(edges, values, current, previous, probabilities, deadline, plan):
    duration = dict(zip(edges,map(int,values)))
    duration[0] = 0
    universe = union(edges)
    actual = current[2].cover.values<3
    positive = state_of(current[2].available.values & actual)
    readable = state_of(current[2].available.values)
    previous_bit = previous[2].cover.values<3
    left,right = np.array([vertices(edge) for edge in edges]).T

    @lru_cache(None)
    def signals(moment, mode):
        start = perf_counter_ns()
        pushed = current[-1]<=moment
        cached = previous[-1]<=moment
        estimates = probabilities[np.arange(len(previous_bit)),np.where(cached,previous_bit.astype(int),2)]
        options = dict(forecast=estimates,cached=cached & previous_bit,marginal=probabilities[:,2],geometry=1.,latest=0.)
        weights = np.where(pushed,actual,options[mode])
        scores = values*weights[left]*weights[right]
        ordered = tuple(edges[index] for index in np.argsort(-scores,kind='stable') if scores[index]>0) or (0,)
        return state_of(pushed),state_of(estimates>=.5),ordered,(perf_counter_ns()-start)/1000

    @lru_cache(None)
    def early(available,guess,choice,queried,received):
        start = perf_counter_ns()
        remaining = universe & ~(available | queried)
        predicted = (positive & (available | received)) | (guess & remaining)
        predicted_failure = (available | received | remaining) & ~predicted
        ask = certificate(edges,duration,choice,remaining,predicted,predicted_failure)
        assert not ask & (available | queried)
        return ask,(perf_counter_ns()-start)/1000

    def episode(tick,steps,mode='forecast',loss=0):
        queried = 0
        rounds = 0
        available_replies = readable & ~loss
        runtime = 0
        for stage in range(steps,1,-1):
            pushed,guess,order,signal_us = signals(deadline-stage*tick,mode)
            ask,early_us = early(pushed,guess,order[0],queried,queried & available_replies)
            runtime = max(runtime,signal_us+early_us)
            if not ask:
                break
            queried |= ask
            rounds += 1
        pushed,_,order,signal_us = signals(deadline-tick,mode)
        start = perf_counter_ns()
        known = (queried & available_replies) | pushed
        free = universe & ~(pushed | queried)
        passed = known & positive
        failed = known & ~positive
        ask = essential(edges,duration,order[0],free,passed,failed)
        runtime = max(runtime,signal_us+(perf_counter_ns()-start)/1000)
        requests = queried | ask
        at_due,_,final,_ = signals(deadline,mode)
        answers = requests & available_replies
        observed = answers | at_due
        result = switch(edges,duration,final[0],observed,observed & positive)
        full = switch(edges,duration,final[0],readable,positive)
        launch = switch(edges,duration,order[0],readable,positive)
        if not loss:
            assert switch(edges,duration,order[0],observed,observed & positive)==launch
            if order[0]==final[0]:
                assert result==full
        return dict(cost=requests.bit_count(),rounds=rounds+bool(ask),gain=result[1],oracle=full[1],launch=launch[1],
                    miss=int(full!=result),revised=int(order[0]!=final[0]),timeouts=(requests ^ answers).bit_count(),
                    early=queried.bit_count(),runtime_us=runtime),answers,(queried,free,passed,failed)

    for entry in plan.itertuples(index=False):
        tick = int(entry.seconds)
        slots = int(entry.slots)
        count = int(entry.deferred)
        three = min(3,count)
        row,answers,states = episode(tick,three)
        row.update(seconds=tick,loss=row['gain'],slots=slots,deferred=count)
        for site in vertices(answers):
            outcome = episode(tick,three,loss=1<<site)[0]
            row['loss'] = min(row['loss'],outcome['gain'])
        for tag,steps in dict(single=1,two=min(count,2),four=min(count,4),uncapped=count,immediate=slots,late=min(slots,3)).items():
            outcome = episode(tick,steps)[0]
            for key in ['cost','rounds','gain','miss']:
                row[tag+'_'+key] = outcome[key]
        for tag in POLICIES[1:]:
            outcome = episode(tick,three,tag)[0]
            for key in ['cost','gain','miss','rounds']:
                row[tag+'_'+key] = outcome[key]
        queried,free,passed,failed = states
        pushed,_,order,_ = signals(deadline-tick,'forecast')
        at_due,_,final,_ = signals(deadline,'forecast')
        for width in [1,2,4,8,0]:
            choices = order[:width] if width else (0,)+edges
            label = 'plans'+str(width)
            batch = menu_batch(edges,duration,choices,free,passed,failed)
            single = menu_batch(edges,duration,choices,universe & ~pushed,pushed & positive,pushed & ~positive)
            if not width:
                assert batch==all_defaults(edges,free,passed,failed)
            if width==1:
                assert row['cost']==(queried | batch).bit_count()
            known = at_due | (readable & (queried | batch))
            for choice in choices:
                assert switch(edges,duration,choice,known,known & positive)==switch(edges,duration,choice,readable,positive)
            row[label] = (queried | batch).bit_count()
            row[label+'_single'] = single.bit_count()
            row[label+'_outside'] = int(final[0] not in choices)
        yield row


def calculate(full):
    cutoff = lifetime()
    prior = estimate()
    rows = []
    terminal = pd.read_csv(DEST/'terminal_windows.csv',parse_dates=['start']).query("rule=='decision'")
    for period in ['mozi','transfer']:
        folder,archive = (BASE,OUT) if period=='mozi' else (BASE/'flying',OUT/'flying')
        frame = selects(pd.read_parquet(archive/'slots_elastic.parquet'),period)
        plans = {key:part for key,part in frame[frame.seconds.isin(terminal.seconds.unique())].groupby('start')}
        used = 0
        for start,metric,names,edges,due,history,block in trace(True,folder):
            if metric!='seconds' or (period=='mozi' and start>=cutoff):
                continue
            current,previous,_ = samples(history,min(due),'received')
            for row in evaluate(edges,block.seconds.values,current,previous,prior.loc[names].values,min(due),plans.get(start,frame.iloc[:0])):
                rows.append(dict(period=period,start=start,eligible=1,**row))
            used += 1
            if not full and used>=12:
                break
        print(period,used,flush=True)
    keys = ['start','period','seconds']
    result = pd.DataFrame(rows).merge(terminal[keys+['floor','fixed','fixed_gain','fixed_rounds']],on=keys,validate='one_to_one')
    assert (result.cost==result.fixed).all() and (result.gain==result.fixed_gain).all() and (result.rounds==result.fixed_rounds).all()
    if full:
        source = pd.read_csv(OUT/'evidence'/'guard_windows.csv',parse_dates=['start'])
        assert len(result)==len(terminal)
        result = source[keys].merge(result,on=keys,how='left',validate='one_to_one').fillna(0)
        assert np.array_equal(result.eligible,source.eligible) and np.array_equal(result.single_cost,source.batch)
        assert np.array_equal(result.oracle,source.oracle)
    result['metric'] = 'seconds'
    result['switched'] = (result.gain>0).astype(int)
    result['survived'] = (result.loss>0).astype(int)
    result['better'] = (result.cost<result.single_cost).astype(int)
    result['worse'] = (result.cost>result.single_cost).astype(int)
    name = 'policy' if full else 'policy_smoke'
    result.to_csv(DEST/(name+'_windows.csv'),index=False)
    summary = result.groupby('seconds').sum(numeric_only=True)
    summary['saved'] = 1-summary.cost/summary.single_cost
    summary['fraction'] = (summary.single_cost-summary.cost)/(summary.single_cost-summary.floor)
    summary.to_csv(DEST/(name+'_summary.csv'))
    print(summary[['floor','cost','single_cost','rounds','gain','loss','saved','fraction','miss']].round(3).to_string())
    if full:
        records = []
        for (period,tick),sample in result.groupby(['period','seconds']):
            row = sample.sum(numeric_only=True).to_dict()
            stats = paired(sample,'cost','single_cost',10000,True)
            row.update(period=period,seconds=tick,**stats)
            records.append(row)
        pd.DataFrame(records).to_csv(DEST/'policy_intervals.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    calculate(parser.parse_args().all)

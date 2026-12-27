import argparse
import json
from functools import lru_cache
from time import perf_counter_ns

import numpy as np
import pandas as pd

from sky_adaptive import restrict, union
from sky_archive import BASE, OUT
from sky_choice import vertices
from sky_commit import samples, trace
from sky_evidence import lifetime, selects
from sky_guard import switch
from sky_margin import essential
from sky_missing import minimum
from sky_predict import estimate
from sky_projection import state_of
from sky_slots import greedy, prefix
import tmc_floor
from tmc_terminal import all_defaults, menu_batch, verify

DEST = OUT.parent / 'tmc'
POLICIES = ('forecast','cached','marginal','geometry','latest')
STEPS = ('minimum','greedy','pair','prefix','prior','default','degree','decision')


def head(residual, guess, prior, default, rule):
    if rule=='minimum':
        return minimum(residual,guess)
    if rule=='greedy':
        return greedy(residual,guess)
    if rule=='pair':
        return residual[0]
    if rule=='prefix':
        return prefix(residual,guess)
    if rule=='prior':
        return minimum(residual,prior)
    if rule=='default':
        return default & union(residual) or residual[0]
    if rule=='degree':
        pending = list(residual)
        chosen = 0
        while pending:
            sites = vertices(union(pending))
            selected = 1<<max(sites,key=lambda site:sum(bool(edge & (1<<site)) for edge in pending))
            chosen |= selected
            pending = [edge for edge in pending if not edge & selected]
        return chosen
    raise ValueError(rule)


def evaluate(edges, values, current, previous, probabilities, deadline, plan):
    duration = dict(zip(edges,map(int,values)))
    duration[0] = 0
    universe = union(edges)
    actual = current[2].cover.values<3
    positive = state_of(current[2].available.values & actual)
    readable = state_of(current[2].available.values)
    previous_bit = previous[2].cover.values<3
    prior = state_of(probabilities[:,2]>=0.5)
    left,right = np.array([vertices(edge) for edge in edges]).T

    @lru_cache(None)
    def data(moment):
        pushed = current[-1]<=moment
        cached = previous[-1]<=moment
        estimates = probabilities[np.arange(len(previous_bit)),np.where(cached,previous_bit.astype(int),2)]
        guessed = state_of(estimates>=.5)
        options = dict(forecast=estimates,cached=cached & previous_bit,marginal=probabilities[:,2],geometry=1.,latest=0.)
        defaults = {}
        for key,predicted in options.items():
            weights = np.where(pushed,actual,predicted)
            scores = values*weights[left]*weights[right]
            defaults[key] = edges[scores.argmax()] if scores.max()>0 else 0
            if key=='forecast':
                defaults['order'] = tuple(edges[index] for index in np.argsort(-scores,kind='stable') if scores[index]>0) or (0,)
        return state_of(pushed),guessed,defaults

    at_due,_,decisions = data(deadline)
    for entry in plan.itertuples(index=False):
        tick = int(entry.seconds)
        count = min(int(entry.deferred),3)
        pushed,_,plans = data(deadline-tick)
        benchmark = tmc_floor.certificate(edges,duration,plans['forecast'],universe & ~pushed,positive,readable & ~positive)
        for rule in STEPS:
            queried = 0
            batches = 0
            runtimes = []
            for step in range(count,1,-1):
                available,guess,prediction = data(deadline-step*tick)
                start_ns = perf_counter_ns()
                if rule=='decision':
                    remaining = universe & ~(available | queried)
                    predicted = (positive & ~remaining) | (guess & remaining)
                    selection = tmc_floor.certificate(edges,duration,prediction['forecast'],remaining,predicted,(readable | remaining) & ~predicted)
                else:
                    residual = restrict(edges,queried | available,positive & (queried | available))
                    if not residual:
                        break
                    selection = head(residual,guess,prior,prediction['forecast'],rule)
                if not selection:
                    break
                runtimes.append((perf_counter_ns()-start_ns)/1000)
                assert selection and not selection & (queried | available)
                queried |= selection
                batches += 1
            free = universe & ~(queried | pushed)
            known = (queried & readable) | pushed
            start_ns = perf_counter_ns()
            robust = all_defaults(edges,free,positive & known,known & ~positive)
            runtime = (perf_counter_ns()-start_ns)/1000
            for predictor in POLICIES if rule=='minimum' else ['forecast']:
                decision = decisions[predictor]
                forecast = plans[predictor]
                fixed = essential(edges,duration,forecast,free,known & positive,known & ~positive)
                once = essential(edges,duration,forecast,universe & ~pushed,pushed & positive,pushed & ~positive)
                universal = all_defaults(edges,universe & ~pushed,pushed & positive,pushed & ~positive)
                assert not fixed & ~robust and not once & ~universal
                result = switch(edges,duration,decision,readable,positive)
                row = dict(seconds=tick,rule=rule,predictor=predictor,revised=int(forecast!=decision),
                           floor=benchmark.bit_count() if predictor=='forecast' else None,
                           early=queried.bit_count(),early_us=max(runtimes,default=0),last_us=runtime,oracle=result[1])
                if rule=='minimum' and predictor=='forecast':
                    for width in [1,2,4,8]:
                        choices = plans['order'][:width]
                        batch = menu_batch(edges,duration,choices,free,positive & known,known & ~positive)
                        assert fixed & ~batch==0 and batch & ~robust==0
                        selection = menu_batch(edges,duration,choices,universe & ~pushed,pushed & positive,pushed & ~positive)
                        if width==1:
                            assert batch==fixed and selection==once
                        final = at_due | (readable & (queried | batch))
                        for alternative in choices:
                            assert switch(edges,duration,alternative,final,final & positive)==switch(edges,duration,alternative,readable,positive)
                        label = 'menu'+str(width)
                        row[label] = (queried | batch).bit_count()
                        row[label+'_once'] = selection.bit_count()
                        row[label+'_outside'] = int(decision not in choices)
                        row[label+'_miss'] = int(switch(edges,duration,decision,final,final & positive)!=result)
                for label,before,requested in [('fixed',queried,fixed),('robust',queried,robust),('single',0,once),('all',0,universal)]:
                    known_end = at_due | (readable & (before | requested))
                    output = switch(edges,duration,decision,known_end,known_end & positive)
                    row[label] = (before | requested).bit_count()
                    row[label+'_gain'] = output[1]
                    row[label+'_miss'] = int(output!=result)
                    row[label+'_rounds'] = (batches if label in ('fixed','robust') else 0)+bool(requested)
                    if label in ('robust','all') or forecast==decision:
                        assert output==result
                if predictor=='forecast':
                    assert min(row['single'],row['fixed'])>=row['floor']
                yield row


def run(full):
    DEST.mkdir(exist_ok=True)
    tests = verify(full)
    tests['certificates'] = tmc_floor.verify(full)
    print('decision checks:',tests,flush=True)
    prior = estimate()
    rows = []
    cutoff = lifetime()
    reference = pd.read_csv(OUT/'evidence'/'guard_windows.csv',parse_dates=['start']).query('eligible==1')
    for period in ['mozi','transfer']:
        folder,archive = (BASE,OUT) if period=='mozi' else (BASE/'flying',OUT/'flying')
        frame = selects(pd.read_parquet(archive/'slots_elastic.parquet'),period)
        plans = {key:part for key,part in frame[frame.seconds.isin(reference.seconds.unique())].groupby('start')}
        seen = 0
        for start,metric,names,edges,due,history,block in trace(True,folder):
            if metric!='seconds' or (period=='mozi' and start>=cutoff):
                continue
            deadline = min(due)
            current,previous,_ = samples(history,deadline,'received')
            for item in evaluate(edges,block.seconds.values,current,previous,prior.loc[names].values,deadline,plans.get(start,frame.iloc[:0])):
                rows.append(dict(period=period,start=start,sites=len(names),pairs=len(edges),**item))
            seen += 1
            if not full and seen==10:
                break
        print(period,seen,flush=True)
    result = pd.DataFrame(rows)
    paired = result[result.predictor=='forecast'].merge(reference,on=['start','period','seconds'],suffixes=('','_old'))
    for rule,target in [('minimum','three'),('greedy','matched')]:
        subset = paired[paired.rule==rule]
        assert len(subset)>0 and (not full or len(subset)==len(reference))
        assert (subset.fixed==subset[target+'_cost']).all() and (subset.fixed_rounds==subset[target+'_rounds']).all()
        assert (subset.fixed_gain==subset[target+'_gain']).all() and (subset.single_gain==subset['single_old']).all()
        assert (subset.single==subset.batch).all()
    totals = result.groupby(['seconds','rule','predictor']).sum(numeric_only=True)
    print(totals.loc[(5,'minimum','forecast')].filter(like='menu').to_dict())
    print(totals.loc[5,['floor','single','fixed','fixed_rounds','fixed_gain','fixed_miss']].to_string())
    label = 'terminal' if full else 'smoke'
    result.to_csv(DEST/(label+'_windows.csv'),index=False)
    totals.to_csv(DEST/(label+'_summary.csv'))
    (DEST/(label+'_check.json')).write_text(json.dumps(tests,indent=1),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    run(parser.parse_args().all)

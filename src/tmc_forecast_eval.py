import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from sky_adaptive import restrict,union
from sky_archive import BASE
from sky_choice import vertices
from sky_commit import samples,trace
from sky_guard import switch
from sky_margin import essential
from sky_missing import minimum
from sky_predict import estimate
from sky_projection import state_of
from tmc_benchmark_sources import MODELS
from tmc_floor import certificate
from tmc_replay import DEST


def replay(edges,values,probability,current,deadline,count,plan_prior=None):
    positive = state_of(current[2].available.values & (current[2].cover.values<3))
    known = state_of(current[2].available.values)
    available = current[2].available.values & (current[-1]>deadline)
    actual = current[2].cover.values<3
    error = np.square(probability[available]-actual[available]).sum()
    duration = dict(zip(edges,map(int,values)))
    duration[0] = 0
    universe = union(edges)
    left,right = np.array([vertices(edge) for edge in edges]).T
    guess = state_of(probability>=.5)

    @lru_cache(None)
    def read(stage):
        pushed = current[-1]<=deadline-5*stage
        scores = np.where(pushed,actual,probability if plan_prior is None else plan_prior)
        weights = values*scores[left]*scores[right]
        return state_of(pushed),edges[weights.argmax()] if weights.max()>0 else 0

    pushed,planned = read(1)
    final,baseline = read(0)
    oracle = switch(edges,duration,baseline,known,positive)
    row = dict(gain=oracle[1],revised=int(planned!=baseline),squared_error=error,unreported=int(available.sum()))
    floor = certificate(edges,duration,planned,universe & ~pushed,positive,known & ~positive)
    row['floor'] = floor.bit_count()
    for rule in ['single','winner','decision']:
        queried = 0
        for step in range(1 if rule=='single' else count,1,-1):
            delivered,default = read(step)
            remaining = universe & ~(delivered | queried)
            if rule=='decision':
                predicted = (positive & ~remaining) | (guess & remaining)
                ask = certificate(edges,duration,default,remaining,predicted,(known | remaining) & ~predicted)
            else:
                residual = restrict(edges,delivered | queried,positive & (delivered | queried))
                ask = minimum(residual,guess) if residual else 0
            if not ask:
                break
            assert not ask & ~remaining
            queried |= ask
        observed = pushed | (known & queried)
        ask = essential(edges,duration,planned,universe & ~(pushed | queried),positive & observed,observed & ~positive)
        queried |= ask
        observed = final | (queried & known)
        assert switch(edges,duration,planned,observed,positive & observed)==switch(edges,duration,planned,known,positive)
        result = switch(edges,duration,baseline,observed,positive & observed)
        row[rule] = queried.bit_count()
        row[rule+'_miss'] = int(result!=oracle)
        row[rule+'_gain'] = result[1]
        assert row[rule]>=row['floor']
    return row


def run(full,seeds):
    forecasts = DEST/('forecasts' if full else 'forecast_smoke')
    models = {}
    for seed in seeds:
        for model in MODELS:
            series = pd.read_csv(forecasts/(model+'_'+str(seed)+'.csv'),parse_dates=['start','epoch'])
            models[model,seed] = series.set_index('start')
    slots = pd.read_csv(DEST/'policy_windows.csv',parse_dates=['start']).query('seconds==5 and eligible==1').set_index('start')
    starts = set(series.start)
    prior = estimate()
    rows = []
    for period in ['mozi','transfer']:
        folder = BASE if period=='mozi' else BASE/'flying'
        for start,metric,names,edges,due,history,block in trace(True,folder):
            if metric!='seconds' or start not in starts:
                continue
            deadline = min(due)
            current,previous,_ = samples(history,deadline,'received')
            lag = np.where(previous[-1]<=int(current[1].timestamp()),(previous[2].cover.values<3).astype(int),2)
            estimates = prior.loc[names].values[np.arange(len(names)),lag]
            predictions = {('transition',0):estimates}
            for key,table in models.items():
                record = table.loc[start]
                assert record.epoch==current[1] and record.period==period
                predictions[key] = record.loc[names].to_numpy(dtype=float)
            for (model,seed),probabilities in predictions.items():
                arguments = (edges,block.seconds.values,probabilities,current,deadline,min(3,int(slots.loc[start,'deferred'])))
                result = replay(*arguments)
                locked = replay(*arguments,plan_prior=estimates)
                for column in ['floor','single','decision','winner','decision_gain','decision_miss','winner_miss']:
                    result['common_'+column] = locked[column]
                if model=='transition':
                    assert all(result[column]==value for column,value in locked.items())
                rows.append(dict(start=start,period=period,model=model,seed=seed,**result))
    result = pd.DataFrame(rows)
    assert len(result)==len(series)*(1+len(models)) and (not full or len(series)==627)
    locked_columns = ['common_single','common_floor','common_decision_gain']
    assert (result.groupby('start')[locked_columns].nunique()==1).all().all()
    totals = result.groupby(['model','seed']).sum(numeric_only=True)
    totals['error'] = totals.squared_error/totals.unreported
    totals['saving'] = 1-totals.decision/totals.single
    totals['winner_saving'] = 1-totals.decision/totals.winner
    totals['efficiency'] = (totals.single-totals.decision)/(totals.single-totals.floor)
    totals['common_saving'] = 1-totals.common_decision/totals.common_winner
    print(totals[['common_winner','common_decision','common_saving','common_decision_miss']].round(4).to_string())
    print(totals[['single','winner','decision','error','saving','decision_gain','decision_miss']].round(4).to_string())
    result.to_csv(forecasts/'verification.csv',index=False)
    totals.to_csv(forecasts/'totals.csv')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--seeds',nargs='+',type=int,default=[17])
    args = parser.parse_args()
    run(args.all,args.seeds)

import argparse

import numpy as np
import pandas as pd

from sky_archive import BASE
from sky_commit import samples, trace
from sky_predict import estimate
from sky_projection import state_of
from tmc_benchmark_sources import MODELS
from tmc_reporting_replay import OUT
from tmc_split import instance


def replay(full):
    tables = {}
    for model in MODELS:
        for seed in [17,29,43]:
            records = pd.read_csv(OUT/'forecasts'/f'{model}_{seed}.csv',parse_dates=['start','epoch'])
            tables[model,seed] = records.set_index('start')
    prior = estimate()
    for period,folder in [('mozi',BASE),('transfer',BASE/'flying')]:
        windows = 0
        for start,metric,names,edges,due,history,block in trace(True,folder):
            if metric!='seconds' or start not in tables['duet',17].index:
                continue
            deadline = int(min(due))
            current,old,_ = samples(history,deadline,'received')
            epoch = int(current[1].value//10**9)
            span = deadline-epoch
            assert span>=5
            base = instance(edges,block.seconds.values,old[2].cover.values<3,old[-1]<epoch,prior.loc[names].values)
            available = current[2].available.values
            known = state_of(available)
            live = state_of(available & (current[2].cover.values<3))
            one = base.play((base.wins,base.fails),live,known)[0]
            for (model, seed),table in tables.items():
                forecast = table.loc[start]
                assert forecast.epoch==current[1] and forecast.period==period
                probabilities = forecast.loc[names].to_numpy(dtype=float)
                assert np.isfinite(probabilities).all() and probabilities.min()>=0 and probabilities.max()<=1
                row = dict(period=period,start=start,model=model,seed=seed,plan=base.plan,one=one)
                for field, grouped in [('station',True),('outcome',False)]:
                    early, score, stats = base.optimize(0,grouped=grouped,prior=probabilities)
                    row[field] = base.play(early,live,known)[0] if span>=10 else one
                    row[field+'_value'] = score
                assert row['outcome_value'] <= row['station_value']+1e-8
                yield row
            windows += 1
            if not full and windows>=8:
                break


def run(full):
    frame = pd.DataFrame(replay(full))
    folder = OUT if full else OUT/'split_pilot'
    folder.mkdir(parents=True,exist_ok=True)
    frame.to_csv(folder/'split_forecasts.csv',index=False,float_format='%.12g')
    table = frame.groupby(['model','seed'])[['one','station','outcome']].sum()
    table['reduction'] = 1-table.outcome/table.station
    print(table.to_string())
    assert len(frame)==(627 if full else 16)*15


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    run(parser.parse_args().all)

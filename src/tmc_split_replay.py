import argparse
from time import perf_counter_ns

import numpy as np
import pandas as pd

from sky_summary import paired
from sky_choice import vertices
from tmc_reporting_replay import LASER, OUT, american, european
from tmc_split import instance, optimizer
from tmc_terminal import report_masks


CHANNELS = ['bit','mask','direct']


def evaluate(edges, values, previous, cached, prior, live, known):
    case = instance(edges,values,previous,cached,prior)
    modes = case.modes()
    actions = {early:case.play(early,live,known) for early in modes}
    row = dict(one=actions[modes[0]][0], sites=len(previous), plan=case.plan,
               wins=case.wins, fails=case.fails, longer=case.outside, live=live, known=known)
    for channel, label in enumerate(CHANNELS):
        public = [case.optimize(channel,early=early,prior=case.public)[1] for early in modes]
        updated = [case.optimize(channel,early=early)[1] for early in modes]
        default = int(np.argmin(public))
        chosen = int(np.argmin(updated))
        private = min([1,2],key=public.__getitem__)
        onebit = min([0,private],key=updated.__getitem__)
        either = min([1,2],key=updated.__getitem__)
        row[label+'_public'] = actions[modes[default]][channel]
        row[label+'_yes'] = actions[modes[1]][channel]
        row[label+'_all'] = actions[modes[2]][channel]
        row[label+'_two'] = actions[modes[chosen]][channel]
        row[label+'_one'] = actions[modes[onebit]][channel]
        row[label+'_either'] = actions[modes[either]][channel]
        for grouped in (True,False):
            key = label+'_group' if grouped else label
            start = perf_counter_ns()
            early, value, stats = case.optimize(channel,grouped=grouped)
            row[key+'_us'] = (perf_counter_ns()-start)/1000
            if early not in actions:
                actions[early] = case.play(early,live,known)
            counts = actions[early]
            row[key] = counts[channel]
            row[key+'_pos'],row[key+'_neg'] = early
            row[key+'_value'] = value
            row[key+'_scans'],row[key+'_leaves'],row[key+'_cuts'] = stats
            assert value <= updated[0]+1e-8
            if not grouped:
                assert value <= min(updated+[row[label+'_group_value']])+1e-8
                change = int(value + 1 < updated[default]-1e-10)
                if channel != 2:
                    row[label+'_change'] = change
                    row[label+'_paid'] = counts[channel]+1 if change else row[label+'_public']
                row[label+'_initial'],row[label+'_final'],row[label+'_asked'] = counts[3:]
    plans = (0,*edges)
    roles = report_masks(edges,case.duration,plans,(1<<len(previous))-1,0,0)
    row['menu_one'] = case.play(roles,live,known,plans,roles)[0]
    for name, first in [('menu',case.plan),('top',edges[0]),('both',case.plan|edges[0])]:
        trial = case.play((first & roles[0],roles[1]),live,known,plans,roles)
        row[name+'_mask'] = trial[1]
        row[name+'_bit'] = trial[0]
        row[name+'_dept'] = trial[2]
    confirm = case.play((roles[0],0),live,known,plans,roles)
    row['menu_pass'] = confirm[1]
    for label,probabilities in [('menu_public',case.public),('menu_select',case.forecast)]:
        bound = min(1,sum(probabilities[left]*probabilities[right] for left,right in map(vertices,edges)))
        early_fail = sum(1-probabilities[site] for site in vertices(roles[1]))
        pass_cost = sum(probabilities) + (1+roles[1].bit_count())*bound
        row[label] = row['menu_pass'] if pass_cost < early_fail else row['both_mask']
        row[label+'_bit'] = confirm[0] if pass_cost < early_fail else row['both_bit']
    return row


def timed(data, limit):
    sample = data.loc[data.span>=limit].copy()
    single = sample.span < 2*limit
    for label in CHANNELS:
        keys = [label+suffix for suffix in ['','_paid','_group','_public','_one','_two','_either','_yes','_all']]
        keys = [key for key in keys if key in sample]
        sample.loc[single,keys] = sample.loc[single,'one'].values[:,None]*np.ones(len(keys),dtype=int)
        if label != 'direct':
            sample.loc[single,label+'_change'] = 0
    for key in ['menu_pass','menu_public','menu_select','menu_public_bit','menu_select_bit']:
        sample.loc[single,key] = sample.loc[single,'menu_one']
    for key in ['menu','top','both']:
        for suffix in ['_mask','_dept','_bit']:
            sample.loc[single,key+suffix] = sample.loc[single,'menu_one']
    return sample


def summary(data):
    fields = ['one'] + [name+suffix for name in CHANNELS for suffix in
                        ['_group','_public','_one','_two','_either','_change','_paid','']]
    fields += ['menu_one','menu_mask','top_mask','both_mask','menu_pass','menu_public','menu_select','both_bit','menu_public_bit','menu_select_bit']
    fields = [key for key in fields if key in data]
    return data.groupby('period')[fields].sum().T


def save_windows(frame, folder, stem):
    durations = [key for key in frame if key.endswith('_us')]
    if stem == 'split':
        print(frame[durations].quantile([.5,.95,1]).to_string())
        frame[['period','start',*durations]].to_csv(folder/'split_runtime.csv',index=False)
    frame = frame.drop(columns=durations)
    frame.to_csv(folder/(stem+'.csv'),index=False,float_format='%.12g')
    return frame


def interval(sample, repeats):
    pairs = [(name,other) for name in CHANNELS for other in ['one',name+'_group']]
    pairs += [('bit_paid','one'),('mask_paid','one'),('direct_either','one'),('both_mask','menu_one'),('menu_select','menu_one')]
    pairs += [('menu_select_bit','menu_one')]
    for period, windows in sample.groupby('period'):
        for name, other in pairs:
            yield dict(period=period, **paired(windows.assign(metric='messages'),name,other,repeats,True))


def run(full, region):
    optimizer()
    folder = OUT if full else OUT/'split_pilot'
    folder.mkdir(parents=True,exist_ok=True)
    if region in ['us','all']:
        frame = save_windows(pd.DataFrame(american(full,evaluate)),folder,'split')
        sample = timed(frame,5)
        print(summary(sample),flush=True)
        if full:
            pd.DataFrame(interval(sample,10000)).to_csv(folder/'split_intervals.csv',index=False)
            slots = np.unique(np.r_[frame.span,frame.span/2])
            records = []
            for limit in slots[slots>0]:
                batch = timed(frame,limit)
                records.append(dict(slot=limit,windows=len(batch),**summary(batch).sum(axis=1).to_dict()))
            pd.DataFrame(records).to_csv(folder/'split_curve.csv',index=False)
    for period, source in [('mozi',LASER),('transfer',LASER/'flying')]:
        if region not in [period,'all']:
            continue
        frame = pd.DataFrame(european(full,source,evaluate))
        frame['period'] = period
        frame['isolated'] = ~frame.duplicated(['level','epoch'],keep=False)
        frame = save_windows(frame,folder,'split_'+period)
        sample = timed(frame,5)
        totals = sample.groupby('level').sum(numeric_only=True)
        totals.to_csv(folder/('split_'+period+'_totals.csv'),columns=summary(sample).index)
        for name in ['bit','mask','direct','bit_paid','mask_paid','direct_either','menu_select_bit','menu_public','menu_select']:
            delta = 100*(1-totals[name]/(totals.menu_one if name.startswith('menu_') else totals.one))
            print(period,name,delta.agg(['min','median','max']).round(2).values,'extra',int((delta<0).sum()),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--region',choices=['all','us','mozi','transfer'],default='all')
    args = parser.parse_args()
    run(args.all,args.region)

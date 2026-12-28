import argparse
import gzip
import hashlib
from collections import Counter
from itertools import product

import numpy as np
import pandas as pd

from sky_archive import BASE
from sky_choice import vertices
from sky_commit import samples, trace
from sky_guard import switch
from sky_predict import estimate
from sky_projection import state_of
from sky_receipts import HOST, download, extract
from tmc_replay import DEST


def actions(start, names, edges, due, history, pairs, prior, advance=False):
    deadline = min(due)
    current, previous, _ = samples(history, deadline, 'received')
    if advance:
        deadline = int(current[1].value//10**9) - 1
    previous_bit = (previous[2].cover.values < 3).astype(int)
    lag = np.where(previous[-1] <= deadline, previous_bit, 2)
    probabilities = prior.loc[names].values[np.arange(len(names)), lag]
    passing = current[2].cover.values < 3
    known = current[2].available.values
    scores = np.where(current[-1] <= deadline, passing, probabilities)
    left, right = np.array([vertices(edge) for edge in edges]).T
    ranking = pairs.seconds.values * scores[left] * scores[right]
    baseline = edges[ranking.argmax()] if ranking.max() > 0 else 0
    durations = dict(zip(edges, map(int, pairs.seconds)))
    durations[0] = 0
    chosen, gain = switch(edges, durations, baseline, state_of(known), state_of(passing & known))

    def service(edge):
        if not edge:
            return (), pd.DatetimeIndex([])
        pair = pairs.iloc[edges.index(edge)]
        beginning = start + pd.Timedelta(seconds=int(pair.begin_s))
        timeline = pd.date_range(beginning, periods=int(pair.seconds)//5, freq='5s')
        return tuple(names[list(vertices(edge))]), timeline

    return service(baseline), service(chosen), current[1], gain


def extend(observations, hours, folder='contacts'):
    directory = BASE.parent/'tmc'/folder
    cached = directory/'additional.csv'
    if cached.exists():
        rows = pd.read_csv(cached, parse_dates=['epoch'])
        selected = rows[rows.epoch.dt.floor('h').isin(hours)]
        assert set(selected.epoch.dt.floor('h')) == hours
        for entry in selected.itertuples(index=False):
            assert (entry.epoch, entry.code) not in observations
            observations[entry.epoch, entry.code] = entry.cover
        return pd.read_csv(directory/'sources.csv').to_dict('records')
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for hour in sorted(hours):
        address = HOST + hour.strftime('%Y/%m/%d/LDAD/hfmetar/netCDF/%Y%m%d_%H00.gz')
        location = directory/hour.strftime('%Y%m%d_%H00.gz')
        blob = download(address, location)
        if blob is None:
            raise ValueError(address)
        if blob.startswith(b'\x1f\x8b'):
            blob = gzip.decompress(blob)
        if not location.exists():
            location.write_bytes(gzip.compress(blob, mtime=0))
        records.append(dict(url=address, filename=location.name, sha256_uncompressed=hashlib.sha256(blob).hexdigest()))
        for code, stamp, received, _, cloud in extract(blob, hour):
            types = dict(CLR=0, SKC=0, FEW=1, SCT=2, BKN=3, OVC=4, VV=4)
            level = max([types.get(layer, -1) for layer in cloud]+[-1])
            key = pd.Timestamp(stamp, unit='s'), code
            assert key not in observations
            observations[key] = level
    return records


def evaluate(original, alternative, observations, mode, epoch):
    weights = {}
    for sign, (pair, times) in [(-1, original), (1, alternative)]:
        if not pair:
            continue
        if mode=='snapshot':
            dates = [epoch]*len(times)
        else:
            dates = getattr(times, mode)('5min')
        for moment, multiplicity in Counter(dates).items():
            weights.setdefault(moment, []).append((pair, sign*5*multiplicity))
    lower = upper = missing = 0
    for moment, items in weights.items():
        sites = sorted({site for pair, _ in items for site in pair})
        cover = {site:observations.get((moment,site), -1) for site in sites}
        unknown = [site for site in sites if cover[site]<0]
        known = {site for site in sites if 0<=cover[site]<3}
        outcomes = []
        missing += len(unknown)
        for bits in product([False,True], repeat=len(unknown)):
            live = known | {site for site, bit in zip(unknown,bits) if bit}
            outcomes.append(sum(value for pair,value in items if live.issuperset(pair)))
        lower += min(outcomes)
        upper += max(outcomes)
    return {'lower':lower,'upper':upper,'missing':missing,'complete':int(not missing),
            'positive':int(lower>0),'negative':int(upper<0),'flat':int(lower==upper==0)}


def run(full, fetch, advance=False):
    windows = pd.read_csv(DEST/('reporting.csv' if advance else 'policy_windows.csv'), parse_dates=['start'])
    target = windows.query('span>=5 and gain>0' if advance else 'seconds==5 and gain>0').set_index('start')
    prior = estimate()
    reports = []
    decisions = []
    for period, folder in [('mozi', BASE), ('transfer', BASE/'flying')]:
        reports.append(pd.read_parquet(folder/'arrivals.parquet'))
        part = target[target.period==period]
        if not full:
            part = part.iloc[:3]
        for start, metric, names, edges, due, history, pairs in trace(True, folder):
            if metric!='seconds' or start not in part.index:
                continue
            original, alternative, epoch, gain = actions(start, names, edges, due, history, pairs, prior, advance)
            assert gain==part.loc[start,'gain']
            decisions.append((period, start, original, alternative, epoch, gain))
    archive = pd.concat(reports).set_index(['epoch','code']).cover
    assert archive.index.is_unique and len(decisions)==(len(target) if full else 6)
    available = set(archive.index.get_level_values('epoch').floor('h'))
    required = {moment.ceil('5min').floor('h') for _,_,original,alternative,_,_ in decisions
                for _,times in (original,alternative) for moment in times}
    required |= {moment.floor('h') for _,_,original,alternative,_,_ in decisions
                 for _,times in (original,alternative) for moment in times}
    print('additional hours', len(required-available), flush=True)
    observations = archive.to_dict()
    if fetch:
        directory = 'reporting_contacts' if advance else 'contacts'
        records = extend(observations, required-available, directory)
        if full:
            pd.DataFrame(records).to_csv(BASE.parent/'tmc'/directory/'sources.csv', index=False)
    rows = []
    for period,start,original,alternative,epoch,gain in decisions:
        for mode in ('snapshot','floor','ceil'):
            outcomes = evaluate(original,alternative,observations,mode,epoch)
            if mode=='snapshot':
                assert outcomes['lower']==gain
            rows.append(dict(period=period,start=start,mode=mode,passive=' '.join(original[0]),
                             selected=' '.join(alternative[0]),gain=gain,**outcomes))
    frame = pd.DataFrame(rows)
    print(frame.groupby(['period','mode']).sum(numeric_only=True).to_string())
    print(frame.groupby('mode').sum(numeric_only=True).to_string())
    envelope = frame[frame['mode']!='snapshot'].groupby('start').lower.min()
    print('adverse timing per contact',envelope.sum(),'positive',(envelope>0).sum())
    name = 'contact' if full and fetch else ('contact_partial' if full else 'contact_smoke')
    frame.to_csv(DEST/(('reporting_' if advance else '')+name+'.csv'), index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--advance', action='store_true')
    args = parser.parse_args()
    run(args.all, args.fetch, args.advance)

import numpy as np
import pandas as pd
from sky_adaptive import union
from sky_archive import BASE
from sky_imagery import SPLIT


def trace(full,folder=BASE):
    tag = '' if full else '_pilot'
    frame = pd.read_parquet(folder/('arrivals'+tag+'.parquet'))
    assert not frame.duplicated(['epoch','code']).any()
    assert (frame.received>=frame.epoch).all() and (frame.modified>=frame.epoch).all()
    entries = frame.set_index(['epoch','code']).sort_index()
    rises = pd.read_parquet(folder/'rises.parquet').set_index(['start','code']).sort_index()
    passes = pd.read_parquet(folder/'passes_5_10.parquet')
    passes = passes[(passes.region=='US')&(passes.start>=SPLIT)]
    epochs = entries.index.get_level_values(0).unique()
    for start,block in passes.groupby('start'):
        slots = rises.loc[start].sort_index()
        names = slots.index
        left, right = names.get_indexer(block.left),names.get_indexer(block.right)
        dates = (slots.rise.astype('int64')//10**9).values
        opening = int(dates.min())
        latest = pd.Timestamp(opening,unit='s').floor('5min')
        records = []
        for lag in [0,1]:
            epoch = latest-pd.Timedelta(minutes=5*lag)
            if epoch not in epochs:
                if not full:
                    continue
                recent = pd.DataFrame(index=names,columns=['received','modified','cover'],dtype=float)
                recent['received'] = recent['modified'] = pd.NaT
            else:
                recent = entries.loc[epoch].reindex(names)
            recent = recent.assign(available=recent.cover.fillna(-1)>=0)
            records.append((lag,epoch,recent))
        if not records:
            continue
        for metric in ['seconds','exposure']:
            order = np.argsort(-block[metric].values,kind='stable')
            terms = tuple((1<<int(left[idx]))|(1<<int(right[idx])) for idx in order)
            schedule = np.minimum(dates[left], dates[right])[order]
            assert min(schedule)==opening and union(terms)==(1<<len(slots))-1
            yield start,metric,names,terms,schedule,records,block.iloc[order]


def samples(records, opening, clock):
    frames = []
    for lag,epoch,rows in records:
        arrival = (rows[clock].astype('int64')//10**9).values
        readable = np.where(rows.available.values,arrival,np.inf)
        frames.append((lag,epoch,rows,readable))
    if len(frames) == 2:
        chosen = next((item for item in frames if item[-1].min() <= opening),frames[-1])
        frames.append(('arrived',*chosen[1:]))
    return frames

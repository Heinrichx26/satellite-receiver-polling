import gzip
import hashlib
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import requests
from scipy.io import netcdf_file
import numpy as np
import pandas as pd
from sky_archive import BASE, save
from sky_surface import STATIONS
from sky_imagery import SPLIT


HOST = 'https://madis-data.ncep.noaa.gov/madisPublic/data/archive/'


DIRECTORY = BASE/'receipts'


CONNECTION = threading.local()


CODES = [('K'+code).encode() for code in STATIONS]


def download(url, filename):
    if filename.exists():
        return gzip.decompress(filename.read_bytes())
    if not hasattr(CONNECTION, 'client'):
        CONNECTION.client = requests.Session()
    for attempt in range(4):
        try:
            time.sleep(.3)
            response = CONNECTION.client.get(url, timeout=(12,42))
            if response.status_code == 404:
                return None
            response.raise_for_status()
            if not response.content.startswith((b'\x1f\x8b',b'CDF')):
                raise ValueError('Invalid archive '+url)
            return response.content
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**(attempt+1))


def extract(blob, hour):
    content = gzip.decompress(blob) if blob.startswith(b'\x1f\x8b') else blob
    with netcdf_file(io.BytesIO(content),mmap=False) as source:
        variables = source.variables
        assert variables['receivedTime'].long_name == b'time data was received'
        assert variables['observationTime'].long_name == b'time of observation'
        names = np.char.strip(variables['stationId'][:].copy().view('S6').ravel())
        rows = np.flatnonzero(np.isin(names,CODES))
        layers = variables['skyCvr'][rows].copy().view('S8').reshape(len(rows),3)
        times = np.array([variables[name][rows] for name in ['observationTime','receivedTime','modifyTime']],dtype=float).T
        observations = []
        for name, codes, values in zip(names[rows], layers, times):
            stamp, received, edited = values
            assert hour.timestamp() <= stamp < hour.timestamp()+3600 and stamp%300 == 0
            assert abs(received-stamp) < 86400 and abs(edited-stamp) < 86400
            cloud = [code.decode().strip() for code in codes if code.strip()]
            observations.append([name.decode()[1:],int(stamp),int(received),int(edited),cloud])
        return observations


def snapshot(hour):
    label = hour.strftime('%Y%m%d_%H00')
    path = DIRECTORY/(label+'-records.json')
    url = HOST+hour.strftime('%Y/%m/%d/LDAD/hfmetar/netCDF/')+label+'.gz'
    if not path.exists():
        blob = download(url,DIRECTORY/(label+'.gz'))
        if blob is None:
            return None
        values = extract(blob,hour)
        save(path,dict(url=url,sha256=hashlib.sha256(blob).hexdigest(),observations=values))
    record = json.loads(path.read_text())
    assert record['url'] == url
    return record['observations']


def schedule():
    frame = pd.read_parquet(BASE/'passes_5_10.parquet')
    return frame[(frame.region=='US') & (frame.start>=SPLIT)].drop_duplicates('start').start


def collect(full,workers,folder=BASE):
    DIRECTORY.mkdir(exist_ok=True)
    if folder==BASE:
        epochs = schedule()
        hours = sorted(set().union(*(set((epochs-pd.Timedelta(minutes=lead)).dt.floor('h')) for lead in [0,5,10])))
    else:
        epochs = pd.read_parquet(folder/'rises.parquet').groupby('start').rise.min().dt.floor('5min')
        hours = sorted(set(epochs.dt.floor('h')) | set((epochs-pd.Timedelta(minutes=5)).dt.floor('h')))
    if not full:
        hours = [hours[0],hours[len(hours)//2],hours[-1]]
    missing = []
    observations = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index,values in enumerate(pool.map(snapshot,hours)):
            if values is None:
                missing.append(str(hours[index]))
            else:
                observations.extend(values)
            if not full or index%40==39:
                print(index+1,len(hours),hours[index],len(observations),len(missing),flush=True)
    frame = pd.DataFrame(observations,columns=['code','epoch','received','modified','layers'])
    labels = dict(CLR=0,SKC=0,FEW=1,SCT=2,BKN=3,OVC=4,VV=4)
    frame['cover'] = frame.layers.map(lambda codes:max([labels.get(code,-1) for code in codes]+[-1]))
    frame['layers'] = frame.layers.map(' '.join)
    for field in ['epoch','received','modified']:
        frame[field] = pd.to_datetime(frame[field],unit='s')
    if folder!=BASE:
        save(folder/'coverage.json',dict(requested=len(hours),missing=missing))
        print('archive',len(hours),'hours; missing',missing,'reports',len(frame))
        assert len(frame) and not missing
        frame.to_parquet(folder/'arrivals.parquet',index=False)
        return
    surface = pd.read_parquet(BASE/'surface.parquet')
    frame['local'] = surface.values[surface.index.get_indexer(frame.epoch),surface.columns.get_indexer(frame.code)]
    frame.loc[~frame.epoch.isin(surface.index),'local'] = np.nan
    known = frame[(frame.cover>=0)&frame.local.notna()]
    print(len(frame),len(known),'agreement',((known.cover<3)==(known.local<3)).mean(),
          'duplicates',frame.duplicated(['code','epoch']).sum(),'missing',missing,flush=True)
    print((frame.received-frame.epoch).dt.total_seconds().quantile([0,.025,.5,.975,1]).to_dict())
    tag = '' if full else '_pilot'
    frame.to_parquet(BASE/('arrivals'+tag+'.parquet'),index=False)
    save(DIRECTORY/('coverage'+tag+'.json'),dict(requested=len(hours),missing=missing))

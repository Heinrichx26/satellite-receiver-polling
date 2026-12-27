import argparse
import ast
import copy
import importlib
import json
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from sky_archive import BASE
from sky_predict import estimate
from tmc_benchmark_sources import DEST as VENDOR, MODELS
from tmc_replay import DEST

WIDTH = 96
HORIZON = 12
SPLIT = pd.Timestamp('2025-09-16')
STOP = pd.Timestamp('2025-10-01')
DEVICE = 'cuda'


def architecture(name,channels):
    sys.path.insert(0,str(VENDOR))
    script,entry = MODELS[name]
    folder = VENDOR/'ts_benchmark'/'baselines'/name
    wrapper = ast.parse((folder/(name+'.py')).read_text(encoding='utf-8'))
    config = next(ast.literal_eval(node) for node in ast.walk(wrapper) if isinstance(node,ast.Dict) and len(node.keys)>5)
    config.update(enc_in=channels,dec_in=channels,c_out=channels,seq_len=WIDTH,pred_len=HORIZON,
                  task_name='long_term_forecast',device=DEVICE,batch_size=32)
    package = importlib.import_module('ts_benchmark.baselines.'+name+'.models.'+script)
    return getattr(package,entry)(SimpleNamespace(**config)).to(DEVICE),config


def invoke(model,name,features):
    if name in ('patchmlp','amplifier'):
        prediction = model(features,None,None,None)
    else:
        prediction = model(features)
    if name=='duet':
        return prediction
    return prediction,0.


def training(tiny):
    frame = pd.read_parquet(BASE/'surface.parquet').asfreq('5min')
    frame = frame[frame.index<STOP]
    binary = (frame<3).astype(float).where(frame.notna())
    marginal = binary.loc[binary.index<SPLIT].mean()
    values = binary.ffill().fillna(marginal).to_numpy(dtype=np.float32)
    targets = binary.to_numpy(dtype=np.float32)
    raw = torch.tensor(values,device=DEVICE)
    labels = torch.tensor(targets,device=DEVICE)
    history = raw.unfold(0,WIDTH,1).transpose(1,2)[:-HORIZON]
    future = labels[WIDTH:].unfold(0,HORIZON,1).transpose(1,2)
    valid = np.isfinite(targets).sum(1)
    times = frame.index[WIDTH:len(frame)-HORIZON+1]
    complete = valid[WIDTH:len(frame)-HORIZON+1]>0
    before = np.flatnonzero((times+pd.Timedelta(minutes=5*(HORIZON-1))<SPLIT) & complete)
    after = np.flatnonzero((times>=SPLIT) & complete)
    if tiny:
        before,after = before[:96],after[:64]
    print('examples',len(before),len(after),len(frame.columns),flush=True)
    return frame.columns,history,future,torch.tensor(before,device=DEVICE),torch.tensor(after,device=DEVICE)


def history_at_epoch(stations,tiny):
    reference = pd.read_csv(DEST/'policy_windows.csv',parse_dates=['start']).query('seconds==5 and eligible==1')
    features = []
    dates = []
    prior = estimate().loc[stations,2].values
    for period in ['mozi','transfer']:
        folder = BASE if period=='mozi' else BASE/'flying'
        reports = pd.read_parquet(folder/'arrivals.parquet')
        rise = pd.read_parquet(folder/'rises.parquet').groupby('start').rise.min()
        cover = reports.pivot(index='epoch',columns='code',values='cover').reindex(columns=stations)
        receipts = reports.pivot(index='epoch',columns='code',values='received').reindex(columns=stations)
        starts = reference.query('period==@period').start
        for start in starts.head(12) if tiny else starts:
            epoch = rise.loc[start].floor('5min')
            timeline = pd.date_range(end=epoch,periods=WIDTH+1,freq='5min')[:-1]
            local = cover.reindex(timeline).values
            valid = (local>=0) & (receipts.reindex(timeline).values<=epoch.to_datetime64())
            window = np.where(valid,local<3,np.nan)
            filled = pd.DataFrame(window).ffill().to_numpy()
            features.append(np.where(np.isnan(filled),prior,filled))
            dates.append((period,start,epoch,int(valid.sum())))
    return torch.tensor(np.asarray(features),device=DEVICE,dtype=torch.float32),dates


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def learn(data,testing,name,seed,tiny):
    seed_all(seed)
    stations,history,future,before,after = data
    features,dates = testing
    model,settings = architecture(name,len(stations))
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
    best = float('inf')
    trace = []
    started = time.monotonic()
    for epoch in range(1 if tiny else 10):
        model.train()
        order = before[torch.randperm(len(before),device=DEVICE)]
        for chosen in order.split(32):
            if len(chosen)<2:
                continue
            target = future[chosen]
            forecast,extra = invoke(model,name,history[chosen])
            assert forecast.shape==target.shape
            keep = torch.isfinite(target)
            loss = (forecast[keep]-target[keep]).square().mean()+extra
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            forecast = torch.cat([invoke(model,name,history[chosen])[0][:,0] for chosen in after.split(32)])
            score = torch.nanmean((forecast.clamp(0,1)-future[after,0]).square()).item()
        assert np.isfinite(score) and torch.isfinite(forecast).all()
        trace.append(score)
        if score<best:
            best = score
            saved = copy.deepcopy(model.state_dict())
        if epoch>=int(np.argmin(trace))+3:
            break
    model.load_state_dict(saved)
    model.eval()
    with torch.no_grad():
        output = torch.cat([invoke(model,name,part)[0][:,0] for part in features.split(32)])
        assert torch.isfinite(output).all()
    table = pd.DataFrame(output.clamp(0,1).cpu().numpy(),columns=stations)
    meta = pd.DataFrame(dates,columns=['period','start','epoch','observed'])
    stats = dict(model=name,seed=seed,settings=settings,validation=trace,seconds=time.monotonic()-started,
                 parameters=sum(parameter.numel() for parameter in model.parameters()))
    print(name,seed,'validation',round(best,5),'epochs',len(trace),'time',round(stats['seconds'],2),flush=True)
    target = DEST/('forecast_smoke' if tiny else 'forecasts')
    target.mkdir(exist_ok=True)
    label = name+'_'+str(seed)
    pd.concat([meta,table],axis=1).to_csv(target/(label+'.csv'),index=False)
    (target/(label+'.json')).write_text(json.dumps(stats,indent=1),encoding='utf-8')


def run(args):
    torch.set_num_threads(3)
    data = training(not args.all)
    evaluation = history_at_epoch(data[0],not args.all)
    for seed in args.seeds:
        for name in args.models:
            learn(data,evaluation,name,seed,not args.all)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--models',nargs='+',default=list(MODELS))
    parser.add_argument('--seeds',nargs='+',type=int,default=[17])
    run(parser.parse_args())

import numpy as np
import pandas as pd
from contacts import sites_xyz
from sky_slant import trajectory


def deadlines(start, frame, sites, catalog):
    names = sorted(set(frame.left)|set(frame.right))
    step = 5
    finish = frame.finish.iat[0]
    earlier = start-pd.Timedelta(minutes=20)
    length = int((finish-earlier).total_seconds()/step)
    track = trajectory(earlier,length,catalog[frame.issued.iat[0]])
    origin, up = sites_xyz([sites[name] for name in names])
    delta = track[:,None,:] - origin[None,:,:]
    sine = (delta * up[None,:,:]).sum(axis=-1)/np.linalg.norm(delta,axis=-1)
    above = sine >= np.sin(np.deg2rad(5))
    rows = []
    for index, code in enumerate(names):
        chosen = frame[(frame.left==code)|(frame.right==code)]
        entry = int(chosen.begin_s.min())
        tick = int((start-earlier).total_seconds()+entry)//step
        assert sine[tick,index] >= np.sin(np.deg2rad(10)) - 1e-8
        missed = np.flatnonzero(~above[:tick,index])
        assert len(missed)
        rise = int(missed[-1]+1)
        assert rise < tick
        rows.append(dict(start=start,code=code,rise=earlier+pd.Timedelta(seconds=rise*step),
                         visible=start+pd.Timedelta(seconds=entry),lead=(tick-rise)*step))
    return rows

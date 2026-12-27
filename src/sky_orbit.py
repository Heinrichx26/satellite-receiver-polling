from itertools import combinations
import numpy as np
import pandas as pd
import contacts
from sky_archive import reports


def positions(day, sites, step, record):
    offset = (day.date() - contacts.START).days
    original = contacts.snapshot
    contacts.snapshot = lambda when: record
    try:
        paths = [contacts.day_paths(index, sites, step, origin_day=offset) for index in (offset, offset + 1)]
    finally:
        contacts.snapshot = original
    split = day.hour * 3600 // step
    return tuple(np.concatenate((early[split:], late[:split])) for early, late in zip(*paths))


def arcs(day, sites, tracks, step, cutoff, issued):
    distance, sine, dark, age = tracks
    visible = dark & (sine >= np.sin(np.deg2rad(cutoff)))
    active = np.flatnonzero(visible.sum(axis=1) >= 2)
    if not len(active):
        return
    for run in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
        start = day + pd.Timedelta(seconds=int(run[0]) * step)
        finish = day + pd.Timedelta(seconds=int(run[-1]+1) * step)
        assert 0 < (finish - start).total_seconds() < 1800
        assert (start - issued).total_seconds() >= 24 * 3600
        for left, right in combinations(np.flatnonzero(visible[run].any(axis=0)), 2):
            indices = run[visible[run, left] & visible[run, right]]
            if not len(indices):
                continue
            assert np.all(np.diff(indices) == 1)
            product = distance[indices, left] * distance[indices, right]
            air = 1 / sine[indices, left] + 1 / sine[indices, right] - 2
            pair_xyz, _ = contacts.sites_xyz([sites[left], sites[right]])
            baseline = np.linalg.norm(pair_xyz[0] - pair_xyz[1])
            yield dict(start=start, finish=finish, issued=issued, left=sites[left][0], right=sites[right][0],
                       begin_s=int(indices[0] - run[0]) * step, seconds=len(indices) * step,
                       exposure=step * np.sum((800 ** 2 / product) ** 2 * np.exp(-0.1 * air)),
                       km=baseline, age_days=float(age[indices].max()))

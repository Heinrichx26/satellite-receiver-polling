import ctypes
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from sky_certificate import cover
from sky_choice import vertices
from sky_guard import switch
from tmc_terminal import report_masks


@lru_cache(maxsize=1)
def optimizer():
    source = Path(__file__).resolve().with_suffix('.cpp')
    folder = source.parents[1]/'results'/'tmc'/'build'
    folder.mkdir(parents=True, exist_ok=True)
    library = folder/('split.dll' if sys.platform == 'win32' else 'split.so')
    if not library.exists() or source.stat().st_mtime_ns > library.stat().st_mtime_ns:
        flags = ['-static-libgcc','-static-libstdc++','-static'] if sys.platform == 'win32' else ['-fPIC']
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-shared',*flags,
                        str(source),'-o',str(library)], check=True)
    solve = ctypes.CDLL(str(library)).solve_split
    numbers = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    masks = np.ctypeslib.ndpointer(dtype=np.uint32, ndim=1, flags='C_CONTIGUOUS')
    solve.argtypes = [masks, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                      numbers, ctypes.c_int, ctypes.c_int, ctypes.c_int, numbers]
    solve.restype = None
    return solve


def input_witness(edges, duration, plans, roles, live, known):
    failed = known & ~live
    winner = next((edge for edge in edges if edge & live == edge), 0)
    threshold = min(0 if failed & plan else duration[plan] for plan in plans)
    required = forced = 0
    pairs = []
    if duration[winner] > threshold:
        required = winner
        for plan in plans:
            failures = plan & failed
            if failures.bit_count() == 2:
                pairs.append(vertices(failures))
            else:
                forced |= failures
    evidence = cover(forced, pairs)
    first = (roles[0] & ~live) | required, (roles[1] & ~failed) | evidence
    return required.bit_count() + evidence.bit_count(), first


def residual(edges, duration, plans, available, invalidations, passed, failed):
    possible = available & ~failed
    open_fail = invalidations & ~passed
    viable = 0
    threshold = min(0 if plan & failed else duration[plan] for plan in plans)
    for plan in plans:
        if not plan & failed:
            viable |= plan & open_fail
    positive = negative = singles = 0
    for edge in edges:
        if edge & ~(possible | passed):
            continue
        negative |= viable & ~edge
        missing = edge & possible
        if not missing:
            break
        if not (missing & singles) and (duration[edge] > threshold or viable & ~edge):
            positive |= missing
        if missing.bit_count() == 1:
            singles |= missing
    return positive, negative


@dataclass
class Instance:
    edges: tuple
    duration: dict
    plan: int
    wins: int
    fails: int
    higher: int
    outside: int
    public: np.ndarray
    forecast: np.ndarray

    def optimize(self, channel, grouped=False, early=None, prior=None):
        probabilities = self.forecast if prior is None else prior
        assert 0 < len(probabilities) == len(self.forecast) <= 31 and 0 <= channel <= 2
        width = 0
        if probabilities.ndim == 2:
            width = len(probabilities)
            assert probabilities.shape == (width,2) and np.all(probabilities>=0)
            assert np.all(probabilities.sum(axis=1)<=1+1e-12)
            probabilities = probabilities.T.ravel()
        answer = np.zeros(6)
        if early is not None:
            assert not (early[0] & ~self.wins or early[1] & ~self.fails)
            answer[:2] = early
        optimizer()(np.asarray(self.edges,dtype=np.uint32),len(self.edges),self.higher,
                    self.plan,self.wins,self.fails,np.ascontiguousarray(probabilities,dtype=np.float64),
                    width, channel, int(grouped) if early is None else -1,answer)
        return (int(answer[0]),int(answer[1])), answer[2], tuple(map(int,answer[3:]))

    def modes(self):
        return [(self.wins,self.fails),(self.outside,self.fails),(self.wins,0)]

    def play(self, early, live, known, plans=None, roles=None):
        return deliver(self.edges,self.duration,plans if plans is not None else [self.plan],
                       roles or (self.wins,self.fails),early,live,known)


def instance(edges, values, previous, cached, prior):
    forecast = prior[np.arange(len(prior)), np.where(cached, previous.astype(int), 2)]
    left, right = np.array([vertices(edge) for edge in edges]).T
    plan = edges[np.argmax(values * forecast[left] * forecast[right])]
    duration = dict(zip(edges, map(int,values)))
    duration[0] = 0
    roles = report_masks(edges,duration,[plan],(1 << len(prior))-1,0,0)
    higher = int((values > duration[plan]).sum())
    outside = 0
    for edge in edges[:higher]:
        outside |= edge & ~plan
    return Instance(edges,duration,plan,*roles,higher,outside & roles[0],prior[:,2],forecast)


def deliver(edges, duration, plans, roles, early, live, known):
    wins, fails = roles
    passes, negatives = early
    assert not (passes & ~wins or negatives & ~fails or live & ~known)
    failed = known & ~live
    sent = (passes & live) | (negatives & failed)
    needed, invalid = residual(edges,duration,plans,wins ^ passes,fails ^ negatives,sent & live,sent & failed)
    replies = (needed & live) | (invalid & failed)
    asked = (needed | invalid).bit_count()
    first = sent.bit_count()
    entire = (wins & live) | (fails & failed)
    received = sent | replies
    for plan in plans:
        full = switch(edges,duration,plan,known,live)
        assert switch(edges,duration,plan,received,received & live) == full
        assert switch(edges,duration,plan,entire if asked else sent,(entire if asked else sent) & live) == full
    return (entire.bit_count()+1 if asked else first, received.bit_count()+bool(asked),
            received.bit_count()+asked, first, replies.bit_count(), asked)

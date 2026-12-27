from functools import lru_cache
import numpy as np
import pandas as pd


@lru_cache(maxsize=12)
def draws(days, span, repeat):
    generator = np.random.default_rng(934791 + span + days)
    blocks = (days + span - 1) // span
    first = generator.integers(0, days, (repeat, blocks, 1))
    indices = ((first + np.arange(span)) % days).reshape(repeat, -1)[:, :days]
    counts = np.zeros((repeat,days), dtype=np.float64)
    np.add.at(counts, (np.arange(repeat)[:,None], indices), 1)
    assert (counts.sum(axis=1) == days).all()
    return counts


def paired(sample, numerator, denominator, repeat, decrease=False):
    day = sample.start.dt.floor('D')
    axis = pd.date_range(day.min(),day.max(),freq='D')
    values = sample[[numerator,denominator]]
    assert values.notna().all().all()
    totals = values.groupby(day).sum().reindex(axis,fill_value=0.).to_numpy(dtype=float)
    sign = -1 if decrease else 1
    tested, reference = totals.sum(axis=0)
    delta = sign*(values[numerator]-values[denominator])
    result = dict(metric=sample.metric.iat[0],tested=numerator,baseline=denominator,criterion='saving' if decrease else 'gain',
                  windows=len(sample),days=len(axis),nonempty=day.nunique(),better=int((delta>1e-9).sum()),
                  worse=int((delta<-1e-9).sum()),total=tested,reference=reference,relative=sign*(tested/reference-1),
                  difference=delta.mean(),total_difference=delta.sum())
    for span in [7,14]:
        replicas = draws(len(axis),span,repeat) @ totals
        assert (replicas[:,1]>0).all()
        ratios = sign*(replicas[:,0]/replicas[:,1]-1)
        lower,upper = np.quantile(ratios,[.025,.975])
        result['low'+str(span)] = lower
        result['high'+str(span)] = upper
    return result

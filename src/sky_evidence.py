import json
import pandas as pd
from sky_archive import BASE


def lifetime():
    catalog = json.loads((BASE/'lifetimes.json').read_text())
    limit = pd.Timestamp(catalog['end'])
    frame = pd.read_parquet(BASE/'passes_5_10.parquet')
    assert not ((frame.start<limit)&(frame.finish>limit)).any()
    return limit


def selects(data,period):
    if period=='transfer':
        return data
    if period=='beforeJan':
        return data.loc[data.start<pd.Timestamp('2026-01-01')]
    return data.loc[data.start<lifetime()]

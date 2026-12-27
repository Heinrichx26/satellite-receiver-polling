import pandas as pd
from sky_archive import BASE
from sky_imagery import SPLIT


def estimate():
    training = pd.read_parquet(BASE/'surface.parquet').asfreq('5min')
    train = training[training.index<SPLIT.floor('D')]
    previous = train.shift()
    prior = {}
    for name in [0,1,2]:
        valid = train.notna()
        if name < 2:
            valid &= previous.notna() & ((previous<3)==name)
        prior[name] = (1+(valid & (train<3)).sum())/(2+valid.sum())
    return pd.DataFrame(prior)

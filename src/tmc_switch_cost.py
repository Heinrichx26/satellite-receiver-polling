import argparse

import numpy as np
import pandas as pd

from tmc_sources import OUT


def schedule(contacts):
    frame = contacts.pivot(index=['period','start'], columns='mode', values='lower')
    assert frame.notna().all().all() and frame.snapshot.gt(0).all()
    frame['service'] = frame[['floor', 'ceil']].min(axis=1)
    for label, data in [('pooled', frame), *frame.groupby('period')]:
        cutoffs = np.unique(np.r_[0, data.snapshot])
        for lower, upper in zip(cutoffs, cutoffs[1:]):
            chosen = data.loc[data.snapshot > lower]
            assert chosen.snapshot.ge(upper).all()
            count = len(chosen)
            service = chosen.service.sum()
            yield dict(period=label, lower=lower, upper=upper, switches=count,
                       snapshot=chosen.snapshot.sum()-count*lower, service=service-count*lower,
                       left_limit=service-count*upper, zero=service/count if lower <= service/count < upper else np.nan)


def run(full):
    name = 'reporting_contact.csv' if full else 'reporting_contact_smoke.csv'
    contacts = pd.read_csv(OUT/name)
    table = pd.DataFrame(schedule(contacts))
    folder = OUT if full else OUT/'reporting_pilot'
    folder.mkdir(exist_ok=True)
    table.to_csv(folder/'reporting_switching.csv', index=False)
    for label, entries in table.groupby('period'):
        print(label, len(entries), 'intervals;', entries.service.iloc[0], 's;', entries.zero.dropna().tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    run(parser.parse_args().all)

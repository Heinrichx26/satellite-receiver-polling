import argparse
import hashlib

import numpy as np
import pandas as pd
from sgp4.io import verify_checksum

from inputs import fetch
from sky_archive import BASE, OUT
from sky_deadline import deadlines
from sky_orbit import arcs, positions


def check_slots(folder, archive):
    reports = pd.read_parquet(folder / 'arrivals.parquet').sort_values('epoch')
    delay = (reports.received - reports.epoch).dt.total_seconds().expanding().median()
    times = pd.read_parquet(folder / 'rises.parquet').groupby('start').rise.agg(['min', 'size'])
    slots = pd.read_parquet(archive / 'slots_elastic.parquet')
    for start, block in slots.groupby('start'):
        deadline, count = times.loc[start]
        epoch = deadline.floor('5min')
        span = int((deadline - epoch).total_seconds())
        limit = epoch.normalize() - pd.Timedelta(days=1)
        previous = int(reports.epoch.searchsorted(limit))
        median = delay.iloc[previous - 1] if previous else np.inf
        for row in block.itertuples():
            rounds = min(count, span // row.seconds)
            launches = span - row.seconds * np.arange(rounds, 0, -1)
            deferred = int((launches >= median).sum()) or rounds
            assert (rounds, deferred) == (row.slots, row.deferred)
    return len(slots)


def read_orbit(row):
    reply = fetch(row.url)
    assert hashlib.sha256(reply.content).hexdigest() == row.source_sha256
    lines = reply.text.splitlines()
    first = next(index for index, line in enumerate(lines) if line.startswith(f'1 {row.satellite}U'))
    pair = lines[first:first + 2]
    verify_checksum(*pair)
    assert pair[1].startswith(f'2 {row.satellite} ')
    return dict(tle=pair)


def check_orbits(folder, satellite, all_days, laser=False):
    locations_file = (folder if laser else BASE) / 'locations.csv'
    sites = pd.read_csv(locations_file, float_precision='round_trip').iloc[:, :4]
    locations = {row[0]:list(row) for row in sites.itertuples(index=False, name=None)}
    passes = pd.read_parquet(folder / ('passes.parquet' if laser else 'passes_5_10.parquet'))
    rises = pd.read_parquet(folder / 'rises.parquet')
    entries = pd.read_csv(BASE / 'orbits.csv', parse_dates=['issued'])
    catalog = entries[entries.satellite == satellite].set_index('issued')
    days = (passes.start - pd.Timedelta(hours=15)).dt.normalize() + pd.Timedelta(hours=15)
    cached = {}
    for day, expected in passes.groupby(days):
        issued = expected.issued.iloc[0]
        assert expected.issued.nunique() == 1 and issued <= day - pd.Timedelta(hours=24)
        if issued not in cached:
            cached[issued] = read_orbit(catalog.loc[issued])
        tracks = positions(day, list(locations.values()), 5, cached[issued])
        rebuilt = pd.DataFrame(arcs(day, list(locations.values()), tracks, 5, 10, issued))
        if satellite == 41731:
            cutoff = pd.Timestamp('2026-01-25 22:15')
            rebuilt = rebuilt.loc[rebuilt.finish <= cutoff if laser else rebuilt.start < cutoff]
        fields = ['start', 'finish', 'left', 'right', 'begin_s', 'seconds']
        pd.testing.assert_frame_equal(expected[fields].reset_index(drop=True), rebuilt[fields].reset_index(drop=True), check_dtype=False)
        events = [event for start, block in rebuilt.groupby('start') for event in deadlines(start, block, locations, cached)]
        actual = pd.DataFrame(events).set_index(['start', 'code']).rise.sort_index()
        reference = rises[rises.start.isin(expected.start)].set_index(['start', 'code']).rise.sort_index()
        pd.testing.assert_series_equal(actual, reference)
        print(satellite, 'Europe' if laser else 'United States', day, len(rebuilt), 'pairs verified')
        if not all_days:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--geometry', choices=['sample', 'all'])
    options = parser.parse_args()
    checked = 0
    for source, directory, catalog_number in [(BASE, OUT, 41731), (BASE/'flying', OUT/'flying', 42831)]:
        checked += check_slots(source, directory)
        if options.geometry:
            check_orbits(source, catalog_number, options.geometry == 'all')
            laser_sites = BASE.parent/'tmc/laser'
            if catalog_number == 42831:
                laser_sites = laser_sites/'flying'
            check_orbits(laser_sites, catalog_number, options.geometry == 'all', laser=True)
    print(checked, 'feasible launch schedules verified')

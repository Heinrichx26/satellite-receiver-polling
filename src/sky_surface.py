import io
import pandas as pd
from sky_archive import BASE, CORE, archive, OUT


STATIONS = [name for name in CORE if name != 'PHNL']


SOURCE = 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py'


SKY = ['skyc1','skyc2','skyc3','skyc4']


def station(code):
    params = dict(station=code, data=SKY+['metar'], year1=2025, month1=8, day1=1,
                  year2=2026, month2=1, day2=28, tz='Etc/UTC', format='onlycomma', report_type=1)
    raw = archive(code+'-5min',SOURCE,params)
    records = pd.read_csv(io.BytesIO(raw),parse_dates=['valid'],na_values=['M'],low_memory=False)
    assert set(records.station) == {code} and records.valid.notna().all()
    records = records.drop_duplicates('valid',keep=False).sort_values('valid').set_index('valid')
    layers = records[SKY].apply(lambda field:field.astype('string').str.strip())
    levels = dict(CLR=0,SKC=0,FEW=1,SCT=2,BKN=3,OVC=4,VV=4)
    cover = layers.apply(lambda field:field.map(levels)).max(axis=1)
    body = records.metar.fillna('').str.split(' RMK ').str[0]
    cover = cover.mask(cover.isna() & body.str.contains(r'\b(?:SKC|CLR)\b'),0)
    cover = cover.mask(body.str.contains(r'\bVV(?:\d{3}|///)'),4)
    assert records.index.min() >= pd.Timestamp('2025-08-01') and records.index.max()<pd.Timestamp('2026-01-28')
    return cover.rename(code)


def run(full):
    data = []
    for code in STATIONS if full else STATIONS[:1]:
        cover = station(code)
        data.append(cover)
        print(code,len(cover),cover.count(),cover.index.to_series().diff().median(),cover.value_counts().to_dict(),flush=True)
    result = pd.concat(data,axis=1).sort_index()
    result.to_parquet(BASE / ('surface.parquet' if full else 'surface_pilot.parquet'))
    result.count().rename('valid').to_csv(OUT / ('coverage.csv' if full else 'coverage_pilot.csv'))

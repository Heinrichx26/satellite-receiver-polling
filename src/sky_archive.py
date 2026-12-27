import gzip
import hashlib
import io
import json
import time
import pandas as pd
from inputs import ROOT, fetch, save


BASE = ROOT / 'data' / 'sky'


OUT = ROOT / 'results' / 'sky'


CORE = 'ATL BOS BWI CLT DCA DEN DFW DTW EWR FLL PHNL IAD IAH JFK LAS LAX LGA MCO MDW MEM MIA MSP ORD PHL PHX SAN SEA SFO SLC TPA'.split()


FIRST = pd.Timestamp('2025-01-01')


STOP = pd.Timestamp('2026-01-28')


def archive(key, url, params):
    path = BASE / (key + '.gz')
    record = BASE / (key + '.json')
    if not path.exists():
        reply = fetch(url, params)
        blob = reply.content
        if len(blob) < 10000 or blob.startswith(b'<'):
            raise ValueError((key, reply.url, blob[:200]))
        save(record, dict(url=reply.url, sha256=hashlib.sha256(blob).hexdigest()))
        path.write_bytes(gzip.compress(blob, mtime=0))
        time.sleep(1.2)
    blob = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(blob).hexdigest() == json.loads(record.read_text())['sha256']
    return blob


def reports(code):
    params = dict(station=code, data=['skyc1', 'skyc2', 'skyc3', 'skyc4', 'vsby', 'metar'],
                  year1=FIRST.year, month1=FIRST.month, day1=FIRST.day,
                  year2=STOP.year, month2=STOP.month, day2=STOP.day, tz='Etc/UTC',
                  format='onlycomma', latlon='yes', elev='yes', report_type=3)
    blob = archive(code + '-metar', 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py', params)
    frame = pd.read_csv(io.BytesIO(blob), na_values=['M'], parse_dates=['valid'], low_memory=False)
    assert set(frame.station) == {code} and frame.valid.min() >= FIRST and frame.valid.max() < STOP
    frame = frame.drop_duplicates('valid', keep=False).sort_values('valid').set_index('valid')
    location = frame[['lat', 'lon', 'elevation']].drop_duplicates()
    assert len(location) == 1 and location.notna().all().all()
    lat, lon, elevation = location.iloc[0]
    layers = frame[['skyc1', 'skyc2', 'skyc3', 'skyc4']].apply(lambda col: col.astype('string').str.strip())
    codes = dict(CLR=0, SKC=0, NSC=0, NCD=0, FEW=1, SCT=2, BKN=3, OVC=4, VV=4)
    cover = layers.apply(lambda col: col.map(codes)).max(axis=1)
    coded = frame.metar.str.split(' RMK ').str[0]
    benign = coded.str.contains(r'\b(?:CAVOK|NSC|NCD|CLR|SKC)\b', na=False)
    cover = cover.mask(cover.isna() & benign, 0).mask(coded.str.contains(r'\bVV(?:\d{3}|///)', na=False), 4)
    frame['cover'] = cover
    frame['cavok'] = coded.str.contains('CAVOK', na=False).astype(int)
    return [code, float(lat), float(lon), float(elevation / 1000)], frame[['cover', 'vsby', 'cavok']]

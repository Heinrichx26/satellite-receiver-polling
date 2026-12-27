from datetime import date, timedelta
from pathlib import Path
import hashlib
import json
import os
import re
import time
import requests


ROOT = Path(__file__).resolve().parents[1]


TRACE=os.environ.get('TMC_TRACE','replay')


DATA = ROOT / 'data' / TRACE


REPO = 'jtmiclat/celestrak-historical'


START = {'winter':date(2025,12,1),'november':date(2025,11,21),'replay':date(2025,8,1)}[TRACE]


def fetch(url, params=None):
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=32)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def save(path, content):
    path.write_text(json.dumps(content, indent=1), encoding='utf8')


def snapshot(when):
    target = DATA / f'orbit-{when}.json'
    if target.exists():
        return json.loads(target.read_text())
    since = when - timedelta(days=when.weekday())
    cache = DATA / f'commits-{since}.json'
    if not cache.exists():
        url = f'https://github.com/{REPO}/commits/main/'
        page = fetch(url, dict(since=str(since), until=str(since+timedelta(days=6))))
        entries = re.findall(r'/commit/([a-f0-9]{40})","authoredDate":"([^"]+)', page.text)
        if not entries:
            raise ValueError('No dated commits')
        save(cache, sorted(set(entries)))
    entries = json.loads(cache.read_text())
    earlier = [(stamp, digest) for digest, stamp in entries if stamp[:10] == str(when)]
    if not earlier:
        raise ValueError(str(when))
    stamp, digest = max(earlier)
    url = f'https://raw.githubusercontent.com/{REPO}/{digest}/raw-data/tle-data.txt'
    response = fetch(url)
    lines = response.text.splitlines()
    first = next(idx for idx, value in enumerate(lines) if value.startswith('1 41731U'))
    assert lines[first+1].startswith('2 41731 ')
    record = dict(url=url, issued=stamp, name=lines[first-1].strip(), tle=lines[first:first+2],
                  source_sha256=hashlib.sha256(response.content).hexdigest())
    save(target, record)
    return record

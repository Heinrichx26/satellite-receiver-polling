import time
from pathlib import Path
import requests


ROOT = Path(__file__).resolve().parents[1]


ARCHIVE = ROOT/'data'/'literature'/'tmc'


OUT = ROOT/'results'/'tmc'


def get(url,params=None):
    for attempt in range(3):
        try:
            reply = requests.get(url,params=params,timeout=16)
            reply.raise_for_status()
            return reply
        except requests.RequestException:
            if attempt==2:
                raise
            time.sleep(1+attempt)

import numpy as np
from sgp4.api import Satrec, jday


def trajectory(start, length, orbit):
    satellite = Satrec.twoline2rv(*orbit['tle'])
    julian, fraction = jday(start.year,start.month,start.day,start.hour,start.minute,start.second)
    interval = fraction + (np.arange(length)*5+2.5)/86400
    error, xyz, _ = satellite.sgp4_array(np.full_like(interval,julian), interval)
    assert not error.any()
    epoch = julian - 2451545 + interval
    angle = np.deg2rad((280.46061837 + 360.98564736629 * epoch) % 360)
    east, north, polar = xyz.T
    return np.stack([east*np.cos(angle)+north*np.sin(angle),north*np.cos(angle)-east*np.sin(angle),polar],axis=1)

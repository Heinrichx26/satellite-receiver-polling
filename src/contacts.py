from datetime import timedelta
import numpy as np
from sgp4.api import Satrec, jday
from sgp4.io import verify_checksum
from inputs import START, snapshot


def sites_xyz(sites):
    latitude, longitude, height = np.asarray([site[1:] for site in sites]).T
    lat, lon = np.deg2rad(latitude), np.deg2rad(longitude)
    up = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=1)
    ecc = 6.69437999014e-3
    normal = 6378.137 / np.sqrt(1-ecc*np.sin(lat)**2)
    origin = (normal + height)[:, None] * up
    origin[:, 2] -= ecc * normal * np.sin(lat)
    return origin, up


def sunlight(epoch, rotation):
    mean = np.deg2rad(357.529 + 0.98560028 * epoch)
    elliptic = np.deg2rad(280.459 + 0.98564736 * epoch + 1.915*np.sin(mean) + .020*np.sin(2*mean))
    tilt = np.deg2rad(23.439 - .00000036 * epoch)
    right = np.arctan2(np.cos(tilt)*np.sin(elliptic), np.cos(elliptic)) - rotation
    dec = np.arcsin(np.sin(tilt)*np.sin(elliptic))
    return np.stack([np.cos(dec)*np.cos(right), np.cos(dec)*np.sin(right), np.sin(dec)], axis=1)


def day_paths(offset, sites, step, node_shift=0, origin_day=None, pointing=False):
    when = START + timedelta(days=offset)
    source = offset if origin_day is None else origin_day
    assert source<=offset
    for lookback in (1+source%2, 3+source%2):
        lines = snapshot(START+timedelta(days=source-lookback))['tle']
        if all(len(line)==69 for line in lines):
            try:
                verify_checksum(*lines)
                break
            except ValueError:
                continue
    else:
        raise ValueError(f'No valid TLE for {when}')
    sat = Satrec.twoline2rv(*lines)
    day, frac = jday(when.year, when.month, when.day, 0, 0, 0)
    seconds = np.arange(0, 86400, step, dtype=float) + step/2
    date_part = frac + seconds/86400
    age = day + date_part - sat.jdsatepoch - sat.jdsatepochF
    assert min(age) >= 0 and max(age) <= 6.0+offset-source
    error, xyz, _ = sat.sgp4_array(np.full_like(seconds, day), date_part)
    assert not error.any()
    epoch = day - 2451545.0 + date_part
    rotation = np.deg2rad((280.46061837+360.98564736629*epoch) % 360)
    angle = rotation - np.deg2rad(node_shift)
    cosine, sine = np.cos(angle), np.sin(angle)
    east, north, polar = xyz.T
    fixed = np.stack([east*cosine+north*sine, north*cosine-east*sine, polar], axis=1)
    origin, up = sites_xyz(sites)
    distance = np.sqrt(np.sum(fixed**2, axis=1)[:, None] + np.sum(origin**2, axis=1) - 2*fixed @ origin.T)
    elevation = (fixed @ up.T - (origin * up).sum(axis=1)) / distance
    if pointing:
        zenith=fixed/np.linalg.norm(fixed,axis=1)[:,None]
        across=np.cross(zenith,np.gradient(fixed,axis=0))
        across/=np.linalg.norm(across,axis=1)[:,None]
        frame=np.stack((np.cross(across,zenith),across,zenith),axis=1)
        return np.einsum('nic,njc->nij',(origin[None,:,:]-fixed[:,None,:])/distance[:,:,None],frame)
    dark = sunlight(epoch, rotation) @ up.T < np.sin(np.deg2rad(-6))
    return distance, elevation, dark, age

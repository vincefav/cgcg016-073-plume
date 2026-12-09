"""Robustness grid for the plume's g-r and r-z, plus the SSLS cirrus test.

Varies three analysis choices that matter at mu_r ~ 27:
  - aperture radius: 5, 7, 10 px (2.6", 3.7", 5.2")
  - sky estimate: global (sigma-clipped frame median) vs local (median of the
    same apertures shifted +/-25" perpendicular to the plume, both sides)
  - source rejection: sigma-clip at 2.0 / 2.5 / 3.0
Errors: scatter of 200 same-shape apertures on empty sky (same sky method).

Cirrus line (Martinez-Delgado et al. 2023, SSLS, Sec. 3.3 / Fig. 11):
  r-z > 0.20*(g-r) + 0.20  -> "highly likely" stellar, not Galactic dust.
The paper calls this "by no means definitive".
Writes data/plume_robust.csv.
"""
import csv
import itertools
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip, sigma_clipped_stats
from astropy.wcs import WCS

from plume_aperture import ARM_N, ARM_S, PLUME

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "images" / "cgcg016-073"
PS = 0.524
NATIVE_PS = 0.262  # Legacy viewer cutouts keep nanomaggies per native 0.262" pixel when resampled
C = (202.19437, -2.038042)


def unit_perp(pts):
    """Unit vector (dra*cos, ddec) perpendicular to the track, in degrees."""
    (r0, d0), (r1, d1) = pts[0], pts[-1]
    v = np.array([(r1 - r0) * np.cos(np.radians(d0)), d1 - d0])
    v /= np.hypot(*v)
    return np.array([-v[1], v[0]])


def shifted(pts, arcsec):
    p = unit_perp(pts) * arcsec / 3600
    return [(ra + p[0] / np.cos(np.radians(dec)), dec + p[1]) for ra, dec in pts]


def mask(pts, w, shape, R, dx=0, dy=0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    m = np.zeros(shape, bool)
    for ra, dec in pts:
        x, y = (float(v) for v in w.world_to_pixel_values(ra, dec))
        m |= (xx - x - dx) ** 2 + (yy - y - dy) ** 2 <= R * R
    return m


def ap(b, m, clip):
    return float(np.ma.mean(sigma_clip(b[m], sigma=clip, maxiters=5)))


def measure(bands, w, pts, R, sky, clip, rng, near):
    m = mask(pts, w, bands[0].shape, R)
    if sky == "local":
        side = mask(shifted(pts, 25), w, bands[0].shape, R) | mask(shifted(pts, -25), w, bands[0].shape, R)
        f = [ap(b, m, clip) - ap(b, side, clip) for b in bands]
    else:
        f = [ap(b, m, clip) for b in bands]
    # empirical noise
    draws = []
    while len(draws) < 200:
        dx, dy = rng.integers(-300, 300, 2)
        mm = mask(pts, w, bands[0].shape, R, dx, dy)
        if mm.sum() != m.sum() or (mm & near).any():
            continue
        draws.append([ap(b, mm, clip) for b in bands])
    e = np.std(np.array(draws), axis=0) * (np.sqrt(2) if sky == "local" else 1)
    return np.array(f), e


def color(f1, f2, e1, e2):
    if f1 <= 0 or f2 <= 0:
        return float("nan"), float("nan")
    return -2.5 * np.log10(f1 / f2), 1.0857 * np.hypot(e1 / f1, e2 / f2)


def main():
    hdu = fits.open(D / "deep.fits")[0]
    bands = [hdu.data[i].astype(float) for i in range(3)]  # g, r, z
    for b in bands:
        b -= sigma_clipped_stats(b, sigma=3)[1]
    w = WCS(hdu.header).celestial
    yy, xx = np.mgrid[:bands[0].shape[0], :bands[0].shape[1]]
    cx, cy = (float(v) for v in w.world_to_pixel_values(*C))
    near = (xx - cx) ** 2 + (yy - cy) ** 2 < (110 / PS) ** 2
    rng = np.random.default_rng(0)

    rows = []
    for (name, pts), R, sky, clip in itertools.product(
            [("plume", PLUME), ("arm N", ARM_N), ("arm S", ARM_S)], (5, 7, 10), ("global", "local"), (2.0, 2.5, 3.0)):
        if name != "plume" and (R, clip) != (7, 2.5):
            continue
        f, e = measure(bands, w, pts, R, sky, clip, rng, near)
        gr, egr = color(f[0], f[1], e[0], e[1])
        rz, erz = color(f[1], f[2], e[1], e[2])
        mu = 22.5 - 2.5 * np.log10(f[1] / NATIVE_PS**2) if f[1] > 0 else float("nan")
        line = 0.20 * gr + 0.20
        rows.append(dict(region=name, R_px=R, sky=sky, clip=clip, g_r=round(gr, 3), e_g_r=round(egr, 3),
                         r_z=round(rz, 3), e_r_z=round(erz, 3), mu_r=round(mu, 2),
                         cirrus_line=round(line, 3), rz_minus_line=round(rz - line, 3)))
        print(f"{name:6s} R={R:2d} {sky:6s} clip={clip}  g-r={gr:5.2f}+/-{egr:4.2f}  "
              f"r-z={rz:5.2f}+/-{erz:4.2f}  mu_r={mu:5.2f}  r-z minus line={rz - line:+5.2f}")
    with open(ROOT / "data" / "plume_robust.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()

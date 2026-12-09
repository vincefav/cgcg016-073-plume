"""Large-aperture g-r of the NE plume with an empirical error bar.

The plume aperture is a band of points along the plume, each a 15 px (7.9")
disk; stars/background galaxies are removed by sigma-clipping within the
aperture. The error comes from dropping the same aperture shape, shifted, onto
empty sky 200+ times and measuring the scatter there.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats, sigma_clip
from astropy.wcs import WCS

D = Path(__file__).resolve().parent.parent / "images" / "cgcg016-073"

PLUME = [(202.2172, -2.0268), (202.2160, -2.0272), (202.2148, -2.0280), (202.2138, -2.0292),
         (202.2128, -2.0303), (202.2118, -2.0314), (202.2106, -2.0325)]
ARM_S = [(202.2010, -2.0480), (202.1994, -2.0489), (202.1977, -2.0495), (202.1960, -2.0498)]
ARM_N = [(202.1955, -2.0285), (202.1930, -2.0286), (202.1905, -2.0297)]
R = 7  # px radius


def mask_for(pts, w, shape, dx=0, dy=0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    m = np.zeros(shape, bool)
    for ra, dec in pts:
        x, y = (float(v) for v in w.world_to_pixel_values(ra, dec))
        m |= (xx - x - dx) ** 2 + (yy - y - dy) ** 2 <= R * R
    return m


def flux(b, m):
    return np.ma.mean(sigma_clip(b[m], sigma=2.5, maxiters=5))


def main():
    hdu = fits.open(D / "deep.fits")[0]
    g, r = (hdu.data[i].astype(float) for i in (0, 1))
    for b in (g, r):
        b -= sigma_clipped_stats(b, sigma=3)[1]
    w = WCS(hdu.header).celestial
    rng = np.random.default_rng(0)
    gal = mask_for([(202.19437, -2.038042)], w, g.shape)
    # galaxy exclusion zone: 90" radius
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]
    cx, cy = (float(v) for v in w.world_to_pixel_values(202.19437, -2.038042))
    near = (xx - cx) ** 2 + (yy - cy) ** 2 < (90 / 0.524) ** 2

    for name, pts in [("plume", PLUME), ("outer arm S", ARM_S), ("outer arm N", ARM_N)]:
        m = mask_for(pts, w, g.shape)
        fg, fr = flux(g, m), flux(r, m)
        sg, sr = [], []
        while len(sg) < 300:
            dx, dy = rng.integers(-300, 300, 2)
            mm = mask_for(pts, w, g.shape, dx, dy)
            if mm.sum() != m.sum() or (mm & near).any():
                continue
            sg.append(flux(g, mm)); sr.append(flux(r, mm))
        eg, er = np.std(sg), np.std(sr)
        gr = -2.5 * np.log10(fg / fr)
        egr = 1.0857 * np.hypot(eg / fg, er / fr)
        mu = 22.5 - 2.5 * np.log10(fr / 0.262**2)  # viewer keeps per-native-pixel (0.262") units
        print(f"{name:12s} g-r = {gr:5.2f} +/- {egr:4.2f}   S/N g={fg/eg:4.1f} r={fr/er:4.1f}   mu_r = {mu:4.1f}")


if __name__ == "__main__":
    main()

"""GALEX NUV/FUV in the plume vs the outer arms, with empirical errors.

GALEX cutout from the Legacy Survey viewer (layer=galex, bands n,f; 1.5"/px).
Units are assumed AB nanomaggies like the optical layers. The ratio between
regions doesn't depend on that, but NUV-r does.
Apertures are the same point lists as plume_aperture.py, but 8" radius disks
because GALEX's PSF is ~5". Noise: 300 shifted copies of each aperture on empty sky.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS

from plume_aperture import ARM_N, ARM_S, PLUME

D = Path(__file__).resolve().parent.parent / "images" / "cgcg016-073"
RAD_AS = 8.0


def disk_mask(pts, w, shape, ps, dx=0, dy=0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    m = np.zeros(shape, bool)
    r = RAD_AS / ps
    for ra, dec in pts:
        x, y = (float(v) for v in w.world_to_pixel_values(ra, dec))
        m |= (xx - x - dx) ** 2 + (yy - y - dy) ** 2 <= r * r
    return m


def sb(img, w, ps, pts, near, rng):
    """Mean surface brightness (flux/arcsec^2) in aperture and its sky-scatter error."""
    m = disk_mask(pts, w, img.shape, ps)
    val = img[m].mean() / ps**2
    sky = []
    lim = img.shape[0] // 2 - 10
    while len(sky) < 300:
        dx, dy = rng.integers(-lim, lim, 2)
        mm = disk_mask(pts, w, img.shape, ps, dx, dy)
        if mm.sum() != m.sum() or (mm & near).any():
            continue
        sky.append(img[mm].mean() / ps**2)
    return val, np.std(sky)


def load(path, idx, ps):
    hdu = fits.open(path)[0]
    img = hdu.data[idx].astype(float)
    img -= sigma_clipped_stats(img, sigma=3)[1]
    w = WCS(hdu.header).celestial
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    cx, cy = (float(v) for v in w.world_to_pixel_values(202.19437, -2.038042))
    near = (xx - cx) ** 2 + (yy - cy) ** 2 < (100 / ps) ** 2
    return img, w, near


def main():
    rng = np.random.default_rng(0)
    nuv, wg, near_g = load(D / "galex.fits", 0, 1.5)
    fuv, _, _ = load(D / "galex.fits", 1, 1.5)
    r, wr, near_r = load(D / "deep.fits", 1, 0.524)
    print(f"{'region':12s} {'NUV SB':>9s} {'S/N':>5s} {'FUV S/N':>7s} {'NUV-r':>12s}")
    for name, pts in [("plume", PLUME), ("outer arm S", ARM_S), ("outer arm N", ARM_N)]:
        n, en = sb(nuv, wg, 1.5, pts, near_g, rng)
        f, ef = sb(fuv, wg, 1.5, pts, near_g, rng)
        rr, er = sb(r, wr, 0.524, pts, near_r, rng)
        if n > 2 * en:
            col = -2.5 * np.log10(n / rr)
            ecol = 1.0857 * np.hypot(en / n, er / rr)
            cs = f"{col:5.2f}+/-{ecol:4.2f}"
        else:
            col = -2.5 * np.log10(2 * en / rr)
            cs = f"> {col:5.2f} (2s)"
        print(f"{name:12s} {n:9.2e} {n/en:5.1f} {f/ef:7.1f} {cs:>12s}")


if __name__ == "__main__":
    main()

"""Does the plume glow at 12 um? Galactic cirrus should (PAH + small-grain emission); old stars shouldn't.

Data: AllWISE Atlas tile 2026m016_ac51 (IRSA IBE cutouts, 15' around the galaxy), W1 (3.4 um, for star masks),
W3 (12 um), W4 (22 um). Saved in images/cgcg016-073/wise/. Atlas pixels 1.375"; W3 PSF ~6.5".

Method: the plume region is the union of 7" circles along the PLUME track (same as the optical work).
Compact sources are masked using W1 and W3 peaks (> 5 sigma, dilated 9"). The galaxy (r < 55" from the nucleus)
is masked. The plume's mean W3 level minus the clipped sky median is compared with the same footprint
translated to blank positions in the cutout. W3 DN -> MJy/sr: 1.8326e-6 Jy/DN / (1.375")^2.
Output: data/plume_wise12.csv and images/cgcg016-073/wise12.png
"""
import csv
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from plume_aperture import ARM_N, ARM_S, PLUME  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "images" / "cgcg016-073" / "wise"
C = (202.19437, -2.038042)
PIX = 1.375
DN_TO_MJYSR = {"w3": 1.8326e-6 / ((PIX / 206265) ** 2) / 1e6, "w4": 5.2269e-5 / ((PIX / 206265) ** 2) / 1e6}
TIP_BG = (202.21795, -2.02994)


def load(name):
    h = fits.open(W / f"{name}-int-3.fits")[0]
    return h.data.astype(float), WCS(h.header)


def circles(shape, xy, r):
    yy, xx = np.indices(shape)
    m = np.zeros(shape, bool)
    for x, y in xy:
        m |= np.hypot(xx - x, yy - y) <= r
    return m


def peaks_mask(img, nsig, grow):
    _, med, sd = sigma_clipped_stats(img, sigma=3)
    sm = ndimage.gaussian_filter(img - med, 1.5)
    _, _, sds = sigma_clipped_stats(sm, sigma=3)
    m = sm > nsig * sds
    return ndimage.binary_dilation(m, iterations=grow)


def main():
    w1, _ = load("w1")
    rows = []
    for band in ("w3", "w4"):
        img, wcs = load(band)
        shape = img.shape
        yy, xx = np.indices(shape)
        cx, cy = wcs.world_to_pixel_values(*C)
        galaxy = np.hypot(xx - cx, yy - cy) < 55 / PIX
        srcs = peaks_mask(w1, 5, int(6 / PIX)) | peaks_mask(img, 4, int(9 / PIX))
        mask = srcs | galaxy | ~np.isfinite(img)
        _, sky, _ = sigma_clipped_stats(img[~mask], sigma=3)
        for name, pts in (("plume", PLUME), ("arm N", ARM_N), ("arm S", ARM_S)):
            xy = np.array([wcs.world_to_pixel_values(*p) for p in pts])
            reg = circles(shape, xy, 7 / PIX)
            if name == "plume":
                use = reg & ~(srcs & ~galaxy)  # keep plume pixels even inside the 55" galaxy radius
            else:
                use = reg & ~(srcs & ~galaxy)
            val = np.mean(img[use]) - sky
            # blank comparison: translate footprint
            ty, tx = use.nonzero()
            rng = np.random.default_rng(2)
            blanks = []
            for dy, dx in rng.integers(-300, 301, size=(20000, 2)):
                py, px = ty + dy, tx + dx
                if py.min() < 0 or px.min() < 0 or py.max() >= shape[0] or px.max() >= shape[1]:
                    continue
                if mask[py, px].mean() > 0.1:
                    continue
                good = ~mask[py, px]
                blanks.append(img[py[good], px[good]].mean() - sky)
                if len(blanks) >= 400:
                    break
            blanks = np.array(blanks)
            sig = np.std(blanks)
            k = DN_TO_MJYSR[band]
            row = dict(band=band, region=name, npix=int(use.sum()), excess_MJysr=round(val * k, 4),
                       blank_sigma_MJysr=round(sig * k, 4), snr=round(val / sig, 2), n_blank=len(blanks))
            rows.append(row)
            print(row)
        if band == "w3":
            sm = ndimage.gaussian_filter(np.where(mask & ~galaxy, sky, img) - sky, 2)
            s = np.std(np.where(mask, np.nan, sm)[np.isfinite(np.where(mask, np.nan, sm))])
            disp = np.clip((sm + 2 * s) / (8 * s), 0, 1)
            # mark the plume track
            for x, y in [wcs.world_to_pixel_values(*p) for p in PLUME]:
                disp[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2] = 0
            n = 220 // 2
            disp = disp[int(cy) - n:int(cy) + n, int(cx) - n:int(cx) + n]
            Image.fromarray((255 * (1 - disp)).astype(np.uint8)[::-1]).resize((660, 660), Image.NEAREST).save(
                ROOT / "images" / "cgcg016-073" / "wise12.png")
    with open(ROOT / "data" / "plume_wise12.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()

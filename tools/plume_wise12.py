"""Measure 12 and 22 um brightness along the optical plume of CGCG 016-073.

Data: AllWISE Atlas tile 2026m016_ac51 (IRSA IBE cutouts, 15' around the galaxy), W1 (3.4 um, for star masks),
W3 (12 um), W4 (22 um). Saved in images/cgcg016-073/wise/. Atlas pixels are 1.375 arcsec.

Method: the plume region is the union of 7" circles along the PLUME track (same as the optical work).
Compact sources are masked using W1 peaks (> 5 sigma, dilated by 4 pixels). This preserves
extended W3/W4 emission that could itself trigger a peak mask. The galaxy (r < 55" from the nucleus)
is excluded from sky controls. The plume's mean W3 level minus the clipped sky median is compared with the same footprint
translated to blank positions in the cutout. W3 DN -> MJy/sr: 1.8326e-6 Jy/DN / (1.375")^2.
The script also measures recovery of a synthetic plume added to the W3 Atlas image.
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


def load(name):
    with fits.open(W / f"{name}-int-3.fits") as hdus:
        hdu = hdus[0]
        return hdu.data.astype(float), WCS(hdu.header)


def circles(shape, xy, r):
    yy, xx = np.indices(shape)
    m = np.zeros(shape, bool)
    for x, y in xy:
        m |= np.hypot(xx - x, yy - y) <= r
    return m


def peaks_mask(img, nsig, grow):
    _, med, _ = sigma_clipped_stats(img, sigma=3)
    sm = ndimage.gaussian_filter(img - med, 1.5)
    _, _, sds = sigma_clipped_stats(sm, sigma=3)
    m = sm > nsig * sds
    return ndimage.binary_dilation(m, iterations=grow)


def injection_check(img, source_mask, galaxy, region):
    """Measure recovery after adding an already coadded diffuse feature."""
    # Approximate the Atlas W3 PSF by a Gaussian with 8.5 arcsec FWHM.
    template = ndimage.gaussian_filter(region.astype(float), 8.5 / (2.355 * PIX))
    template /= template[region].mean()
    flux_scale = DN_TO_MJYSR["w3"]
    baseline = {}
    rows = []
    for amplitude in (0.0, 0.055, 0.09):
        injected = img + amplitude * template / flux_scale
        original_mask = (source_mask | peaks_mask(injected, 4, int(9 / PIX))) & ~galaxy
        for mode, compact in (("W1 only", source_mask), ("original W1 and W3", original_mask)):
            masked = compact | ~np.isfinite(injected)
            use = region & ~masked
            _, sky, _ = sigma_clipped_stats(injected[~(masked | galaxy)], sigma=3)
            measured = (injected[use].mean() - sky) * flux_scale if use.any() else None
            if amplitude == 0:
                baseline[mode] = measured
            recovered = round(measured - baseline[mode], 4) if measured is not None else None
            rows.append(dict(mask=mode, input_MJysr=amplitude, recovered_MJysr=recovered,
                             pixels_retained=int(use.sum()), pixels_total=int(region.sum())))
    return rows


def write_csv(name, rows):
    with (ROOT / "data" / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    w1, w1_wcs = load("w1")
    srcs = peaks_mask(w1, 5, int(6 / PIX))
    rows = []
    for band in ("w3", "w4"):
        img, wcs = load(band)
        shape = img.shape
        if shape != w1.shape or wcs.to_header() != w1_wcs.to_header():
            raise ValueError(f"W1 and {band} Atlas cutouts must share a pixel grid")
        yy, xx = np.indices(shape)
        cx, cy = wcs.world_to_pixel_values(*C)
        galaxy = np.hypot(xx - cx, yy - cy) < 55 / PIX
        source_mask = srcs | ~np.isfinite(img)
        mask = source_mask | galaxy
        _, sky, _ = sigma_clipped_stats(img[~mask], sigma=3)
        for name, pts in (("plume", PLUME), ("arm N", ARM_N), ("arm S", ARM_S)):
            xy = np.array([wcs.world_to_pixel_values(*p) for p in pts])
            reg = circles(shape, xy, 7 / PIX)
            use = reg & ~source_mask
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
            if band == "w3" and name == "plume":
                write_csv("plume_wise12_injection.csv", injection_check(img, srcs, galaxy, reg))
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
    write_csv("plume_wise12.csv", rows)


if __name__ == "__main__":
    main()

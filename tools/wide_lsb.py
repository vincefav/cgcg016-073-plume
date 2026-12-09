"""Wide-field low-surface-brightness map around CGCG 016-073.

SSLS's first cirrus diagnostic: is there other diffuse structure at the
plume's surface brightness elsewhere in the field? Fetches a 25' grz FITS
cutout (1"/px), sums g+r+z, masks bright sources, smooths with an 8" median,
and writes an inverted asinh stretch with the plume and C marked.
"""
import time
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, median_filter

D = Path(__file__).resolve().parent.parent / "images" / "cgcg016-073"
RA, DEC, PS, N = 202.20, -2.035, 1.0, 1500


def main():
    f = D / "wide.fits"
    if not f.exists():
        for a in range(8):
            r = requests.get("https://www.legacysurvey.org/viewer/fits-cutout",
                             params=dict(ra=RA, dec=DEC, layer="ls-dr10", pixscale=PS, size=N, bands="grz"),
                             timeout=300)
            if r.status_code == 429:
                time.sleep(10 * (a + 1)); continue
            r.raise_for_status(); f.write_bytes(r.content); break
    hdu = fits.open(f)[0]
    img = np.nansum(hdu.data.astype(float), axis=0)
    _, med, sd = sigma_clipped_stats(img, sigma=3)
    img -= med
    src = binary_dilation(img > 5 * sd, iterations=3)  # stars/compact galaxies
    work = np.where(src, np.nan, img)
    fill = np.where(np.isnan(work), 0.0, work)
    sm = median_filter(fill, size=9)
    _, m2, s2 = sigma_clipped_stats(sm, sigma=3)
    x = np.clip(np.arcsinh((sm - m2) / (2 * s2)) / np.arcsinh(15), 0, 1)[::-1]
    im = Image.fromarray((255 * (1 - x)).astype(np.uint8)).convert("RGB")
    w = WCS(hdu.header).celestial
    d = ImageDraw.Draw(im)
    for (ra, dec), lab in [((202.19437, -2.038042), "C"), ((202.2133, -2.0294), "plume")]:
        px, py = (float(v) for v in w.world_to_pixel_values(ra, dec))
        py = N - 1 - py
        d.ellipse((px - 60, py - 60, px + 60, py + 60), outline=(220, 0, 0), width=3)
        d.text((px + 64, py - 6), lab, fill=(220, 0, 0))
    im.save(D / "wide_lsb.png")
    print(f"sky sigma per px {sd:.4f} nmgy; smoothed sigma {s2:.5f}; -> images/cgcg016-073/wide_lsb.png")


if __name__ == "__main__":
    main()

"""Rotational-asymmetry map of CGCG 016-073 in HSC (g+r+i): image minus itself rotated 180 deg about the nucleus.

A symmetric disk cancels; lopsidedness (m=1), tails, shells and counter-features survive. Positive = light
here with nothing opposite; negative = the mirror image of a feature on the other side.
Nucleus centroid refined on the i image. Compact sources are left in (they appear as +/- pairs).
Writes images/cgcg016-073/hsc_asym.jpg (150" x 150", smoothed 1").
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
HSC = ROOT / "images" / "cgcg016-073" / "hsc"
PS = 0.168


def main():
    imgs = {b: fits.open(HSC / f"cgcg016073_hsc_pdr3_HSC-{b}.fits")[1] for b in "GRI"}
    w = WCS(imgs["I"].header)
    tot = sum(imgs[b].data.astype(float) for b in "GRI")
    x0, y0 = w.world_to_pixel_values(202.19437, -2.038042)
    x0, y0 = int(round(float(x0))), int(round(float(y0)))
    cut = tot[y0 - 30:y0 + 31, x0 - 30:x0 + 31]
    cy, cx = ndimage.center_of_mass(np.clip(cut - np.median(cut), 0, None) ** 2)
    xc, yc = x0 - 30 + cx, y0 - 30 + cy
    h = int(75 / PS)
    xi, yi = int(round(xc)), int(round(yc))
    # sub-pixel: shift so the centre lands on a pixel centre
    shifted = ndimage.shift(tot, (yi - yc, xi - xc), order=1)
    box = shifted[yi - h:yi + h + 1, xi - h:xi + h + 1]
    resid = box - box[::-1, ::-1]
    sm = ndimage.gaussian_filter(resid, 1.0 / PS / 2.355)
    s = 1.4826 * np.median(np.abs(sm - np.median(sm)))
    disp = np.clip(0.5 + sm / (16 * s), 0, 1)
    Image.fromarray((255 * disp).astype(np.uint8)[::-1]).resize((900, 900), Image.LANCZOS).save(
        ROOT / "images" / "cgcg016-073" / "hsc_asym.jpg", quality=92)
    print("centre offset from NED position (arcsec):", (xc - x0) * PS, (yc - y0) * PS)


if __name__ == "__main__":
    main()

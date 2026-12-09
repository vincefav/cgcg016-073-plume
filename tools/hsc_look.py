"""First look at the HSC-SSP PDR3 Wide cutouts of CGCG 016-073.

Cutouts come from the DAS cutout service (needs a registered account), fetched in Chrome:
  https://hsc-release.mtk.nao.ac.jp/das_cutout/pdr3/cgi-bin/cutout?ra=202.2&dec=-2.035
      &sw=150asec&sh=150asec&type=coadd&image=on&mask=on&filter=HSC-<B>&tract=&rerun=pdr3_wide
saved as images/cgcg016-073/hsc/cgcg016073_hsc_pdr3_HSC-<B>.fits (gitignored, 25 MB each).

Writes:
  images/cgcg016-073/hsc_color.jpg   gri composite, asinh stretch
  images/cgcg016-073/hsc_plume_zoom.jpg  110" gri zoom on the plume, hard stretch
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parents[1]
HSC = ROOT / "images" / "cgcg016-073" / "hsc"
OUT = ROOT / "images" / "cgcg016-073"
BANDS = "GRIZY"


def load(band):
    h = fits.open(HSC / f"cgcg016073_hsc_pdr3_HSC-{band}.fits")
    return h[1].data.astype(float), h[2].data.astype(np.int64), h[1].header, h[2].header


def maskbits(mhdr, names):
    bits = 0
    for n in names:
        key = f"MP_{n}"
        if key in mhdr:
            bits |= 1 << mhdr[key]
    return bits


def main():
    imgs, masks = {}, {}
    for b in BANDS:
        d, m, h, mh = load(b)
        imgs[b], masks[b] = d, m
    hdr, mhdr = load("I")[2:]

    # colour composite
    def st(x, s):
        return np.arcsinh(x / s) / np.arcsinh(60 / s)
    rgb = np.dstack([st(imgs["I"], 0.06), st(imgs["R"], 0.06), st(imgs["G"] * 1.2, 0.06)])
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[::-1]
    Image.fromarray(rgb).save(OUT / "hsc_color.jpg", quality=92)

    # zoom on the plume, harder stretch (110" x 110")
    w = WCS(hdr)
    cx, cy = (int(v) for v in w.world_to_pixel_values(202.214, -2.030))
    s = 330
    sl = (slice(cy - s, cy + s), slice(cx - s, cx + s))
    z = np.dstack([st(imgs["I"][sl], 0.02) * np.arcsinh(60 / 0.02) / np.arcsinh(8 / 0.02),
                   st(imgs["R"][sl], 0.02) * np.arcsinh(60 / 0.02) / np.arcsinh(8 / 0.02),
                   st(imgs["G"][sl] * 1.2, 0.02) * np.arcsinh(60 / 0.02) / np.arcsinh(8 / 0.02)])
    Image.fromarray((np.clip(z, 0, 1) * 255).astype(np.uint8)[::-1]).resize(
        (990, 990), Image.LANCZOS).save(OUT / "hsc_plume_zoom.jpg", quality=92)

    bad = maskbits(mhdr, ["NO_DATA", "SAT", "BAD", "BRIGHT_OBJECT", "EDGE"])
    for b in BANDS:
        good = (masks[b] & bad) == 0
        print(b, "good pix frac", round(good.mean(), 3), "median", np.median(imgs[b][good]).round(4))
    print("pixel scale", abs(hdr.get("CD1_1", hdr.get("CDELT1", 0))) * 3600, "FLUXMAG0 in PRIMARY")


if __name__ == "__main__":
    main()

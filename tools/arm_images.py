"""Images for the CGCG 016-073 arm investigation.

- wide.jpg: 30' field with C and its same-velocity neighbor
- deep.jpg / deep_stretch.jpg: C at 0.262"/px, plus an asinh low-surface-brightness stretch
- resid.jpg: Legacy Survey model-subtracted residuals (Tractor), shows structure
- neighbor.jpg: WISEA J132814.15-021828.8
- inner.jpg: zoom on the two NED objects inside C's disk
"""
import io
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images" / "cgcg016-073"
BASE = "https://www.legacysurvey.org/viewer/"
C = (202.19437, -2.038042)
NEIGHBOR = (202.0589583, -2.3080)  # WISEA J132814.15-021828.8
INNER = [(202.193292, -2.039528, "J13284639"), (202.195292, -2.040778, "J13284687")]


def get(kind, name, ra, dec, pixscale, size, layer="ls-dr10", bands=None):
    out = OUT / name
    if out.exists():
        return out
    params = {"ra": ra, "dec": dec, "layer": layer, "pixscale": pixscale, "size": size}
    if bands:
        params["bands"] = bands
    for attempt in range(8):
        r = requests.get(BASE + kind, params=params, timeout=120)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        out.write_bytes(r.content)
        time.sleep(1)
        return out
    raise RuntimeError(name)


def stretch(fits_path, out):
    from astropy.io import fits
    data = fits.getdata(fits_path)  # (band, y, x) g, r, z
    img = np.nansum(data, axis=0)
    sky = np.nanmedian(img)
    noise = 1.4826 * np.nanmedian(np.abs(img - sky))
    x = np.arcsinh((img - sky) / (3 * noise)) / np.arcsinh(60)
    x = np.clip(x, 0, 1)[::-1]  # FITS origin is bottom-left
    Image.fromarray((255 * (1 - x)).astype(np.uint8)).save(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    get("jpeg-cutout", "wide.jpg", 202.13, -2.17, 1.5, 1200)
    get("jpeg-cutout", "deep.jpg", *C, 0.262, 1000)
    get("jpeg-cutout", "resid.jpg", *C, 0.262, 1000, layer="ls-dr10-resid")
    get("jpeg-cutout", "neighbor.jpg", *NEIGHBOR, 0.262, 500)
    get("jpeg-cutout", "inner.jpg", 202.1945, -2.0395, 0.15, 400)
    f = get("fits-cutout", "deep.fits", *C, 0.524, 700, bands="grz")
    stretch(f, OUT / "deep_stretch.png")

    # annotate wide field: C, neighbor; north up, east left
    im = Image.open(OUT / "wide.jpg").convert("RGB")
    d = ImageDraw.Draw(im)
    cx, cy, ps = 202.13, -2.17, 1.5 / 3600
    for (ra, dec), lab in [(C, "C"), (NEIGHBOR, "neighbor, dv=+14 km/s")]:
        x = 600 - (ra - cx) * np.cos(np.radians(cy)) / ps
        y = 600 - (dec - cy) / ps
        d.ellipse((x - 45, y - 45, x + 45, y + 45), outline="yellow", width=2)
        d.text((x + 50, y - 8), lab, fill="yellow")
    im.save(OUT / "wide_annotated.jpg", quality=90)

    im = Image.open(OUT / "inner.jpg").convert("RGB")
    d = ImageDraw.Draw(im)
    for ra, dec, lab in INNER:
        x = 200 - (ra - 202.1945) * np.cos(np.radians(-2.0395)) / (0.15 / 3600)
        y = 200 - (dec - -2.0395) / (0.15 / 3600)
        d.ellipse((x - 14, y - 14, x + 14, y + 14), outline="yellow", width=2)
        d.text((x + 16, y - 6), lab, fill="yellow")
    im.save(OUT / "inner_annotated.jpg", quality=90)
    print("CLAUDE: images in images/cgcg016-073/. Look at wide_annotated, deep_stretch, resid, inner_annotated.")


if __name__ == "__main__":
    main()

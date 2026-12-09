"""g-r color of the NE plume vs CGCG 016-073's arms and disk.

Uses the Legacy Survey DR10 grz FITS cutout (nanomaggies, 0.524"/px) fetched by
arm_images.py. Each region is the median of a 9x9 px (4.7") box, so isolated
stars and background galaxies are mostly rejected. Sky is the sigma-clipped
median of the frame. Also writes a smoothed g-r color map.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "images" / "cgcg016-073"

REGIONS = {
    # name: list of (ra, dec) sample points
    "plume (NE)": [(202.2148, -2.0280), (202.2133, -2.0300), (202.2118, -2.0316),
                   (202.2160, -2.0272)],
    "outer arm (S)": [(202.1994, -2.0489), (202.1960, -2.0498)],
    "outer arm (N)": [(202.1930, -2.0286), (202.1900, -2.0300)],
    "inner disk": [(202.1944 + 0.0022, -2.0380), (202.1944, -2.0380 + 0.0022),
                   (202.1944 - 0.0022, -2.0380)],
}


def main():
    hdu = fits.open(D / "deep.fits")[0]
    g, r, _z = hdu.data.astype(float)
    w = WCS(hdu.header).celestial
    for band in (g, r):
        _, med, _ = sigma_clipped_stats(band, sigma=3)
        band -= med
    rows = []
    for name, pts in REGIONS.items():
        fg, fr = [], []
        for ra, dec in pts:
            x, y = (int(round(float(v))) for v in w.world_to_pixel_values(ra, dec))
            fg.append(np.median(g[y - 4:y + 5, x - 4:x + 5]))
            fr.append(np.median(r[y - 4:y + 5, x - 4:x + 5]))
        fg, fr = np.mean(fg), np.mean(fr)
        gr = -2.5 * np.log10(fg / fr) if fg > 0 and fr > 0 else float("nan")
        mu_r = 22.5 - 2.5 * np.log10(fr / 0.262**2) if fr > 0 else float("nan")  # per-native-pixel units
        rows.append((name, gr, mu_r))
        print(f"{name:15s} g-r = {gr:5.2f}   mu_r = {mu_r:5.1f} mag/arcsec^2")

    gs, rs = median_filter(g, 7), median_filter(r, 7)
    ok = (gs > 0) & (rs > 0) & (rs > 3 * 1.4826 * np.median(np.abs(rs)))
    gr = np.where(ok, -2.5 * np.log10(np.clip(gs, 1e-9, None) / np.clip(rs, 1e-9, None)), np.nan)
    norm = np.clip((gr - 0.1) / 0.7, 0, 1)  # 0.1 (blue) .. 0.8 (red)
    rgb = np.zeros(gr.shape + (3,), np.uint8)
    rgb[..., 0] = np.where(ok, 60 + 195 * norm, 0)
    rgb[..., 1] = np.where(ok, 90 + 80 * (1 - abs(norm - 0.5) * 2), 0)
    rgb[..., 2] = np.where(ok, 255 - 195 * norm, 0)
    Image.fromarray(rgb[::-1]).save(D / "color_map.png")
    return rows


if __name__ == "__main__":
    main()

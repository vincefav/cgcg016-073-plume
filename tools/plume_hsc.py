"""Plume and arm colours in HSC-SSP PDR3 Wide (grizy), same aperture tracks as the Legacy work.

Inputs: images/cgcg016-073/hsc/cgcg016073_hsc_pdr3_HSC-<B>.fits (see tools/hsc_look.py).
Output: data/plume_hsc.csv

Method: circles of radius R along the PLUME / ARM tracks; compact detected sources
(HSC DETECTED footprints smaller than 4000 px, dilated 6 px) and bad pixels are masked in
every band; fluxes are 2.5-sigma-clipped means x area. Sky is either global (clipped median of
all unmasked pixels within 100" of the plume) or local (strips 25" either side of the track,
perpendicular to it). Errors: the full measurement (apertures + strips) translated to 500
blank positions; colour errors use the scatter of the colour of blank-sky fluxes added to
the target flux, so band covariance is included.
HSC zero point: 27.0 AB (FLUXMAG0 = 10**10.8). Pixel 0.168".
"""
import csv
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from plume_aperture import ARM_N, ARM_S, PLUME  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HSC = ROOT / "images" / "cgcg016-073" / "hsc"
BANDS = "GRIZY"
PS = 0.168
ZP = 27.0
CLIP = 2.5
TIP_BG = (202.21795, -2.02994)  # DESI z=0.351 background galaxy at the plume's NE tip


def load():
    imgs, masks = {}, {}
    for b in BANDS:
        h = fits.open(HSC / f"cgcg016073_hsc_pdr3_HSC-{b}.fits")
        imgs[b] = h[1].data.astype(float)
        masks[b] = h[2].data.astype(np.int64)
        if b == "I":
            wcs, mh = WCS(h[1].header), h[2].header
    bit = lambda n: 1 << mh[f"MP_{n}"]
    bad_bits = bit("NO_DATA") | bit("SAT") | bit("BAD") | bit("EDGE")
    det = np.zeros(imgs["I"].shape, bool)
    bad = np.zeros_like(det)
    for b in BANDS:
        det |= (masks[b] & bit("DETECTED")) > 0
        bad |= (masks[b] & bad_bits) > 0
        bad |= ~np.isfinite(imgs[b])
    lab, n = ndimage.label(det)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    small = np.isin(lab, np.nonzero(sizes < 4000)[0] + 1)
    small = ndimage.binary_dilation(small, iterations=6)
    # always mask the z=0.351 galaxy at the tip, generously
    yy, xx = np.indices(det.shape)
    tx, ty = wcs.world_to_pixel_values(*TIP_BG)
    small |= np.hypot(xx - tx, yy - ty) < 4.0 / PS
    big = det & ~small  # galaxy body + plume footprints
    return imgs, small | bad, big, wcs


def track_pixels(points, wcs, r):
    xy = np.array([wcs.world_to_pixel_values(*p) for p in points])
    return xy, r


def circle_mask(shape, xy, r):
    yy, xx = np.indices(shape)
    m = np.zeros(shape, bool)
    for x, y in xy:
        m |= np.hypot(xx - x, yy - y) <= r
    return m


def strips(shape, xy, r, off):
    d = xy[-1] - xy[0]
    perp = np.array([-d[1], d[0]]) / np.hypot(*d)
    return circle_mask(shape, xy + perp * off, r) | circle_mask(shape, xy - perp * off, r)


def clipped_sum(img, sel):
    v = img[sel]
    mean, _, _ = sigma_clipped_stats(v, sigma=CLIP)
    return mean * sel.sum()


def measure(imgs, bad, target, side, global_sky):
    t = target & ~bad
    out = {}
    for b in BANDS:
        if side is None:
            sky = global_sky[b]
        else:
            s = side & ~bad
            sky = sigma_clipped_stats(imgs[b][s], sigma=CLIP)[1]
        out[b] = clipped_sum(imgs[b] - sky, t)
    return out, t.sum()


def main():
    imgs, bad, big, wcs = load()
    shape = imgs["I"].shape
    yy, xx = np.indices(shape)
    px, py = wcs.world_to_pixel_values(*PLUME[3])
    near = np.hypot(xx - px, yy - py) < 100 / PS
    gsel = near & ~bad & ~big
    global_sky = {b: sigma_clipped_stats(imgs[b][gsel], sigma=CLIP)[1] for b in BANDS}
    blank_ok = ~bad & ~big & ~ndimage.binary_dilation(big, iterations=60)

    rows = []
    rng = np.random.default_rng(1)
    for name, pts in (("plume", PLUME), ("arm N", ARM_N), ("arm S", ARM_S)):
        xy = np.array([wcs.world_to_pixel_values(*p) for p in pts])
        for r_as in (2.6, 3.7, 5.2):
            r = r_as / PS
            target = circle_mask(shape, xy, r)
            for skymode in ("global", "local"):
                if name != "plume" and skymode == "local":
                    continue
                side = strips(shape, xy, r, 25 / PS) if skymode == "local" else None
                f, npix = measure(imgs, bad, target, side, global_sky)
                # blank-sky draws
                ty, tx = target.nonzero()
                sy, sx = side.nonzero() if side is not None else (np.array([], int),) * 2
                draws = []
                for dy, dx in rng.integers(-700, 701, size=(6000, 2)):
                    a_y, a_x = ty + dy, tx + dx
                    b_y, b_x = sy + dy, sx + dx
                    allx, ally = np.concatenate([a_x, b_x]), np.concatenate([a_y, b_y])
                    if allx.min() < 0 or ally.min() < 0 or allx.max() >= shape[1] or ally.max() >= shape[0]:
                        continue
                    if not blank_ok[a_y, a_x].mean() > 0.6:
                        continue
                    tm = np.zeros(shape, bool); tm[a_y, a_x] = True
                    sm = None
                    if side is not None:
                        sm = np.zeros(shape, bool); sm[b_y, b_x] = True
                    draws.append(measure(imgs, bad | big, tm, sm, global_sky)[0])
                    if len(draws) >= 150:
                        break
                row = {"region": name, "radius_as": r_as, "sky": skymode, "n_blank": len(draws)}
                ftot = f["R"] / (npix * PS**2)
                row["mu_r"] = round(ZP - 2.5 * np.log10(ftot), 2) if ftot > 0 else np.nan
                for b in BANDS:
                    sig = np.std([d[b] for d in draws])
                    row[f"sn_{b.lower()}"] = round(f[b] / sig, 1)
                for c1, c2 in ("GR", "RI", "IZ", "RZ", "ZY"):
                    col = -2.5 * np.log10(f[c1] / f[c2]) if f[c1] > 0 and f[c2] > 0 else np.nan
                    sims = [-2.5 * np.log10((f[c1] + d[c1]) / (f[c2] + d[c2]))
                            for d in draws if f[c1] + d[c1] > 0 and f[c2] + d[c2] > 0]
                    row[(c1 + c2).lower()] = round(col, 3)
                    row["e_" + (c1 + c2).lower()] = round(np.std(sims), 3)
                rows.append(row)
                print(row)
    with open(ROOT / "data" / "plume_hsc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

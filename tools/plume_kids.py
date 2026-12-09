"""Plume colours in KiDS DR5 (OmegaCAM g, r, i, i2): a third telescope with its own sky subtraction.

Cutouts (6' box, 0.2"/px, tile KiDS_DR5.0_202.6_-2.5) from the ESO SODA service:
  https://dataportal.eso.org/dataPortal/soda/sync?ID=ivo://eso.org/ID?ADP.2024-12-13T18:13:34.<n>&CIRCLE=202.205 -2.035 0.05
  n = 450 (g), 454 (r), 458 (i), 462 (i2, second i epoch). Saved to images/cgcg016-073/kids/ (gitignored).
Calibration: FLUXCAL ABSOLUTE, PHOTSYS AB, PHOTZP 0 -> m = -2.5 log10(flux).

Masks: compact sources detected on the smoothed r+i image (footprints < 6000 px, dilated 1.2"), the z=0.351 tip galaxy.
Sky, three ways: (a) global clipped median within 100" of the plume, (b) local strips 25" either side of the track,
(c) planar/quadratic fit to source-masked pixels 15-60" from the track and > 60" from the nucleus.
Errors from 150 translated blank placements (with the sky regions moved too for (b); (c) blanks use global sky,
so their errors are conservative). Result 2026-12-09: S/N ~3 per band; the background has structure on the plume scale.
Output: data/plume_kids.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip, sigma_clipped_stats
from astropy.wcs import WCS
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from plume_aperture import ARM_N, ARM_S, PLUME  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "images" / "cgcg016-073" / "kids"
BANDS = ("g", "r", "i", "i2")
PS = 0.2
C = (202.19437, -2.038042)
TIP_BG = (202.21795, -2.02994)
CLIP = 2.5


def load():
    imgs = {b: fits.open(K / f"{b}_sci.fits")[0].data.astype(float) for b in BANDS}
    wcs = WCS(fits.open(K / "r_sci.fits")[0].header)
    det_img = ndimage.gaussian_filter(imgs["r"] + imgs["i"], 1.5)
    _, med, sd = sigma_clipped_stats(det_img, sigma=3)
    det = det_img > med + 3 * sd
    lab, n = ndimage.label(det)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    small = np.isin(lab, np.nonzero(sizes < 6000)[0] + 1)
    small = ndimage.binary_dilation(small, iterations=int(1.2 / PS))
    big = det & ~small
    yy, xx = np.indices(det.shape)
    tx, ty = wcs.world_to_pixel_values(*TIP_BG)
    small |= np.hypot(xx - tx, yy - ty) < 4 / PS
    bad = np.zeros_like(det)
    for b in BANDS:
        bad |= ~np.isfinite(imgs[b]) | (imgs[b] == 0)
    # Large-scale scattered-light halo in the NE corner of the r cutout (off-image bright star):
    # flag pixels whose 20"-scale source-masked background exceeds the median by > 2 sigma of that map,
    # grown by 10", and keep the galaxy + plume footprints themselves out of the flag.
    f = 20
    H, W = (s // f * f for s in det.shape)
    m = np.where(small | big | bad, np.nan, imgs["r"])[:H, :W].reshape(H // f, f, W // f, f)
    bm = np.nanmedian(m, axis=(1, 3))
    bm = ndimage.generic_filter(bm, np.nanmedian, size=5, mode="nearest")
    med, sd = np.nanmedian(bm), 1.4826 * np.nanmedian(np.abs(bm - np.nanmedian(bm)))
    halo_small = ndimage.binary_dilation(bm > med + 2 * sd, iterations=2)
    halo = np.zeros_like(det)
    halo[:H, :W] = np.kron(halo_small, np.ones((f, f), bool)).astype(bool)
    cx, cy = wcs.world_to_pixel_values(*C)
    halo &= np.hypot(xx - cx, yy - cy) > 110 / PS
    load.halo = halo
    return imgs, small | bad, big, wcs


def circles(shape, xy, r):
    yy, xx = np.indices(shape)
    m = np.zeros(shape, bool)
    for x, y in xy:
        m |= np.hypot(xx - x, yy - y) <= r
    return m


def strips(shape, xy, r, off):
    d = xy[-1] - xy[0]
    perp = np.array([-d[1], d[0]]) / np.hypot(*d)
    return circles(shape, xy + perp * off, r) | circles(shape, xy - perp * off, r)


def fitted_sky(img, ok, sel, x0, y0, order):
    yy, xx = np.nonzero(ok)
    X, Y = (xx - x0) / 500, (yy - y0) / 500
    cols = [np.ones_like(X), X, Y] + ([X * X, X * Y, Y * Y] if order == 2 else [])
    A = np.stack(cols, 1)
    v = img[ok]
    keep = ~sigma_clip(v, sigma=3).mask
    coef, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
    ys, xs = np.nonzero(sel)
    Xs, Ys = (xs - x0) / 500, (ys - y0) / 500
    cs = [np.ones_like(Xs), Xs, Ys] + ([Xs * Xs, Xs * Ys, Ys * Ys] if order == 2 else [])
    return np.stack(cs, 1) @ coef


def measure(imgs, mask, target, mode, ctx):
    t = target & ~mask
    out = {}
    for b in BANDS:
        if mode == "global":
            vals = imgs[b][t] - ctx["gsky"][b]
        elif mode == "local":
            s = ctx["side"] & ~mask
            vals = imgs[b][t] - sigma_clipped_stats(imgs[b][s], sigma=CLIP)[1]
        else:
            vals = imgs[b][t] - fitted_sky(imgs[b], ctx["ann"], t, *ctx["xy0"], ctx["order"])
        out[b] = sigma_clipped_stats(vals, sigma=CLIP)[0] * t.sum()
    return out, t.sum()


def color(f, a, b):
    return -2.5 * np.log10(f[a] / f[b]) if f[a] > 0 and f[b] > 0 else np.nan


def main():
    imgs, mask, big, wcs = load()
    shape = mask.shape
    yy, xx = np.indices(shape)
    cx, cy = wcs.world_to_pixel_values(*C)
    dgal = np.hypot(xx - cx, yy - cy) * PS
    px, py = wcs.world_to_pixel_values(*PLUME[3])
    near = np.hypot(xx - px, yy - py) < 100 / PS
    halo = load.halo
    print("halo-flagged fraction", round(halo.mean(), 3), "plume pixels flagged",
          int((halo & circles(shape, np.array([wcs.world_to_pixel_values(*p) for p in PLUME]), 5.2 / PS)).sum()))
    gsel = near & ~mask & ~big & ~halo
    gsky = {b: sigma_clipped_stats(imgs[b][gsel], sigma=CLIP)[1] for b in BANDS}
    blank_ok = ~mask & ~halo & ~ndimage.binary_dilation(big, iterations=int(10 / PS))
    rng = np.random.default_rng(3)
    rows = []
    for name, pts in (("plume", PLUME), ("arm N", ARM_N), ("arm S", ARM_S)):
        xy = np.array([wcs.world_to_pixel_values(*p) for p in pts])
        dtr = np.min([np.hypot(xx - x, yy - y) for x, y in xy], axis=0) * PS
        for r_as in (2.6, 3.7, 5.2):
            target = circles(shape, xy, r_as / PS)
            modes = ("global", "local", "plane", "quad") if name == "plume" else ("global",)
            for mode in modes:
                ctx = {"gsky": gsky, "xy0": (xy[:, 0].mean(), xy[:, 1].mean())}
                if mode == "local":
                    ctx["side"] = strips(shape, xy, r_as / PS, 25 / PS)
                if mode in ("plane", "quad"):
                    ctx["ann"] = (dtr > 15) & (dtr < 60) & ~mask & ~big & ~halo & (dgal > 60)
                    ctx["order"] = 1 if mode == "plane" else 2
                f, npix = measure(imgs, mask, target, mode, ctx)
                draws = []
                ty, tx = target.nonzero()
                if mode == "local":
                    sy, sx = ctx["side"].nonzero()
                for dy, dx in rng.integers(-500, 501, size=(8000, 2)):
                    ay, ax = ty + dy, tx + dx
                    if ay.min() < 0 or ax.min() < 0 or ay.max() >= shape[0] or ax.max() >= shape[1]:
                        continue
                    if blank_ok[ay, ax].mean() < 0.6:
                        continue
                    tm = np.zeros(shape, bool)
                    tm[ay, ax] = True
                    c2 = {"gsky": gsky}
                    md = "global"
                    if mode == "local":
                        by, bx = sy + dy, sx + dx
                        if by.min() < 0 or bx.min() < 0 or by.max() >= shape[0] or bx.max() >= shape[1]:
                            continue
                        sm = np.zeros(shape, bool)
                        sm[by, bx] = True
                        c2["side"] = sm
                        md = "local"
                    draws.append(measure(imgs, mask | big, tm, md, c2)[0])
                    if len(draws) >= 150:
                        break
                row = {"region": name, "radius_as": r_as, "sky": mode, "n_blank": len(draws)}
                mu = f["r"] / (npix * PS ** 2)
                row["mu_r"] = round(-2.5 * np.log10(mu), 2) if mu > 0 else np.nan
                for b in BANDS:
                    row[f"sn_{b}"] = round(f[b] / np.std([d[b] for d in draws]), 1)
                for a, b in (("g", "r"), ("r", "i"), ("r", "i2")):
                    sims = [color({k: f[k] + d[k] for k in BANDS}, a, b) for d in draws]
                    row[a + b.replace("2", "2")] = round(color(f, a, b), 3)
                    row["e_" + a + b] = round(np.nanstd(sims), 3)
                rows.append(row)
                print(row)
    with open(ROOT / "data" / "plume_kids.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

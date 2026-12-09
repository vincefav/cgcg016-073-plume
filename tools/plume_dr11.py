"""Measure the CGCG 016-073 plume and arm controls on matched DR10 and DR11 cutouts.

The two griz cutouts are cached in images/cgcg016-073 when downloaded.
Run python tools/plume_dr11.py to regenerate data/plume_dr11.csv.
"""
import csv

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS

from arm_images import get
from plume_aperture import ARM_N, ARM_S, PLUME
from plume_robust import C, NATIVE_PS, PS, ROOT, ap, mask, shifted

CLIP = 2.5
N_SKY = 500
COLORS = ("gr", "ri", "rz")
MAG_FACTOR = 2.5 / np.log(10)
PLUME_VARIANTS = tuple((radius, sky) for radius in (5, 7, 10) for sky in ("global", "local"))


def flux(bands, pixels):
    return np.array([ap(band, pixels, CLIP) for band in bands])


def aperture_fluxes(bands, valid, target, sides, near):
    """Translate the complete measurement, including sky strips, onto blank sky."""
    yt, xt = target.nonzero()
    ys, xs = sides.nonzero()
    y, x = (np.concatenate(pair) for pair in ((yt, ys), (xt, xs)))
    height, width = valid.shape
    rng = np.random.default_rng(0)
    draws = []
    for dy, dx in rng.integers(-300, 301, size=(20_000, 2)):
        py, px = y + dy, x + dx
        if py.min() < 0 or py.max() >= height or px.min() < 0 or px.max() >= width:
            continue
        if (near[py, px] | ~valid[py, px]).any():
            continue
        on = flux(bands, (yt + dy, xt + dx))
        off = flux(bands, (ys + dy, xs + dx)) if ys.size else 0
        draws.append(on - off)
        if len(draws) == N_SKY:
            return np.array(draws)
    raise RuntimeError(f"Only {len(draws)} valid blank apertures")


def photometry(bands, valid, names, wcs, near, track, radius, sky):
    target = mask(track, wcs, valid.shape, radius)
    sides = np.zeros_like(target)
    if sky == "local":
        for offset in (-25, 25):
            sides |= mask(shifted(track, offset), wcs, valid.shape, radius)
    if not target.any() or (sky == "local" and not sides.any()) or ((target | sides) & ~valid).any():
        raise ValueError("A source or sky aperture has missing data")
    signal = flux(bands, target) - (flux(bands, sides) if sides.any() else 0)
    noise = aperture_fluxes(bands, valid, target, sides, near)
    scatter = noise.std(axis=0, ddof=1)
    r = signal[names.index("r")]
    yield "mu_r", 22.5 - 2.5 * np.log10(r / NATIVE_PS**2) if r > 0 else np.nan
    for name, value, error in zip(names, signal, scatter):
        yield f"sn_{name}", value / error

    # Propagate colors using matched blank apertures across bands, retaining
    # their covariance. A nonpositive flux has no magnitude color.
    offsets, colors = {}, {}
    for color in COLORS:
        if not set(color).issubset(names):
            continue
        a, b = (names.index(name) for name in color)
        if min(signal[a], signal[b]) <= 0:
            yield color, np.nan
            yield f"e_{color}", np.nan
            continue
        colors[color] = -2.5 * np.log10(signal[a] / signal[b])
        offsets[color] = MAG_FACTOR * (noise[:, b] / signal[b] - noise[:, a] / signal[a])
        yield color, colors[color]
        yield f"e_{color}", offsets[color].std(ddof=1)
    if {"gr", "rz"}.issubset(colors):
        yield "rz_minus_line", colors["rz"] - 0.20 * colors["gr"] - 0.20
        yield "e_rz_minus_line", (offsets["rz"] - 0.20 * offsets["gr"]).std(ddof=1)


def measure(path):
    with fits.open(path) as hdus:
        header = hdus[0].header
        bands = hdus[0].data.astype(float)
    names = tuple(header[f"BAND{index}"] for index in range(len(bands)))
    valid = np.all(np.isfinite(bands) & (bands != 0), axis=0)
    for band in bands:
        band -= sigma_clipped_stats(band[valid], sigma=3)[1]
    wcs = WCS(header, naxis=2)
    near = mask([C], wcs, valid.shape, 110 / PS)
    for name, track in (("plume", PLUME), ("arm N", ARM_N), ("arm S", ARM_S)):
        # The nearby offset strips intersect the disk at the arm controls.
        variants = PLUME_VARIANTS if name == "plume" else ((7, "global"),)
        for radius, sky in variants:
            result = photometry(bands, valid, names, wcs, near, track, radius, sky)
            yield dict(release=header["VERSION"], region=name, radius_px=radius, sky=sky,
                       **{key: round(float(value), 4) for key, value in result})


def main():
    dr10 = get("fits-cutout", "deep_dr10_griz.fits", *C, PS, 700, "ls-dr10", "griz")
    dr11 = get("fits-cutout", "deep_dr11.fits", *C, PS, 700, "ls-dr11-south", "griz")
    rows = [*measure(dr10), *measure(dr11)]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / "data" / "plume_dr11.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

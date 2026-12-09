"""Total light, width profile and stellar mass of the NE plume, from HSC r and g.

Plume region: pixels within a perpendicular half-width W of the PLUME track polyline (extended 10" past both
ends), excluding r < 55" from the nucleus, compact sources (HSC DETECTED footprints < 4000 px, dilated) and the
z=0.351 tip galaxy. Masked pixels are filled with the clipped mean of their track segment, so the total is not
biased low by masking. Sky: clipped median of strips 25-40" either side of the track.
Width: mean r profile perpendicular to the track, FWHM from the half-max crossing.
Mass: Bell et al. 2003 log(M/L_r) = -0.306 + 1.097 (g-r); distance 53 Mpc (DM 33.62); M_r,sun = 4.65 (AB).
HSC over-subtracts sky around large galaxies (Poliakov+2026), so the luminosity is a lower limit.
"""
import sys
from pathlib import Path

import numpy as np
from astropy.stats import sigma_clipped_stats

sys.path.insert(0, str(Path(__file__).parent))
import plume_hsc as P  # noqa: E402
from plume_aperture import PLUME  # noqa: E402

DM = 5 * np.log10(53e6) - 5
MSUN_R = 4.65


def main():
    imgs, mask, big, wcs = P.load()
    xy = np.array([wcs.world_to_pixel_values(*p) for p in PLUME])
    d = xy[-1] - xy[0]
    u = d / np.hypot(*d)
    perp = np.array([-u[1], u[0]])
    yy, xx = np.indices(mask.shape)
    rel = np.stack([xx - xy[0][0], yy - xy[0][1]], -1)
    s = rel @ u  # along-track (pixels)
    t = rel @ perp  # across-track
    L = np.hypot(*d)
    ext = 10 / P.PS
    cx, cy = wcs.world_to_pixel_values(202.19437, -2.038042)
    core = np.hypot(xx - cx, yy - cy) < 55 / P.PS
    along = (s > -ext) & (s < L + ext) & ~core
    res = {}
    for b in ("G", "R"):
        img = imgs[b]
        side = along & (np.abs(t) > 25 / P.PS) & (np.abs(t) < 40 / P.PS) & ~mask
        sky = sigma_clipped_stats(img[side], sigma=2.5)[1]
        res[b] = (img - sky)
    # width profile in r
    tb = np.arange(-30, 31, 1.0)
    prof = []
    for t0 in tb:
        sel = along & (np.abs(t / (1 / P.PS) - t0) < 0.5) & ~mask
        prof.append(sigma_clipped_stats(res["R"][sel], sigma=2.5)[0])
    prof = np.array(prof)
    pk = prof.max()
    above = tb[prof > pk / 2]
    fwhm = above.max() - above.min()
    print("perpendicular profile (arcsec, r flux/px):")
    for t0, p in zip(tb[::3], prof[::3]):
        print(f"  {t0:+5.0f}  {p:8.4f}")
    print(f"FWHM ~ {fwhm:.0f}\" = {fwhm * 53e3 / 206265:.1f} kpc")
    out = {}
    for half in (8, 12, 16):
        reg = along & (np.abs(t) < half / P.PS)
        tot = {}
        for b in ("G", "R"):
            segs = np.digitize(s, np.linspace(-ext, L + ext, 9))
            total = 0.0
            for k in np.unique(segs[reg]):
                sel = reg & (segs == k)
                fill = sigma_clipped_stats(res[b][sel & ~mask], sigma=2.5)[0]
                vals = np.where(mask[sel], fill, res[b][sel])
                total += vals.sum()
            tot[b] = total
        m_r = P.ZP - 2.5 * np.log10(tot["R"])
        gr = -2.5 * np.log10(tot["G"] / tot["R"])
        M_r = m_r - DM
        Lr = 10 ** (-0.4 * (M_r - MSUN_R))
        ml = 10 ** (-0.306 + 1.097 * gr)
        out[half] = (m_r, M_r, gr, Lr, ml * Lr)
        print(f"half-width {half}\": m_r {m_r:.2f}  M_r {M_r:.2f}  g-r {gr:.2f}  L_r {Lr:.2e}  M/L {ml:.2f}  M* {ml * Lr:.2e}")
    print(f"track length {L * P.PS:.0f}\" + 20\" = {(L * P.PS + 20) * 53e3 / 206265:.1f} kpc")


if __name__ == "__main__":
    main()

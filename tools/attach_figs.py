"""Annotated HSC figures for sharing (email attachments, README).

Reads the HSC cutouts (images/cgcg016-073/hsc/, see tools/hsc_look.py) and writes
  images/cgcg016-073/attach_1_hsc_field.jpg  - galaxy + plume, ~3' field, labels, compass, scale bar
  images/cgcg016-073/attach_2_hsc_plume.jpg  - 70" zoom on the plume, background galaxy at the tip labelled
North up, east left. The dotted row crossing both images is an HSC detector defect, left as is. Scale at 53 Mpc: 0.257 kpc/arcsec.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
HSC = ROOT / "images" / "cgcg016-073" / "hsc"
OUT = ROOT / "images" / "cgcg016-073"
PS = 0.168
KPC_PER_AS = 53e3 / 206265
TIP_BG = (202.21795, -2.02994)
PLUME_MID = (202.2128, -2.0303)


def font(size):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rgb(imgs, sl, soft, top):
    def st(x):
        return np.clip(np.arcsinh(x / soft) / np.arcsinh(top / soft), 0, 1)
    a = np.dstack([st(imgs["I"][sl]), st(imgs["R"][sl]), st(imgs["G"][sl] * 1.2)])
    return Image.fromarray((a * 255).astype(np.uint8)[::-1])


def to_disp(wcs, radec, y0, x0, h, scale):
    x, y = wcs.world_to_pixel_values(*radec)
    return ((float(x) - x0) * scale, (h - 1 - (float(y) - y0)) * scale)


def decorate(im, scale, bar_as, title, sub):
    d = ImageDraw.Draw(im)
    W, H = im.size
    f, fs = font(max(18, W // 45)), font(max(14, W // 60))
    # scale bar
    L = bar_as / PS * scale
    x1, y1 = W - 40 - L, H - 45
    d.line([(x1, y1), (x1 + L, y1)], fill="white", width=4)
    d.text((x1, y1 - 34), f'{bar_as}" = {bar_as * KPC_PER_AS:.1f} kpc', fill="white", font=fs)
    # compass (north up, east left)
    cx, cy, a = 95, H - 60, 45
    d.line([(cx, cy), (cx, cy - a)], fill="white", width=3)
    d.line([(cx, cy), (cx - a, cy)], fill="white", width=3)
    d.text((cx - 7, cy - a - 26), "N", fill="white", font=fs)
    d.text((cx - a - 24, cy - 11), "E", fill="white", font=fs)
    d.text((20, 15), title, fill="white", font=f)
    d.text((20, 15 + f.size + 6), sub, fill=(200, 200, 200), font=fs)
    return d


def arrow(d, p_from, p_to, text, f, color=(255, 230, 120)):
    d.line([p_from, p_to], fill=color, width=3)
    v = np.subtract(p_to, p_from)
    v = v / np.hypot(*v)
    n = np.array([-v[1], v[0]])
    tip = np.array(p_to)
    d.polygon([tuple(tip), tuple(tip - 14 * v + 7 * n), tuple(tip - 14 * v - 7 * n)], fill=color)
    tw = d.textlength(text.split("\n")[0], font=f)
    d.multiline_text((p_from[0] - tw / 2, p_from[1] - 2 * f.size - 6), text, fill=color, font=f, align="center")


def main():
    hd = {b: fits.open(HSC / f"cgcg016073_hsc_pdr3_HSC-{b}.fits")[1] for b in "GRI"}
    imgs = {b: hd[b].data.astype(float) for b in "GRI"}
    wcs = WCS(hd["I"].header)
    cx, cy = (float(v) for v in wcs.world_to_pixel_values(202.205, -2.033))

    # 1: field
    h = 530
    x0, y0 = int(cx) - h, int(cy) - h
    sl = (slice(y0, y0 + 2 * h), slice(x0, x0 + 2 * h))
    im = rgb(imgs, sl, 0.06, 60)
    scale = 1100 / im.size[0]
    im = im.resize((1100, 1100), Image.LANCZOS)
    d = decorate(im, scale, 30, "CGCG 016-073 (PGC 47278)", "Subaru HSC-SSP PDR3 Wide, g r i")
    fl = font(24)
    pm = to_disp(wcs, (202.2132, -2.0310), y0, x0, 2 * h, scale)
    arrow(d, (pm[0] - 40, pm[1] - 170), (pm[0], pm[1] - 15), "NE plume", fl)
    im.save(OUT / "attach_1_hsc_field.jpg", quality=92)

    # 2: plume zoom
    pcx, pcy = (float(v) for v in wcs.world_to_pixel_values(202.2120, -2.0300))
    h = 230
    x0, y0 = int(pcx) - h, int(pcy) - h
    sl = (slice(y0, y0 + 2 * h), slice(x0, x0 + 2 * h))
    im = rgb(imgs, sl, 0.02, 8)
    scale = 1000 / im.size[0]
    im = im.resize((1000, 1000), Image.LANCZOS)
    d = decorate(im, scale, 10, "The plume (zoom)", "HSC g r i, hard stretch; the disk edge is at lower right")
    fl = font(22)
    tp = to_disp(wcs, TIP_BG, y0, x0, 2 * h, scale)
    arrow(d, (tp[0] - 40, tp[1] - 170), (tp[0] - 4, tp[1] - 22), "background galaxy\nDESI z = 0.351", fl, (140, 220, 255))
    pm = to_disp(wcs, PLUME_MID, y0, x0, 2 * h, scale)
    arrow(d, (pm[0] + 120, pm[1] + 260), (pm[0] + 10, pm[1] + 30), "smooth plume, g-r ~ 0.6", fl)
    im.save(OUT / "attach_2_hsc_plume.jpg", quality=92)


if __name__ == "__main__":
    main()

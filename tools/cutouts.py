"""Rank obscure candidates and fetch Legacy Survey DR10 color cutouts.

Ranking: many independent diameter measurements (n_ddf, a proxy for being
big and visible) with few NED notes and cross-ids (a proxy for neglect).
Writes data/shortlist.csv, images/cutouts/*.jpg and images/contact_sheet.jpg.
"""
import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
N = 120
SIZE = 256
URL = "https://www.legacysurvey.org/viewer/jpeg-cutout"
STUDIED = ("SN", "MRK", "VCC", "HARO", "SHOC", "ZW", "KAZ", "[")


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def shortlist():
    rows = list(csv.DictReader(open(ROOT / "data" / "ned_candidates.csv")))
    keep = [x for x in rows
            if not x["prefname"].upper().startswith(STUDIED)
            and int(x["n_notes"]) <= 1 and int(x["n_crosref"]) <= 60
            and int(x["n_ddf"]) >= 8 and float(x["z"]) < 0.014]
    keep.sort(key=lambda x: (-int(x["n_ddf"]), float(x["z"])))
    keep = keep[:N]
    with open(ROOT / "data" / "shortlist.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx"] + list(keep[0]))
        w.writeheader()
        for i, x in enumerate(keep):
            w.writerow({"idx": i, **x})
    return keep


def fetch(x):
    out = ROOT / "images" / "cutouts" / f"{slug(x['prefname'])}.jpg"
    for attempt in range(8):
        if out.exists():
            break
        r = requests.get(URL, params={"ra": x["ra"], "dec": x["dec"], "layer": "ls-dr10",
                                      "pixscale": 0.6, "size": SIZE}, timeout=60)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        out.write_bytes(r.content)
        time.sleep(0.5)
    return out


def main():
    (ROOT / "images" / "cutouts").mkdir(parents=True, exist_ok=True)
    keep = shortlist()
    with ThreadPoolExecutor(2) as ex:
        paths = list(ex.map(fetch, keep))
    cols = 12
    rows = (len(paths) + cols - 1) // cols
    t = 160
    sheet = Image.new("RGB", (cols * t, rows * t), "black")
    d = ImageDraw.Draw(sheet)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((t, t))
        x, y = (i % cols) * t, (i // cols) * t
        sheet.paste(im, (x, y))
        d.text((x + 4, y + 3), str(i), fill="yellow")
    sheet.save(ROOT / "images" / "contact_sheet.jpg", quality=85)
    print(f"{len(paths)} cutouts -> images/contact_sheet.jpg")


if __name__ == "__main__":
    main()

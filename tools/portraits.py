"""High-res Legacy Survey portraits of the finalists, plus a labeled sheet."""
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
URL = "https://www.legacysurvey.org/viewer/jpeg-cutout"

# label, NED name, ra, dec, NED refs (tools/ned_refs.py, 2026-12-08)
FINALISTS = [
    ("A", "ESO 575- G 029", 193.9985605, -19.2687231, 37),
    ("B", "ESO 551- G 030", 70.6130906, -17.4547933, 25),
    ("C", "CGCG 016-073", 202.19437, -2.038042, 26),
    ("D", "ESO 547- G 011", 47.37426, -17.41619, 26),
    ("E", "ESO 581- G 013", 225.0684032, -18.544482, 26),
    ("F", "ESO 572-IG 032", 179.6897, -19.8421, 17),
    ("G", "ESO 581- G 017", 225.479404840679, -18.6077141544408, 14),
    ("H", "ESO 580- G 004", 219.30787041445998, -18.679843648179997, 16),
    ("I", "WISEA J030828.44-074908.1", 47.1185, -7.81893, 20),
]


def get(label, ra, dec):
    out = ROOT / "images" / "portraits" / f"{label}.jpg"
    if out.exists():
        return out
    for attempt in range(8):
        r = requests.get(URL, params={"ra": ra, "dec": dec, "layer": "ls-dr10",
                                      "pixscale": 0.3, "size": 600}, timeout=90)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        out.write_bytes(r.content)
        time.sleep(1)
        return out
    raise RuntimeError(f"rate-limited on {label}")


def main():
    (ROOT / "images" / "portraits").mkdir(parents=True, exist_ok=True)
    t, cols = 400, 3
    sheet = Image.new("RGB", (cols * t, 3 * t), "black")
    d = ImageDraw.Draw(sheet)
    for i, (label, name, ra, dec, refs) in enumerate(FINALISTS):
        im = Image.open(get(label, ra, dec)).convert("RGB").resize((t, t))
        x, y = (i % cols) * t, (i // cols) * t
        sheet.paste(im, (x, y))
        d.rectangle((x, y, x + t, y + 22), fill=(0, 0, 0))
        d.text((x + 6, y + 5), f"{label}  {name}  ({refs} refs)", fill="yellow")
    sheet.save(ROOT / "images" / "finalists.jpg", quality=90)
    print("-> images/finalists.jpg")


if __name__ == "__main__":
    main()

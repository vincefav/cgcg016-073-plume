"""Pull nearby, well-photographed galaxies from NED TAP in RA slices.

Writes data/ned_candidates.csv. Name filtering (dropping NGC/IC/UGC/Messier)
happens here in Python because LIKE clauses make NED time out.
"""
import csv
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

TAP = "https://ned.ipac.caltech.edu/tap/sync"
COLS = ("prefname, ra, dec, gallat, z, zflag, n_crosref, n_notes, n_gphot, "
        "n_ddf, n_class, n_images, n_spectra, n_dist")
FAMOUS = ("NGC", "IC", "MESSIER", "UGC", "ARP", "HOLMBERG")


def slice_query(ra0):
    q = (f"SELECT {COLS} FROM NEDTAP.objdir WHERE prefphytype='G' "
         f"AND ra >= {ra0} AND ra < {ra0 + 15} "
         "AND dec BETWEEN -20 AND 32 AND z BETWEEN 0.004 AND 0.02 "
         "AND n_ddf >= 3 AND (gallat > 30 OR gallat < -30)")
    for _ in range(3):
        r = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL",
                                     "FORMAT": "csv", "QUERY": q}, timeout=120)
        if r.text.startswith("prefname"):
            return list(csv.DictReader(io.StringIO(r.text)))
    print(f"slice {ra0} failed: {r.text[:200]}", file=sys.stderr)
    return []


def main():
    with ThreadPoolExecutor(6) as ex:
        rows = [x for part in ex.map(slice_query, range(0, 360, 15)) for x in part]
    keep = [x for x in rows
            if not x["prefname"].upper().replace(" ", "").startswith(
                tuple(f.replace(" ", "") for f in FAMOUS))]
    out = Path(__file__).resolve().parent.parent / "data" / "ned_candidates.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0]))
        w.writeheader()
        w.writerows(keep)
    print(f"{len(rows)} galaxies pulled, {len(keep)} without famous-catalog names -> {out}")


if __name__ == "__main__":
    main()

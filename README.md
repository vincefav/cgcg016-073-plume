# CGCG 016-073 and its northeastern plume

An amateur investigation of **CGCG 016-073** (PGC 47278; 13:28:46.6 −02:02:17; cz ≈ 3,700 km/s, ~53 Mpc),
a spiral that no published paper appears to study. It has a smooth, red plume leaving the east side of the disk
and arcing ~90″ to the northeast. All data are public survey data; the analysis was done with AI assistance
(Claude, with cross-checks by GPT and Gemini).

**Start here: [the dossier](galaxies/cgcg016-073.md)**, which has every measurement, method, caveat and source.

![HSC gri image](images/cgcg016-073/attach_1_hsc_field.jpg)

## Summary (2026-12-09)

| Question | Answer |
|---|---|
| Is the plume real? | Yes: seen in Legacy Surveys DR10/DR11, HSC-SSP PDR3 Wide and KiDS DR5. |
| Shape | ~10″ (2.6 kpc) wide, smooth, no star-forming knots; μ_r ≈ 25.6–25.8 (Legacy), 26.0–26.2 (HSC, over-subtracted sky). |
| Color | g−r 0.56–0.71 vs 0.12–0.22 for the outer arms; NUV per unit r-band light 3–4× lower than the arms. |
| Galactic cirrus? | No AllWISE 12 µm counterpart; smooth 100 µm field; no overlap with Poliakov+2026 HSC cirrus polygons. Red-band colors (r−i, r−z) are borderline on the SSLS and Román+2020 cuts. Open, leaning stream. |
| Core at the tip? | No: the compact source there is a background galaxy (DESI DR1, z = 0.351). |
| Mass if stellar | Outer plume M_r ≈ −14.7, M* ≈ 1.5×10⁸ M☉ (lower limit), ~1% of the host. |
| Distance of the plume | Untested. Needs a spectrum. |

## Layout

- `galaxies/cgcg016-073.md`: the dossier.
- `tools/`: every script (Python 3, numpy/astropy/scipy). Each docstring says what it reads and writes.
- `data/`: measurement tables and catalog pulls.
- `images/cgcg016-073/`: figures and the smaller FITS cutouts. HSC and KiDS cutouts are not redistributed; the fetch URLs are in `tools/hsc_look.py` and `tools/plume_kids.py`.
- `PAPERCUTS.md`: tooling problems hit along the way.

## How this galaxy was picked (2026-12-08)

1. `tools/ned_pull.py`: NED TAP, z 0.004–0.02, dec −20…+32, |b| > 30°, ≥3 diameter measurements; drops NGC / IC / UGC /
   Messier / Arp names. 12,119 pulled, 8,619 kept → `data/ned_candidates.csv`.
2. `tools/cutouts.py`: drops supernova hosts, Markarian, VCC and other well-studied lists; ≤1 NED note, ≤60 cross-IDs,
   ≥8 diameter measurements; top 120 with Legacy Survey DR10 cutouts → `images/contact_sheet.jpg`.
3. `tools/ned_refs.py`: NED reference counts (control NGC 4258: 1,466).
4. `tools/portraits.py`: portraits of 9 finalists → `images/finalists.jpg`. CGCG 016-073 was chosen for its plume;
   an ADS search found no paper about it.

## Data credits

This work uses public data from: the DESI Legacy Imaging Surveys (DR10, DR11) and DESI DR1; the Hyper Suprime-Cam
Subaru Strategic Program (PDR3), which includes data collected at the Subaru Telescope operated by NAOJ and is
processed with the LSST software stack; the Kilo-Degree Survey (KiDS DR5, ESO VST, via the ESO Science Archive);
GALEX; WISE/AllWISE and the WSSA 12 µm map (via IRSA and CDS); the SFD dust map (via IRSA); HIPASS; FASHI (FAST);
and the NASA/IPAC Extragalactic Database (NED). Literature via NASA ADS/SciX and arXiv.

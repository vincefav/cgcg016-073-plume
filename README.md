# Operation: Adopt a Galaxy

Goal: become the world's foremost expert on one galaxy nobody has bothered with,
and learn everything public data can say about it.

## Pipeline (2026-12-08)

1. `tools/ned_pull.py`: pulls galaxies from NED TAP with z 0.004–0.02, dec −20…+32,
   |b| > 30°, and at least 3 diameter measurements. Drops NGC / IC / UGC / Messier / Arp names.
   12,119 pulled, 8,619 kept → `data/ned_candidates.csv`.
2. `tools/cutouts.py`: drops supernova hosts, Markarian, Virgo-cluster (VCC) and other
   well-studied lists. Requires ≤1 NED note, ≤60 cross-IDs and ≥8 diameter measurements
   (a proxy for being big on the sky), keeps the top 120, and fetches Legacy Survey DR10
   cutouts → `images/contact_sheet.jpg`.
3. `tools/ned_refs.py`: counts NED references per name. The NGC 4258 control has 1,466.
4. `tools/portraits.py`: 600 px portraits of 9 finalists at 0.3″/px → `images/finalists.jpg`.

Pink and magenta blobs on the contact sheet are DR10 color artifacts from missing bands,
not real colors.

## Finalists

| | NED name | RA, Dec | z | ~Distance* | NED refs | Look |
|---|---|---|---|---|---|---|
| A | ESO 575- G 029 | 193.999, −19.269 | 0.01056 | ~150 Mly | 37 | Grand-design spiral, Milky Way-sized |
| B | ESO 551- G 030 | 70.613, −17.455 | 0.01072 | ~150 Mly | 25 | Face-on flocculent spiral |
| **C** | **CGCG 016-073** | 202.194, −2.038 | 0.01222 | ~170 Mly | 26 | Tight spiral with a long tidal arm sweeping out |
| D | ESO 547- G 011 | 47.374, −17.416 | 0.00735 | ~105 Mly | 26 | Faint barred spiral |
| E | ESO 581- G 013 | 225.068, −18.544 | 0.01036 | ~145 Mly | 26 | Compact barred spiral |
| F | ESO 572-IG 032 | 179.690, −19.842 | 0.00552 | ~77 Mly | 17 | Interacting pair, mid-merger |
| G | ESO 581- G 017 | 225.479, −18.608 | 0.01103 | ~155 Mly | 14 | Small, plain |
| H | ESO 580- G 004 | 219.308, −18.680 | 0.00864 | ~120 Mly | 16 | Ragged, patchy spiral |
| I | WISEA J030828.44-074908.1 | 47.119, −7.819 | 0.01220 | ~170 Mly | 20 | Spiral with a satellite plume |

\*Hubble-law distance, d ≈ cz / 70 km/s/Mpc. Peculiar velocities make these rough (±10–20%).

"NED refs" counts every paper that mentions the object, mostly all-sky catalog and survey
papers. Whether any finalist has a **dedicated** paper still needs an ADS check
(full-text search on each designation and its aliases).

## Chosen: C, CGCG 016-073

See the [full dossier](galaxies/cgcg016-073.md). Our ADS search found no dedicated paper.
The smooth northeastern plume is a candidate tidal stream. It is redder than the sampled
outer arms in both Legacy Surveys releases, and its distance remains unknown.

## Next steps

- [ ] ADS check on the top 2–3: any paper with the galaxy in its title or abstract?
- [ ] Pick one and pull everything: NED photometry/SED, DESI / 6dF spectra, Galaxy Zoo vote
      fractions, HI (ALFALFA/HIPASS), GALEX UV.
- [ ] Measure it ourselves: size, stellar mass, star formation rate, arm pitch angle, tidal features.
- [ ] Register a domain, publish the profile page, and release processed images under CC-BY.

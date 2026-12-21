# Drive isogonals (mirror)

A copy of the shared Google Drive folder **Isogonals** (the community's .off files and lists), taken on 2026-12-21
with `research/pages/drive_crawl.py`. The folder tree is kept as it is on the Drive:

- `4D isogonals.txt`, `5D isogonals.txt`, `3D honeycomb isogonals.txt`: the lists (the 4D one is the formal names
  list, also at `research/pages/4D isogonals.txt`).
- `4D symmetries/<Symmetry>/<code>.off`: one file per list code (`kideca-120-19` ...). `research/pages/drive_offcheck.py`
  checks the viewers' shapes against these (`research/pages/formal_names_drive.json`).
- `Other/`: further polytopes, some in 5 to 8 dimensions.

Left out: `OFFBuilder/OFFBuilder.exe` and `qconvex.exe` (Windows programs, not shapes).
`Other/Bitetracontachorofold triacontadiswirlzetton.off` (8OFF, 390 MB) is stored gzipped and split:
`cat "…off.gz.part"* | gunzip > "…off"`.

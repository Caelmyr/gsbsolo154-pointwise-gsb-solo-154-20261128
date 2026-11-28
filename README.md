# FolioTrace

FolioTrace documents original transmitted-light photographs of laid paper. Trace a short profile across a fragment for chain-wire impressions or fine laid lines. Inspect visible watermark regions, relative transmission, dark fibre inclusions, the paper deckle, and differences between current surface and transmitted light.

```bash
docker compose up --build -d
```

Open [the local workbench](http://127.0.0.1:8203/) and choose **Open folio FT-6**. The built-in images are explicit synthetic exercises. Save **Chain spacing ledger** on a transmitted view, then choose that recorded position in **Chain line detail** on the present or same-grid repeat view.

Original opaque support masks, physical scale and the captured lighting mode accompany their images. Findings can be verified, reproduced, and packaged with the original images in a field archive. Measured wire impressions and optical marks provide documentation to inspect alongside other evidence. [National Gallery of Victoria study of paper watermarks and chain lines](https://www.ngv.vic.gov.au/essay/the-paper-trail-a-study-of-watermarks-in-the-national-gallery-of-victorias-collection-of-albrecht-durer-prints/)

## Pre-creased fold reconstruction

Open **Open fold strip FT-F1** for a synthetic four-panel pre-creased exercise. The fold tools only use the bright lines you confirm as pre-creases, each carrying your mountain/valley mark against the original recto face.

- **Fold reconstruction plan** searches for a sequence in which every fold turns one contiguous block about one crease, every layer crossing the hinge owns that crease unused, and the actual bend matches its mark. A sequence is emitted only when every pre-creased line is consumed and the sheet ends as a single stack; otherwise the finding is marked unusable and no steps are returned.
- The plan reports which face-inspection sites end directly contactable from above and which are covered and need the clamp reopened.
- **Folded colour-point verification** pairs the flat transmitted view with the same-grid reflected or raking photograph taken after folding, samples each exposed site at its true folded origin, and compares the measured RGB against your reference values using per-channel tolerances. Measured wrong colours are reported with their folded table position and channel departure; covered sites are listed as pending. A finding can be verified only when every promised exposed site matches.
- The original **Fold-light comparison** paired transmitted/reflected operation remains available alongside the fold-specific tools.

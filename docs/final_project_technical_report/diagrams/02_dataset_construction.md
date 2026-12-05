# Figure 2 — Dataset Construction, Audit, and Split

Pipeline from raw FITS pairs to frozen train/validation/test CSV files.

```mermaid
flowchart LR
  subgraph RAW["Raw dataset"]
    IMG["imagedata_ID.fits<br/>5 data HDUs<br/>g, r, i, z, y (documented order)"]
    MSK["maskdata_ID.fits<br/>1 integer data HDU"]
  end

  subgraph INDEX["Manifest and integrity"]
    SCAN["scan_dataset()<br/>pair image and mask by sample ID"]
    VAL["validate_manifest()<br/>shape, dtype, pairing, duplicate checks"]
    MCSV["manifest.csv<br/>2879 matched samples"]
  end

  subgraph AUDIT["Pixel and label audit"]
    MA["mask_audit.json<br/>2908 mask records"]
    AS["audit_summary.json<br/>observed raw values 0-4<br/>non-finite mask pixels: 0"]
    MAP["class_mapping.json<br/>0 to 255 ignore<br/>1 to 0 Core<br/>2 to 1 Bar<br/>3 to 2 Arms<br/>4 to 3 Stars"]
  end

  subgraph SPLIT["Frozen stratified split"]
    SIG["Per-sample class-presence signature<br/>sorted set of raw trainable values"]
    HASH["Deterministic SHA-256 ordering<br/>hash of seed 42 and sample_id"]
    ALLOC["Smallest-signature-first groups<br/>largest-remainder apportionment"]
    OUT["train.csv 2015 / val.csv 432 / test.csv 432<br/>split_summary.json"]
  end

  IMG --> SCAN
  MSK --> SCAN --> VAL --> MCSV
  MSK --> MA --> AS
  MA --> SIG
  MAP --> SIG
  MCSV --> SIG
  SIG --> HASH --> ALLOC --> OUT

  AS -. "29 unmatched audit IDs ignored" .-> SIG
```

## Verified construction facts

| Fact | Value | Evidence |
|---|---|---|
| Matched samples in the manifest | 2879 | `dataset/metadata/split_summary.json` |
| Mask records in the audit | 2908 | `dataset/metadata/split_summary.json` |
| Unmatched audit IDs explicitly ignored | 29 | `ignored_unmatched_audit_ids` |
| Train / validation / test sizes | 2015 / 432 / 432 | `split_summary.json`, CSV row counts |
| Ratios | 0.70 / 0.15 / 0.15 | `split_summary.json` |
| Seed | 42 | `split_summary.json`, configs |
| Stratification unit | Class-presence signature per sample | `src/data/split_dataset.py` |
| Integrity checks | All pass | `split_summary.json` |

## Important interpretation

The split balances **which classes are present in each sample**, not the number
of pixels per class. The dataset remains severely imbalanced at pixel level.
For example, the training split contains 17,293 core pixels, 3,654,361 bar
pixels, 11,275,263 arm pixels, and 17,895 star pixels. A split can still contain
a rare class with very low pixel support. No pixel-level class balance is
claimed.

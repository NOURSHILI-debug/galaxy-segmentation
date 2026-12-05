# Final 15-20 Minute Presentation Plan

## Slide 1 — Title

**Objective:** establish scope and authorship.

**Key information:** Galaxy Structure Segmentation using SegFormer-B0; 208 x 208 five-band astronomy images; 4 segmentation classes.

**Visual:** clean title with one original galaxy, ground-truth mask, and prediction.

**Oral:** present the scientific task in one minute and define the final result as evidence-based.

**Terms:** semantic segmentation, Pan-STARRS, Galaxy Zoo: 3D.

**Likely questions:** What exact data and model did you use?

## Slide 2 — Scientific context

**Objective:** explain why manual morphology is difficult.

**Visual:** galaxy with core/bar/arms/stars annotations.

**Oral:** emphasize faint boundaries, overlap, and labor cost.

**Likely questions:** Why is this scientifically useful?

## Slide 3 — Problem and classes

**Objective:** define four pixel classes and ignore label.

**Visual:** 5x3 table of raw value, training ID, and class visual.

**Terms:** supervised labels, ignore 255.

**Likely questions:** Why not have a background class?

## Slide 4 — Dataset

**Objective:** show audit facts.

**Visual:** 2879/2908 and split 2015/432/432 diagram.

**Oral:** explain 29 unmatched masks and no split overlap.

**Terms:** matched pair, class-presence stratification.

**Likely questions:** How did you prevent leakage?

## Slide 5 — Segmentation task

**Objective:** contrast segmentation with classification/detection.

**Visual:** three diagrams or one compact comparison table.

**Likely questions:** Why segmentation rather than classification?

## Slide 6 — Preprocessing and data contract

**Objective:** explain E0 pipeline.

**Visual:** Mermaid data pipeline.

**Oral:** mention per-band percentile normalization and valid-mask exclusion.

**Likely questions:** How are NaNs and masks handled?

## Slide 7 — SegFormer-B0 architecture

**Objective:** explain full forward flow.

**Visual:** architecture Mermaid or four-stage diagram.

**Oral:** five bands → adapter → MiT-B0 → MLP fusion → four logits.

**Terms:** hierarchical encoder, hidden states, MLP decoder, fine-tuning.

**Likely questions:** Why is SegFormer suitable and why B0?

## Slide 8 — Adapter justification

**Objective:** defend five-band handling.

**Visual:** 5x208x208 → 1x1 Conv5→3 → 3x208x208.

**Oral:** preserve all bands, avoid unverified band discard, maintain pretrained stem.

**Likely questions:** Why not select g/r/i?

## Slide 9 — Training

**Objective:** explain reproducible run.

**Visual:** training flowchart and configuration table.

**Key values:** 2015 train, 432 val, seed 42, AdamW 6e-5, batch 2, weighted CE+Dice, five epochs.

**Likely questions:** How was the best checkpoint selected?

## Slide 10 — D9.1/D10 results

**Objective:** present measured baseline.

**Visual:** epoch Dice line plus test per-class bar chart.

**Key numbers:** val 0.587218, test macro Dice 0.606334, macro IoU 0.462152, pixel accuracy 0.831347.

**Oral:** do not call test pixel accuracy the strongest result; explain macro averaging.

**Likely questions:** Is Dice better than IoU, and why is macro used?

## Slide 11 — Error analysis

**Objective:** explain Bar weakness.

**Visual:** confusion matrix and one Bar→Arms example.

**Key finding:** 495,055 Bar pixels predicted as Arms; Bar recall 0.295599.

**Likely questions:** Is this model bias or annotation ambiguity?

## Slide 12 — Optimizations and honest status

**Objective:** separate implementation from empirical optimization.

**Visual:** D13 component table: implemented, smoke, full run absent.

**Oral:** focal/Tversky/combined/augmentation/sampling were implemented and tested, but no full optimization conclusion exists.

**Likely questions:** Which experiment improved the baseline?

## Slide 13 — Qualitative results

**Objective:** show visually meaningful success/failure.

**Visual:** selected strong and difficult test examples.

**Oral:** identify Arms regions recovered, Bar missed, Stars false positive, and Core ambiguity.

**Likely questions:** Why did you select these examples?

## Slide 14 — Limitations and future work

**Objective:** close with scientific realism.

**Visual:** limitation→next experiment map.

**Key themes:** single seed, no external data, annotation ambiguity, small GPU, no architecture comparison.

**Likely questions:** What would you do with more GPU time?

## Slide 15 — Contributions and conclusion

**Objective:** summarize actual work and strongest conclusion.

**Visual:** five achievement cards.

**Oral:** pipeline completed, baseline established, Bar is the unresolved challenge.

**Likely questions:** What is your actual contribution versus pretrained components?

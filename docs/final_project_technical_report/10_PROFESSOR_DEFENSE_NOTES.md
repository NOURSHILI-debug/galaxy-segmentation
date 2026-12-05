# 10 — Professor and Defense Notes

This document is a presentation and oral-defense companion. It contains pitches
of different lengths, a slide plan, the numbers to memorise, a demo script, and
a question bank with defensible answers.

The guiding principle: **be precise, separate observation from hypothesis, and
never present a planning artifact as a result.**

---

## 1. The 30-second pitch

> "We built a reproducible pipeline for segmenting galaxy structures in
> five-band FITS images. We fine-tuned a pretrained SegFormer-B0 encoder with a
> learned 5-to-3 input adapter and a custom lightweight decoder to predict four
> classes: core, bar, arms, and stars. On 2,879 audited samples split
> 2015/432/432, our best five-epoch run reached 0.587 validation macro Dice and
> 0.606 test macro Dice. Arms segment very well, but bar recall is only 0.296,
> which is the main scientific limitation. The engineering pipeline is complete
> and tested; the preprocessing research question is still open because only the
> E0 profile was trained."

---

## 2. The 2-minute pitch

> "Galaxies contain structures that matter for morphology and evolution: a
> central core, a bar, spiral arms, and foreground stars. Segmenting them
> pixel-by-pixel is a multi-class semantic segmentation problem.
>
> Our data is five-band FITS imaging from the NASA Galaxy Segmentation
> benchmark. Each image has five 2D HDUs, and each mask uses raw values 0 to 4,
> where 0 means 'no relevant data' and is treated as ignore. That gives four
> trainable classes and an ignore index of 255.
>
> We audited 2,879 matched samples and created a frozen stratified split of
> 2015 training, 432 validation, and 432 test samples. The split is stratified by
> class presence, not pixel count, because the pixel distribution is extremely
> imbalanced: arms are about 75% of training pixels, while core and star are
> each about 0.12%.
>
> The model is SegFormer-B0. We use the genuine pretrained MiT-B0 encoder, a
> learned 1x1 convolution to map five bands to the three channels the pretrained
> stem expects, and a custom MLP decoder that projects each encoder stage to 256
> channels, resizes to the 52x52 stage-1 grid, concatenates, fuses, predicts four
> logits, and upsamples to 208x208.
>
> We fine-tuned the whole model for five epochs with AdamW, class-weighted
> cross-entropy plus Dice, and selected the best checkpoint by validation macro
> Dice. The best validation score was 0.587. We then evaluated that frozen
> checkpoint once on the test set: macro Dice 0.606, macro IoU 0.462, pixel
> accuracy 0.831.
>
> The per-class picture is uneven. Arms reach Dice 0.902 and recall 0.979. Bar
> reaches Dice 0.432 but recall only 0.296; 495,055 bar pixels are predicted as
> arms. That bar-arm confusion is the dominant error. Core and star have low
> support, so their metrics are noisy.
>
> We also built a FastAPI backend and a React frontend for inference on unseen
> FITS files, plus a visualisation and error-analysis layer. The engineering is
> complete and tested. The scientific caveats are that the model is not
> converged, the evaluation is single-seed and single-split, and only the E0
> preprocessing profile was trained, so we do not yet claim that astronomy-aware
> preprocessing improves segmentation."

---

## 3. The 10-minute presentation outline

| Time | Slide | Content |
|---:|---|---|
| 0:00 | 1 | Title, authors, one-sentence goal |
| 0:30 | 2 | Why galaxy segmentation matters |
| 1:15 | 3 | Dataset: five bands, four classes, ignore label |
| 2:15 | 4 | Data audit and stratified split |
| 3:15 | 5 | Preprocessing: E0 percentile normalisation |
| 4:00 | 6 | Architecture: adapter + MiT-B0 + custom decoder |
| 5:15 | 7 | Transfer learning and fine-tuning setup |
| 6:00 | 8 | Results: validation and test metrics |
| 7:00 | 9 | Per-class analysis and confusion matrix |
| 8:00 | 10 | Error analysis: bar-arm confusion |
| 8:45 | 11 | Engineering: backend, frontend, inference |
| 9:20 | 12 | Limitations and future work |
| 10:00 | — | Questions |

### 3.1 Slide-by-slide notes

**Slide 1 — Title.** State the research question and the one-line result. Do not
start with architecture details.

**Slide 2 — Motivation.** Galaxies have structure; pixel-level labels enable
quantitative morphology. Segmentation is the right task because the output is a
map, not a single label.

**Slide 3 — Dataset.** Show one image and one mask. State the four classes and
the ignore label. Mention that raw 0 is not background.

**Slide 4 — Split.** Show 2,879 / 2015 / 432 / 432. Explain class-presence
stratification and the pixel imbalance. This is where you establish that the
evaluation is honest.

**Slide 5 — Preprocessing.** Show the percentile formula. State that E0 is the
only profile used in the reported run. Flag that E1/E2/E4 are implemented but
not yet compared.

**Slide 6 — Architecture.** Use the diagram. Say "pretrained MiT-B0 encoder,
learned 5-to-3 adapter, custom MLP decoder." Emphasise that the decoder is
custom, not the official SegFormer head.

**Slide 7 — Training.** Show the hyperparameter table. Mention class-weighted
CE+Dice, AdamW, 5 epochs, batch 2, validation macro Dice selection, no test
access.

**Slide 8 — Results.** Show validation progression and test metrics. State that
the test evaluation was performed once.

**Slide 9 — Per-class.** Show the table and confusion matrix. Lead with arms
strength and bar weakness.

**Slide 10 — Error analysis.** Explain bar-to-arms confusion with the 495,055
number. Separate observation from hypothesis.

**Slide 11 — Engineering.** Show the app and the inference pipeline. Call it a
research prototype, not a product.

**Slide 12 — Limitations.** State the five biggest caveats. End with the next
experiment: a controlled preprocessing ablation with multiple seeds.

---

## 4. Numbers to memorise

### 4.1 Data

| Number | Meaning |
|---:|---|
| 2,879 | Matched samples |
| 2,015 | Training samples |
| 432 | Validation samples |
| 432 | Test samples |
| 208 x 208 | Native spatial size |
| 5 | Input bands |
| 4 | Trainable classes |
| 255 | Ignore index |
| 42 | Seed |

### 4.2 Model

| Number | Meaning |
|---:|---|
| `[32, 64, 160, 256]` | MiT-B0 encoder hidden sizes |
| 256 | Decoder embedding dimension |
| 1024 | Fusion input channels (4 x 256) |
| 52 x 52 | Stage-1 grid for 208x208 input |
| 395,798 | Derived adapter + decoder parameters |
| 18 | Adapter parameters |

### 4.3 Training

| Number | Meaning |
|---:|---|
| 5 | Epochs |
| 2 | Batch size |
| 6e-5 | Learning rate |
| 0.01 | Weight decay |
| 1.0 | Gradient clipping |
| 1e-7 | Minimum learning rate |
| 183.25 MB | Peak GPU memory |

### 4.4 Results

| Number | Meaning |
|---:|---|
| 0.390861 | D8 validation macro Dice |
| 0.564972 | D9A validation macro Dice |
| **0.587218** | **D9.1 validation macro Dice** |
| **0.606334** | **D10 test macro Dice** |
| **0.462152** | **D10 test macro IoU** |
| **0.831347** | **D10 test pixel accuracy** |
| 0.901585 | Arms Dice |
| 0.431649 | Bar Dice |
| **0.295599** | **Bar recall** |
| **495,055** | **Bar pixels predicted as arms** |
| 3,679 | Core test support |
| 706,693 | Bar test support |
| 2,569,669 | Arms test support |
| 3,646 | Star test support |

---

## 5. Demo script

If a live demo is possible, keep it short and robust.

### 5.1 Before the demo

- Start the backend.
- Verify `/api/health` returns `status: ok`.
- Have a FITS file ready.
- Have a precomputed result ready in case inference is slow.
- Do not rely on network access for model download.

### 5.2 Demo steps

1. Open the frontend.
2. Show the Overview and Model Information pages.
3. Upload a FITS file.
4. Show validation feedback.
5. Run analysis.
6. Show the four-panel output: original, ground truth (if available), prediction,
   overlay.
7. Show the class statistics.
8. Point out the fixed class colours.
9. State clearly: "This is a research prototype; the D10 metrics are the
   authoritative evaluation, not this single image."

### 5.3 If the demo fails

Say: "The inference pipeline is implemented and tested; the live environment is
not cooperating. The D11 report contains a completed synthetic-FITS demo and the
test suite passes." Do not improvise results.

---

## 6. Question bank

### 6.1 Problem and framing

**Q1. What problem does this project solve?**
> It performs pixel-level semantic segmentation of galaxy structures in
> five-band FITS images, predicting core, bar, arms, and star, with an ignore
> label for regions that contain no relevant data.

**Q2. Why segmentation rather than classification?**
> Because the scientific question is spatial. We need to know which pixels
> belong to which structure, not just whether a galaxy has a bar. Segmentation
> produces a map that supports morphology analysis.

**Q3. Why these four classes?**
> They are the trainable classes defined by the benchmark after excluding raw
> value 0, which means "no relevant data." The benchmark defines core, bar,
> arms, and star as the meaningful structures.

**Q4. Why is raw 0 ignore instead of background?**
> The benchmark documentation defines it as "no relevant data," not as a
> semantic background class. Treating it as background would force the model to
> learn an artificial class and would let a large uninformative area dominate
> the loss.

**Q5. What is the research question?**
> To what extent does astronomy-aware preprocessing improve SegFormer-B0
> segmentation of faint galaxy structures? The honest answer so far is that the
> pipeline is built and E0 is used, but the controlled preprocessing comparison
> has not been run, so the question remains open.

### 6.2 Data

**Q6. How large is the dataset?**
> 2,879 matched image/mask samples. The frozen split is 2,015 training, 432
> validation, and 432 test.

**Q7. How did you split the data?**
> With class-presence signature stratification. Each sample gets a signature
> describing which classes appear in its mask. Groups are processed
> smallest-first and allocated with largest-remainder apportionment, using a
> deterministic SHA-256 ordering with seed 42. This keeps exact split sizes and
> considers rare class-presence patterns.

**Q8. Is the split balanced?**
> At the sample level, it considers class presence. At the pixel level, no. Arms
> are about 75% of training pixels, while core and star are each about 0.12%.
> The split summary states this limitation explicitly.

**Q9. Why 208x208?**
> That is the native size of the benchmark images. We preserve it rather than
> resizing, because SegFormer upsamples logits back to the input resolution and
> there is no shape-compatibility reason to resize. Preserving native geometry
> also avoids interpolation artifacts.

**Q10. What are the five bands?**
> The documented positional order is g, r, i, z, y. However, the FITS headers do
> not contain verified filter metadata, so the order is documented but not
> header-verified. We preserve all five bands rather than arbitrarily discarding
> two.

**Q11. Did you verify the band order?**
> No. The code records `BAND_ORDER_IS_HEADER_VERIFIED = False`. This is a
> documented limitation and a target for future work.

**Q12. How do you handle invalid pixels?**
> The loader builds a valid mask that is true only where every selected band is
> finite. The preprocessing fills invalid pixels with 0.0, and the loss and
> metrics exclude invalid pixels via the effective pixel set. So the fill value
> does not create false supervision.

**Q13. Why percentile normalisation?**
> Astronomical flux is heavy-tailed, and sky-subtracted pixels can be negative.
> A plain min-max rescale would be dominated by bright outliers. Clipping to the
> 0.5th and 99.5th percentiles and then scaling is robust, deterministic, and
> per-band.

**Q14. Did preprocessing improve the results?**
> We cannot claim that. Only the E0 percentile profile was used in the reported
> run. E1, E2, E3, and E4 are implemented, but no controlled comparison was
> trained and evaluated. This is the most important open question.

### 6.3 Model

**Q15. Why SegFormer?**
> It provides hierarchical transformer features that capture both local detail
> and longer-range structure, and its lightweight decoder is suitable for a
> small dataset and a 4 GB GPU. It is a design choice; we did not run a
> controlled architecture comparison, so we do not claim it is better than
> U-Net or DeepLabV3+ on this dataset.

**Q16. Why B0 and not a larger SegFormer?**
> B0 is the smallest variant and fits the available hardware. The custom decoder
> is lightweight, and the pretrained encoder provides most of the capacity. A
> larger variant is future work.

**Q17. Why a 5-to-3 adapter instead of discarding bands?**
> The pretrained stem expects three channels. Discarding two bands would require
> a defensible band-selection argument, which we do not have because band
> identity is not header-verified. A learned 1x1 convolution preserves all five
> bands and lets the model learn the projection. It is an engineering
> adaptation, not a claim of physical optimality.

**Q18. Is the decoder the official SegFormer decoder?**
> No. It is SegFormer-style: per-stage linear projection, resize to the stage-1
> grid, concatenation, a 1x1 fusion convolution with BatchNorm, GELU, and
> dropout, then a 1x1 classification head and bilinear upsampling. We describe it
> as custom to avoid overclaiming.

**Q19. What is MiT-B0?**
> The MiT-B0 encoder is the smallest hierarchical transformer encoder in the
> SegFormer family. It produces four stages with hidden sizes 32, 64, 160, and
> 256. We load the genuine ImageNet-pretrained `nvidia/mit-b0` checkpoint.

**Q20. How many parameters does the model have?**
> The adapter has 18 parameters. The adapter plus decoder is about 395,798
> parameters by arithmetic count. The encoder dominates the total. We do not
> report a measured total because the verification forward pass was interrupted.

**Q21. What are the output shapes?**
> Input `[B, 5, 208, 208]`, adapter `[B, 3, 208, 208]`, encoder stages
> `[B, 32, 52, 52]`, `[B, 64, 26, 26]`, `[B, 160, 13, 13]`, and
> `[B, 256, ~6, ~6]`, fused `[B, 1024, 52, 52]`, logits `[B, 4, 52, 52]`, and
> upsampled output `[B, 4, 208, 208]`.

**Q22. Why resize all stages to stage 1?**
> Stage 1 has the highest spatial resolution, so using it as the fusion grid
> preserves the finest available detail. The cost is memory, but it is
> manageable for 208x208 inputs and batch size 2.

**Q23. Why BatchNorm and Dropout?**
> BatchNorm stabilises the fused features. Dropout2d regularises by dropping
> channels rather than individual pixels, which preserves spatial coherence.

### 6.4 Training

**Q24. How did you train the model?**
> Full fine-tuning for five epochs with AdamW, learning rate 6e-5, weight decay
> 0.01, batch size 2, gradient clipping 1.0, and a ReduceLROnPlateau scheduler.
> The loss is class-weighted cross-entropy plus Dice, and the best checkpoint is
> selected by validation macro Dice.

**Q25. Why class-weighted loss?**
> The dataset is severely imbalanced. Without weighting, the model can minimise
> average loss by focusing on arms. The weights are computed from training-split
> pixel counts only, so there is no validation or test leakage.

**Q26. Why are bar and arms both weighted 0.25?**
> The inverse-frequency weights are clipped to `[0.25, 4.0]`, and both bar and
> arms hit the lower clip. This is a design choice. Whether the clipping range
> contributes to bar-arm confusion is a hypothesis, not a proven cause. A
> clipping ablation is future work.

**Q27. Why five epochs?**
> It is a pilot-scale schedule chosen for fast iteration on the available
> hardware. The validation score was still improving at epoch 5, so the model is
> not converged. Longer training is future work.

**Q28. Why batch size 2?**
> It fits comfortably on the 4 GB GPU and keeps the optimisation simple. The
> reported peak memory was only 183 MB, so a larger batch could be attempted in
> future work, but it would change the optimisation dynamics and require a new
> controlled run.

**Q29. Why AMP off?**
> To keep the run simple and reproducible and avoid mixed-precision
> complications. The model is small enough that memory is not the bottleneck.

**Q30. How did you avoid test leakage?**
> The test split was not loaded during training. D9.1 records
> `test_split_accessed: false`. Model selection used validation macro Dice only.
> D10 evaluated the frozen checkpoint once and records `tuning_performed: false`.

**Q31. What is the difference between D8, D9A, and D9.1?**
> D8 is a two-epoch unweighted pilot. D9A is a five-epoch weighted pilot that was
> interrupted and resumed, so its shuffle-generator state was not fully restored.
> D9.1 is a clean uninterrupted confirmation of the same weighted configuration.
> D9.1 is the final reported run.

**Q32. Why is D9A not the final run?**
> Because it was interrupted and resumed, and the resume did not restore the
> shuffle-generator state. D9.1 provides a cleaner reproducibility story.

### 6.5 Evaluation

**Q33. What metrics did you use?**
> Per-class Dice, IoU, precision, recall, and F1, plus macro averages and pixel
> accuracy. All are computed from a global confusion matrix with ignore and
> invalid pixels excluded.

**Q34. Why macro Dice for model selection?**
> Macro Dice gives each class equal weight, so a model cannot win by being good
> only on the dominant arms class. It is a better selection metric than pixel
> accuracy for imbalanced segmentation.

**Q35. Why not just report pixel accuracy?**
> Pixel accuracy is dominated by arms. A model that predicts arms everywhere
> would score highly while failing on core, bar, and star. Per-class and macro
> metrics expose that failure.

**Q36. What is the effective pixel set?**
> Pixels where the valid mask is true and the target is not 255. Invalid image
> pixels and ignored label pixels never contribute to the loss or the metrics.

**Q37. What is the absent-class policy?**
> `exclude`. Classes with zero ground-truth support are excluded from the macro
> average, and their undefined per-class metrics are reported as null. This
> avoids rewarding or penalising a split where a rare class happens to be
> absent.

**Q38. What are the main results?**
> Validation macro Dice 0.587. Test macro Dice 0.606, macro IoU 0.462, pixel
> accuracy 0.831. Arms Dice 0.902, bar Dice 0.432, core Dice 0.513, star Dice
> 0.579.

**Q39. Why is bar recall so low?**
> The dominant error is bar predicted as arms: 495,055 pixels, about 70% of bar
> support. Possible causes are genuine bar-arm boundary ambiguity, annotation
> ambiguity, class imbalance, and the equal clipped weights for bar and arms.
> These are hypotheses; we did not run a causal ablation.

**Q40. Why is star precision low?**
> Star recall is high at 0.857, but precision is 0.438, with 4,018 false
> positives. Compact bright sources and arm/background regions can resemble
> stars. Star support is also very low, so the metric is noisy.

**Q41. Is 0.606 test macro Dice good?**
> It is a reasonable pilot result, not a strong final result. Arms are strong,
> but bar recall is poor and the model is not converged. The number should be
> read together with the per-class breakdown and the limitations.

**Q42. Is the test result higher than validation?**
> Yes, 0.606 versus 0.587, a small positive difference of about 3.26% relative.
> That is plausible split variance. It is not proof of generalisation, because
> the test set comes from the same benchmark distribution and was evaluated with
> a single checkpoint.

**Q43. Did you use the test set more than once?**
> The official test evaluation was performed once by D10. D11 computed
> descriptive per-sample predictions on the frozen test split for visualisation
> and error analysis, but it did not tune the model or change the checkpoint.
> Those descriptive metrics are not the official D10 metrics.

**Q44. Do you have confidence intervals?**
> No. The evaluation is single-seed and single-split. Multi-seed runs and
> bootstrap intervals are future work.

### 6.6 Engineering and application

**Q45. What are the main engineering contributions?**
> A deterministic audited data pipeline, a validated PyTorch dataset and
> DataLoader, a modular E0-E4 preprocessing system, the SegFormer-B0
> implementation with adapter and custom decoder, an ignore-aware training
> engine with checkpointing, count-based metrics, an inference CLI, a
> visualisation module, a FastAPI backend, a React frontend, and a 30-module
> test suite.

**Q46. What does the application do?**
> The FastAPI backend validates an uploaded FITS file, runs inference with the
> frozen D9.1 checkpoint, writes visualisations and statistics, and exposes the
> result to the React frontend. It is a demonstration interface, not a
> production service.

**Q47. Is the system production-ready?**
> No. It is a research prototype. It lacks multi-seed validation, external
> validation, calibration, uncertainty estimation, authentication, rate
> limiting, and a job queue. The model is not converged and bar recall is low.

**Q48. How is the app tested?**
> There are backend tests and a documented smoke test. The D11 report records
> 450 tests passing with 2 skipped for the full suite. The frontend is built but
> not formally usability-tested.

**Q49. What is the inference demo?**
> D11 created a synthetic five-band FITS file to demonstrate the inference
> pipeline end-to-end. It is not a real galaxy and is not part of the splits. It
> proves the pipeline runs on an unseen file; it does not prove scientific
> accuracy.

**Q50. What are the empty files?**
> `src/evaluation/evaluate.py` and `src/inference/api.py` are empty, and
> `src/training/train.py` is a placeholder that raises an error by design. The
> real evaluation and training entry points are experiment scripts. We flag
> these gaps rather than hiding them.

### 6.7 Artifacts and honesty

**Q51. What are D13.3 and D13.4?**
> They are planning and analysis artifacts from an optimisation attempt. Their
> comparison JSON files contain expected or hypothetical values, and the D13.4
> selection document explicitly states that the experiments were not launched
> because no GPU was available. They are not results and must not be presented
> as such.

**Q52. What is `final_b0_20261202`?**
> An intended five-epoch final run that stopped after three epochs. It has no
> `summary.json`. It is incomplete and must not be reported as the final model.

**Q53. What is the final model, then?**
> The D9.1 checkpoint, evaluated once by D10. That is the only complete,
> validated final result in the repository.

**Q54. What did you learn?**
> That building a reproducible pipeline is as important as the model, that class
> imbalance and bar-arm ambiguity dominate the error, that honest artifact
> management matters, and that a short single-seed run is a starting point, not
> a conclusion.

### 6.8 Difficult or skeptical questions

**Q55. "Isn't 0.6 Dice mediocre?"**
> It is a pilot result, and we present it as such. Arms are strong at 0.902, but
> bar recall is 0.296 and the model trained for only five epochs. The value of
> the work is the complete, reproducible pipeline and the honest diagnosis of
> the failure mode, not a claim of state-of-the-art performance.

**Q56. "Why should we believe your numbers?"**
> Every number is traceable to an artifact: D9.1 `summary.json` for validation,
> D10 `test_metrics.json` for test, and D11 `error_analysis_table.json` for the
> error analysis. D12 verified the D10 metrics by SHA256. We also flag the
> incomplete and hypothetical artifacts instead of hiding them.

**Q57. "Why didn't you compare with U-Net?"**
> That is a valid criticism. We chose SegFormer for its hierarchical transformer
> design and lightweight decoder, but we did not run a controlled architecture
> comparison, so we do not claim it is better. A U-Net and DeepLabV3+ comparison
> is future work.

**Q58. "Why didn't you tune the preprocessing?"**
> The preprocessing profiles are implemented, but the reported run uses only E0.
> A controlled E0-versus-E1/E2/E4 ablation is the top priority for future work.
> We deliberately do not claim a preprocessing benefit that we did not measure.

**Q59. "Why is the decoder custom?"**
> To keep it small, transparent, and easy to adapt to four classes and a
> five-band input. The tradeoff is that the model is not directly comparable to
> published SegFormer benchmark numbers. An ablation against the official decode
> head is future work.

**Q60. "What is the novelty?"**
> The novelty is engineering and application: a reproducible five-band FITS
> pipeline with a learned 5-to-3 adapter, honest evaluation, and a complete
> inference and visualisation stack. The scientific novelty is limited; we do
> not claim a new architecture or a new loss.

**Q61. "Can it work on real telescope data?"**
> The inference pipeline accepts real five-band FITS files and was demonstrated
> on a synthetic file. We have not validated it on an external real dataset, so
> generalisation is unproven.

**Q62. "What would you do with more compute?"**
> First, a controlled preprocessing ablation with multiple seeds. Second, longer
> training with early stopping. Third, a class-weight and boundary-loss study for
> bar-arm confusion. Fourth, an external validation set.

**Q63. "What is the biggest weakness?"**
> Bar segmentation. The model finds arms very well but misses about 70% of bar
> pixels, mostly predicting them as arms. That is the main scientific limitation.

**Q64. "What is the biggest strength?"**
> The pipeline is complete, deterministic, audited, and honest. The data path,
> model, training, metrics, inference, and application are all implemented and
> tested, and the report clearly separates real results from planning artifacts.

---

## 7. Phrases to use and avoid

### 7.1 Use

- "The reported final run is D9.1."
- "The test evaluation was performed once by D10."
- "The decoder is SegFormer-style, not the official decode head."
- "The band order is documented but not header-verified."
- "The model is not converged after five epochs."
- "Bar recall is the dominant failure."
- "This is a hypothesis, not a proven cause."
- "D13.3 and D13.4 were not launched."
- "The incomplete final run is not the final model."
- "The engineering is complete; the scientific question remains open."

### 7.2 Avoid

- "SegFormer beats U-Net."
- "Preprocessing improved our results."
- "The model is production-ready."
- "We achieved state-of-the-art."
- "The final model is `final_b0_20261202`."
- "D13.4 selected the best model."
- "The test set confirms generalisation."
- "The model is fully trained."
- "The decoder is the official SegFormer decoder."
- "The bands are verified g, r, i, z, y."

---

## 8. Whiteboard explanation

If asked to explain the architecture at a whiteboard, draw this:

```text
[5, 208, 208]
      |
  1x1 Conv 5->3
      |
   MiT-B0
   /  |  |  \
 32  64 160 256
  |   |   |   |
  L   L   L   L      (Linear -> 256)
  \   |   |  /
   resize to 52x52
      |
  concat 1024
      |
  1x1 Conv -> 256
  BN -> GELU -> Dropout
      |
  1x1 Conv -> 4
      |
  upsample -> [4, 208, 208]
```

Then say: "The encoder is pretrained; the adapter and decoder are trained from
scratch; the loss ignores label 255 and invalid pixels; the best checkpoint is
selected by validation macro Dice."

---

## 9. Final checklist before the defense

- [ ] I can state the final run is D9.1.
- [ ] I can quote 0.587 validation and 0.606 test macro Dice.
- [ ] I can explain why bar recall is 0.296.
- [ ] I can explain why raw 0 is ignore.
- [ ] I can explain the 5-to-3 adapter.
- [ ] I can explain why the decoder is custom.
- [ ] I can explain why only E0 was used.
- [ ] I can explain the single-seed limitation.
- [ ] I can explain why D13.3/D13.4 are not results.
- [ ] I can explain why `final_b0_20261202` is incomplete.
- [ ] I can explain the test-once protocol.
- [ ] I can explain the engineering contributions.
- [ ] I can state what I would do next.
- [ ] I have the diagrams open and the numbers memorised.
- [ ] I have a backup plan if the live demo fails.

---

## 10. Closing statement

> "This project delivers a complete, reproducible five-band galaxy segmentation
> pipeline with a pretrained SegFormer-B0 encoder, a learned input adapter, a
> custom decoder, honest evaluation, and a working inference application. The
> best verified run reaches 0.587 validation and 0.606 test macro Dice, with
> strong arm segmentation but weak bar recall. The main scientific limitation is
> that the model is not converged and the preprocessing question is not yet
> answered. The next step is a controlled preprocessing ablation with multiple
> seeds, longer training, and a focused study of bar-arm confusion."

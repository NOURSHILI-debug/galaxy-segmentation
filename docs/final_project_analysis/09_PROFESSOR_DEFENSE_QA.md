# Professor Defense Q&A

Each answer provides a full technical response, a short oral version, and a likely follow-up.

## 1. Why semantic segmentation instead of classification?

**Technical:** The answer needs each pixel's morphological label. Classification would lose galaxy structure location, while segmentation provides a mask and boundary map.

**Short:** We need location and morphology, not only a galaxy-level label.

**Follow-up:** Why not instance segmentation?

## 2. Why four classes?

**Technical:** Raw mask values 1-4 correspond to Core, Bar, Arms, and Stars; raw 0 is ignore policy. The benchmark annotation and project mapping support this four-class output.

**Short:** The four trainable structures are encoded directly in the mask.

**Follow-up:** Is raw zero background?

## 3. Why 208 x 208 instead of 256 x 256?

**Technical:** The audited native FITS/mask shape is 208 x 208, and baseline code explicitly preserves native geometry rather than resizing or patching.

**Short:** We avoided interpolation and preserved native resolution.

**Follow-up:** Could resizing improve performance?

## 4. Why is there a 5->3 adapter?

**Technical:** The dataset has five documented bands and `nvidia/mit-b0` expects three channels. The 1x1 convolution preserves every band and learns a linear channel projection.

**Short:** It keeps all bands while satisfying the pretrained stem.

**Follow-up:** Is the projection scientifically optimal?

## 5. Why SegFormer rather than U-Net?

**Technical:** SegFormer has hierarchical Transformer features and global context with a lightweight decoder. U-Net was not implemented or evaluated, so this is a design rationale, not an empirical winner.

**Short:** SegFormer-B0 gives hierarchical global context and fits our GPU, but U-Net remains a future comparison.

**Follow-up:** Did SegFormer empirically beat U-Net?

## 6. What is MiT-B0?

**Technical:** Mix Transformer B0 is the pretrained hierarchical encoder with stage hidden sizes [32,64,160,256]. It uses overlapping patch embeddings and efficient attention.

**Short:** It is the small pretrained SegFormer encoder.

**Follow-up:** How is it different from the classification checkpoint?

## 7. What is the role of the decoder?

**Technical:** The decoder projects, resizes, concatenates, and fuses four stage features before a four-class 1x1 head and bilinear upsampling.

**Short:** It combines multiscale features and creates pixel logits.

**Follow-up:** Is this the official SegFormer decoder?

## 8. What exact tensor shapes are used?

**Technical:** `[B,5,208,208]` enters the adapter; `[B,3,208,208]` enters the encoder; logits become `[B,4,208,208]`, and argmax gives `[B,208,208]`.

**Short:** Five bands become three channels, then four prediction maps.

**Follow-up:** What shapes are synthetic stage outputs?

## 9. Why transfer learning?

**Technical:** Pretrained MiT-B0 provides learned visual representations and reduces training from scratch. The encoder was genuinely loaded and fine-tuned.

**Short:** Transfer learning reuses ImageNet visual features.

**Follow-up:** Can astronomy features transfer?

## 10. What is fine-tuning?

**Technical:** Encoder parameters remain trainable and receive backpropagation updates, unlike a frozen feature-extraction baseline.

**Short:** We update both encoder and segmentation head.

**Follow-up:** Did you freeze the encoder in any run?

## 11. How does Dice work?

**Technical:** Dice is `2TP/(2TP+FP+FN)`. It rewards overlap and can be averaged over present classes.

**Short:** It measures overlap; one minus Dice is the soft region loss.

**Follow-up:** Why combine Dice with cross-entropy?

## 12. Why combine CE and Dice?

**Technical:** CE supervises every effective pixel and Dice optimizes region overlap. Their combination balances local classification and spatial shape.

**Short:** CE handles pixels; Dice handles region quality.

**Follow-up:** Can CE/Dice conflict?

## 13. What is class imbalance?

**Technical:** Arms dominate approximately 75% of matched trainable pixels, while Core and Stars are around 0.1% each.

**Short:** The model sees overwhelmingly more Arms pixels.

**Follow-up:** What is the test distribution?

## 14. Why is Bar recall low?

**Technical:** D10 Bar recall is 0.2956 and 495,055 GT Bar pixels were predicted as Arms. Morphological similarity, annotation ambiguity, class weighting, and sample support may contribute.

**Short:** The model misses about 70% of Bar recall and frequently confuses it with Arms.

**Follow-up:** Did weighting solve it?

## 15. Why can pixel accuracy be high?

**Technical:** Pixel accuracy averages every pixel and is dominated by the large Arms class.

**Short:** Most pixels are Arms, so correctly predicting Arms drives accuracy.

**Follow-up:** Which metric is primary?

## 16. What is the difference between Dice and IoU?

**Technical:** Dice has `2TP` in numerator and denominator; IoU has one TP. Dice weights overlap differently and is more lenient.

**Short:** Both compare overlap, but Dice = `2TP/(2TP+FP+FN)` and IoU = `TP/(TP+FP+FN)`.

**Follow-up:** Can Dice and IoU have the same ranking?

## 17. How do you handle ignore pixels?

**Technical:** Raw 0 becomes 255 and is excluded by effective-valid-mask logic from CE, Dice, metrics, and confusion matrices. Invalid image pixels are also excluded.

**Short:** Ignore pixels contribute neither loss nor metric evidence.

**Follow-up:** Are predictions inside ignore regions false positives?

## 18. How do you prevent data leakage?

**Technical:** Split by original sample ID before augmentation, never share paths, and tune with validation only. D10 was one frozen test pass.

**Short:** Galaxy IDs are separated and test is not used for tuning.

**Follow-up:** Did D11 re-use test labels for example selection?

## 19. Did D11 predictions alter D10 metrics?

**Technical:** No. D11 stated that D10 global metrics were unchanged and generated descriptive per-sample predictions for visualization.

**Short:** D10 remains the frozen official aggregate; D11 did not rerun or tune it.

**Follow-up:** Are D11 per-sample metrics official D10 metrics?

## 20. How do you know the model generalizes?

**Technical:** It performed on frozen 432-image validation and test splits. However, generalization to a new telescope, annotation team, or galaxy population is not established.

**Short:** It generalizes within this frozen benchmark split only, not outside it yet.

**Follow-up:** What external test would you add?

## 21. Why use a validation set?

**Technical:** Validation is used for checkpoint selection and hyperparameter decisions without exposing test labels.

**Short:** It is the model-selection set.

**Follow-up:** Why not cross-validation?

## 22. What does the confusion matrix reveal?

**Technical:** Rows are ground truth and columns are predictions. It shows 495,055 GT Bar pixels as predicted Arms and 50,528 GT Arms as predicted Bar.

**Short:** Bar and Arms are the dominant confusion pair.

**Follow-up:** Which direction is scientifically worse?

## 23. Why not use a larger model?

**Technical:** A larger SegFormer is more memory-intensive and the available GPU is 4 GB. B0 is a defensible baseline with the verified pipeline.

**Short:** B0 fits the GPU and isolates optimization on a stable baseline.

**Follow-up:** What memory trade-off would you accept?

## 24. Did D13 improve the baseline?

**Technical:** No measured full candidate evidence proves improvement. Loss and augmentation implementations exist, but full comparisons and multi-seed runs are absent.

**Short:** Not yet; D13 is infrastructure, not a proven optimization result.

**Follow-up:** Which loss would you run first?

## 25. What is your actual contribution?

**Technical:** The data contract, preprocessing and mask handling, 5->3 adapter integration, training engine, ignore-aware losses/metrics, reproducibility, inference, and visual error analysis are original project engineering.

**Short:** My contribution is the complete reproducible system around the pretrained SegFormer, especially data adaptation and evaluation.

**Follow-up:** Which part depends on third-party components?

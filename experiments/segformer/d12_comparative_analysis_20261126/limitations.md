# D12 Limitations and Threats to Validity

## Experimental design
- **Single seed / single frozen split:** All reported D8/D9/D10 runs use seed 42 and one D4 frozen 70/15/15 split (2015/432/432). No multi-seed or cross-validation; results may vary across seeds/splits.
- **Short pilot runs:** D8 (2 epochs), D9A/D9.1 (5 epochs) are controlled pilots, not exhaustively tuned long runs.
- **No hyperparameter search:** LR/WD/batch/scheduler/loss weights were not systematically tuned; reported gains are from the specific controlled comparison.

## D9A reproducibility
- **Interrupted/resumed run:** D9A was interrupted by server restart after epoch 3 and resumed from checkpoint. DataLoader shuffle-generator state was not restored; resumed epochs 4–5 are not bitwise-identical to an uninterrupted run. D9.1 provides cleaner confirmation.

## Data and labels
- **Class imbalance:** Galaxy arms dominate effective pixels; core/star have very low test support (3,679/3,646 effective pixels), making their metrics noisy.
- **Bar/arms ambiguity:** Major confusion GT bar→arms (495,055 px) drives low bar recall (0.296). Annotation ambiguity and morphological overlap may contribute; causal attribution is not established.
- **Band identity not header-verified:** 5-band input uses documented positional order g,r,i,z,y; FITS headers lack FILTER/EXTNAME/BUNIT.

## Evaluation and claims
- **Validation vs test:** D10 test slightly higher than D9.1 val macro Dice (+0.0191); this is plausible split variance, not proof of generalization.
- **No probability calibration:** Softmax outputs/proportions are not calibrated probabilities.
- **No external unseen real FITS demo:** D11.4 demonstrated pipeline on synthetic 5-band FITS; no real out-of-dataset FITS evaluation performed.
- **Not production-ready:** Research prototype; no clinical/safety/operational validation, no broad astronomical generalization claim.

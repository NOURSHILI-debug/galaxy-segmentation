# Computer Vision and Segmentation Fundamentals

## Astronomical image representation

Each source image has five FITS bands. The data contract represents it as a float tensor `[C,H,W]`, with C=5 and native 208 x 208 spatial dimensions. The documented positional order is g,r,i,z,y, but local FITS headers do not verify those identities. A pixel is one location, and each band provides a spectral/intensity measurement.

The mask is `[H,W]` with integer labels: 0-3 trainable classes and 255 ignored/unlabeled pixels. The raw mapping is separate: raw 1-4 become training IDs 0-3.

## Preprocessing

The active baseline is E0 percentile normalization. For each band, finite pixels are clipped/scaled with 0.5th and 99.5th percentile limits. Invalid image pixels are identified as non-finite and output zero with a separate Boolean validity mask. Normalization is per image, per band, and never derived from validation/test data.

The invariant is image-mask alignment:

- Masks are decoded once.
- Geometry is not resized in baseline training.
- Geometric augmentation applies the same transformation to image, mask, and validity mask.
- Mask operations use categorical/nearest semantics so no new label values are created.

## Semantic segmentation

A segmentation model receives `[B,5,208,208]` and predicts `[B,4,208,208]`. The argmax over the class dimension gives a four-label prediction map.

The task differs from:

| Task | Output | Why not selected alone |
|---|---|---|
| Classification | One galaxy label | No spatial structures |
| Detection | Boxes | Misses boundary morphology |
| Instance segmentation | Per-object masks | Structures are region classes, not repeated instances |
| Semantic segmentation | Per-pixel class | Preserves morphology and boundaries |

## Neural-network context

CNNs extract local visual features using convolutions. Vision Transformers split images into patches and use self-attention to capture global context. SegFormer combines a hierarchical Mix Transformer encoder with lightweight MLPs.

MiT-B0 stages produce [32,64,160,256] channel feature maps at approximately 1/4, 1/8, 1/16, and 1/32 spatial resolution for a 256 input. The project implementation explicitly reads four encoder `hidden_states`, linearly projects each stage to 256 channels, resizes stages to the first-stage grid, concatenates, fuses with 1x1 convolution, and predicts four logits at 208 x 208.

## Transfer learning and fine-tuning

Transfer learning begins from a genuine `nvidia/mit-b0` ImageNet-1K encoder. Fine-tuning allows encoder parameters to receive gradients, so domain-specific astronomical features can update pretrained representations. The five-band adapter and four-class head are newly trained.

Transfer learning trade-off:

- **Benefit:** useful low-level visual representations with fewer astronomy examples.
- **Cost:** encoder updates increase memory and optimization complexity.
- **Risk:** ImageNet statistics and structures may bias the astronomical representation.

## Loss and optimization

Cross-Entropy is the multiclass pixel classification term. Dice loss rewards overlap and can emphasize region quality. Their combination is:

`total = CE_weight * CE + Dice_weight * Dice`

AdamW decouples weight decay from gradients. Gradient clipping with norm 1.0 limits unstable updates. ReduceLROnPlateau reduces the learning rate on validation macro-Dice stagnation.

The backpropagation loop is:

1. Load a five-channel batch.
2. Adapt to three channels.
3. Encode and decode logits.
4. Mask ignore/invalid pixels.
5. Backpropagate combined loss.
6. Clip gradients and update parameters.
7. Evaluate on validation data.
8. Save the best validation macro-Dice checkpoint.

## Overfitting and generalization

A model may memorize galaxy identities or split-specific patterns. Frozen sample-level splits preserve generalization testing. Validation is used for checkpoint selection. Test is held out for one independent estimate. Current evidence is from one seed and three splits; it does not establish external or multi-site generalization.

## Pixel accuracy caveat

Pixel accuracy is:

`correct effective pixels / effective pixels`

It can remain high because Arms dominate. Macro Dice averages present classes equally, exposing weak minority-structure performance. IoU penalizes false positives and false negatives relative to union. Per-class recall asks what fraction of ground-truth pixels was recovered.

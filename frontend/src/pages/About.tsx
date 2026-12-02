export default function About() {
  return (
    <div className="space-y-6">
      <div><h1 className="text-3xl font-bold">About Project</h1><p className="text-slate-400 mt-1">Galaxy Structure Segmentation Using a Fine-Tuned SegFormer Architecture</p></div>
      <div className="glass rounded-2xl p-6 space-y-4 text-sm text-slate-300 leading-6">
        <section><h2 className="text-lg font-semibold text-white mb-2">Scientific Motivation</h2><p>This project investigates whether astronomy-aware preprocessing and controlled training improve SegFormer-B0 segmentation of faint galaxy structures in five-band astronomical imaging. The platform exposes the real D9.1 inference pipeline for interactive analysis.</p></section>
        <section><h2 className="text-lg font-semibold text-white mb-2">Segmentation Objective</h2><p>Pixel-wise semantic segmentation into four classes: Galaxy center/core, Galaxy bar, Galaxy arms, and Star. Ignore label 255 and invalid pixels are excluded from effective-pixel metrics.</p></section>
        <section><h2 className="text-lg font-semibold text-white mb-2">Data & Methodology</h2><p>Frozen D4 70/15/15 splits (seed 42, 2015/432/432). SegFormer-B0 (MiT-B0 pretrained) with FiveToThreeConvAdapter (5→3, 1×1 conv). E0 preprocessing, CE+Dice loss, training-only class weights in D9/D9.1, AdamW lr 6e-5, batch 2, 208×208 native. D10 performed one-time independent official test evaluation; D11 added visualization and inference; D12 provided comparative analysis.</p></section>
        <section><h2 className="text-lg font-semibold text-white mb-2">Key Results (Official D10)</h2><p>Macro Dice 60.63%, Macro IoU 46.22%, Pixel Accuracy 83.13% on 432 frozen test samples. Per-class Dice: Core 51.27%, Bar 43.16%, Arms 90.16%, Star 57.94%. These are historical frozen-test results, not metrics for newly uploaded images unless ground truth is explicitly supplied and evaluated.</p></section>
        <section><h2 className="text-lg font-semibold text-white mb-2">Limitations & Future Work</h2><p>Limitations include single seed/split, D9A resume nondeterminism, low core/star support, bar-arm confusion, no probability calibration, and no real external unseen FITS evaluation. Future work: multi-seed/CV, bar-focused improvements, calibration, real external FITS evaluation, and broader generalization studies.</p></section>
      </div>
    </div>
  )
}

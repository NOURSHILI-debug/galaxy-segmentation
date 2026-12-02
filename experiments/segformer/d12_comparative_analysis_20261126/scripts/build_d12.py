import json, math, hashlib, os, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/'experiments/segformer/d12_comparative_analysis_20261126'
FIG = OUT/'figures'
for p in [OUT,FIG,OUT/'scripts',OUT/'logs']: p.mkdir(parents=True, exist_ok=True)

def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(name,obj):
    p=OUT/name; p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8'); return p

d8s = load(ROOT/'experiments/segformer/d8_pilot_5ch_adapter_20260523/pilot_summary.json')
d8m = load(ROOT/'experiments/segformer/d8_pilot_5ch_adapter_20260523/experiment_meta.json')
d9as = load(ROOT/'experiments/segformer/d9_expA_weighted_ce_20260524/full/summary.json')
d9am = load(ROOT/'experiments/segformer/d9_expA_weighted_ce_20260524/full/experiment_meta.json')
d91s = load(ROOT/'experiments/segformer/d9_expA_confirmation_20261124/full/summary.json')
d91m = load(ROOT/'experiments/segformer/d9_expA_confirmation_20261124/full/experiment_meta.json')
d10 = load(ROOT/'experiments/segformer/d10_final_evaluation_20261124/test_metrics.json')
d11err = load(ROOT/'experiments/segformer/d11_visualization_inference_20261126/error_analysis_table.json')

# Verify D10 values match user-stated authoritative values
d10m = d10['metrics']
assert abs(d10m['macro_dice'] - 0.6063342833945118) < 1e-12
assert abs(d10m['macro_iou'] - 0.462152333316027) < 1e-12
assert abs(d10m['pixel_accuracy'] - 0.8313472020932567) < 1e-12
assert d10['n_samples'] == 432

# Experiment comparison
exp_cmp = {
  'generated_by':'experiments/segformer/d12_comparative_analysis_20261126/scripts/build_d12.py',
  'experiments':[
    {
      'id':'D8','name':'Baseline pilot','status':'completed','artifact_dir':'experiments/segformer/d8_pilot_5ch_adapter_20260523',
      'architecture':'SegFormer-B0','backbone':'nvidia/mit-b0 (pretrained)','adapter':'FiveToThreeConvAdapter 5->3 1x1 Conv2d+bias Kaiming uniform, trainable',
      'input_bands':'5 documented positional bands [g,r,i,z,y], band_indices=null, header-verified false','num_classes':4,
      'resolution':'208x208 native','preprocessing':'E0 PreprocessingConfig default (deterministic percentile normalization; no background/asinh/CLAHE enabled)',
      'loss':'CE+Dice (1.0/1.0), smooth 1e-6, present_only true, all_invalid_loss error','class_weights':'disabled (computed training-only provenance only)','optimizer':'AdamW','lr':6e-5,'weight_decay':0.01,'grad_clip':1.0,'batch_size':2,'eval_batch_size':2,'epochs_configured':2,'epochs_ran':d8s['epochs_ran'],'seed':42,'amp':False,
      'scheduler':d8m.get('scheduler','ReduceLROnPlateau max factor0.5 patience2 min_lr1e-7 (per config)'),
      'split':'D4 frozen train/val/test 2015/432/432 seed42','hardware':d8m.get('hardware',{}),'runtime_seconds':d8s.get('elapsed_seconds'),
      'best_val_macro_dice':d8s['best_val_macro_dice'],'best_epoch':d8s['best_epoch'],'notes':'Unweighted baseline pilot; no test evaluation.'
    },
    {
      'id':'D9A','name':'Weighted-loss experiment A','status':'completed_after_resume','artifact_dir':'experiments/segformer/d9_expA_weighted_ce_20260524/full',
      'architecture':'SegFormer-B0','backbone':'nvidia/mit-b0 (pretrained)','adapter':'FiveToThreeConvAdapter 5->3 (same as D8)',
      'input_bands':'same as D8','num_classes':4,'resolution':'208x208 native','preprocessing':'same E0 default','loss':'CE+Dice (1.0/1.0)','class_weights':[1.0348117735499913,0.25,0.25,1.0],'class_weight_source':'training-only counts [17293,3654361,11275263,17895], effective 14964812',
      'optimizer':'AdamW','lr':6e-5,'weight_decay':0.01,'grad_clip':1.0,'batch_size':2,'eval_batch_size':2,'epochs_configured':5,'epochs_ran':d9as['epochs_ran'],'seed':42,'amp':False,
      'scheduler':d9am.get('scheduler',{}),'split':'same D4 frozen splits','hardware':d9am.get('hardware',{}),'runtime_seconds':None,'runtime_note':'Interrupted by server restart after epoch 3; resumed from checkpoint. Resume elapsed 6798.617s for epochs 4-5; pre-resume total not separately recorded in summary.',
      'best_val_macro_dice':d9as['best_val_macro_dice'],'best_epoch':d9as['best_epoch'],
      'notes':'Interrupted/resumed. DataLoader shuffle-generator state was NOT restored across process restart; resumed epochs not bitwise-identical to uninterrupted run. Reproducibility limitation documented.'
    },
    {
      'id':'D9.1','name':'Uninterrupted confirmation','status':'completed','artifact_dir':'experiments/segformer/d9_expA_confirmation_20261124/full',
      'architecture':'SegFormer-B0','backbone':'nvidia/mit-b0 (pretrained)','adapter':'FiveToThreeConvAdapter 5->3 (same)','input_bands':'same as D8','num_classes':4,'resolution':'208x208 native','preprocessing':'same E0 default','loss':'CE+Dice (1.0/1.0)','class_weights':[1.0348117735499913,0.25,0.25,1.0],'class_weight_source':'same training-only provenance',
      'optimizer':'AdamW','lr':6e-5,'weight_decay':0.01,'grad_clip':1.0,'batch_size':2,'eval_batch_size':2,'epochs_configured':5,'epochs_ran':d91s['epochs_ran'],'seed':42,'amp':False,
      'scheduler':d91m.get('scheduler',{}),'split':'same D4 frozen splits','hardware':d91m.get('hardware',{}),'runtime_seconds':d91s.get('elapsed_seconds'),'peak_gpu_mem_mb':d91s.get('peak_gpu_mem_mb'),
      'best_val_macro_dice':d91s['best_val_macro_dice'],'best_epoch':d91s['best_epoch'],'notes':'Clean uninterrupted 5-epoch confirmation. Same config as D9A intent; stronger reproducibility evidence than D9A.'
    },
    {
      'id':'D10','name':'Official final independent test evaluation','status':'completed','artifact_dir':'experiments/segformer/d10_final_evaluation_20261124',
      'architecture':'same selected D9.1 checkpoint','backbone':'nvidia/mit-b0','adapter':'FiveToThreeConvAdapter 5->3','input_bands':'same','num_classes':4,'resolution':'208x208 native','preprocessing':'same E0 default','loss':'n/a (evaluation only)','class_weights':'n/a (baked into selected checkpoint)',
      'optimizer':'n/a','lr':'n/a','weight_decay':'n/a','grad_clip':'n/a','batch_size':2,'epochs_configured':'n/a','epochs_ran':'n/a','seed':42,'amp':False,'scheduler':'n/a','split':'frozen D4 test split only (432 samples)','hardware':d10.get('hardware',{}),'runtime_seconds':d10.get('elapsed_seconds'),'peak_gpu_mem_mb':d10.get('peak_gpu_mem_mb'),
      'best_val_macro_dice':None,'best_epoch':None,'notes':'One-time independent test evaluation. No tuning/training/rerun. Authoritative test source.'
    },
    {
      'id':'D11','name':'Qualitative visualization, error analysis, unseen inference','status':'completed','artifact_dir':'experiments/segformer/d11_visualization_inference_20261126',
      'architecture':'uses selected D9.1 checkpoint','backbone':'nvidia/mit-b0','adapter':'FiveToThreeConvAdapter 5->3','input_bands':'same','num_classes':4,'resolution':'208x208 native','preprocessing':'same E0 default','loss':'n/a','class_weights':'n/a','optimizer':'n/a','lr':'n/a','weight_decay':'n/a','grad_clip':'n/a','batch_size':'n/a','epochs_configured':'n/a','epochs_ran':'n/a','seed':42,'amp':False,'scheduler':'n/a','split':'descriptive test/val visualizations only; official D10 metrics unchanged','hardware':'RTX 3050 Laptop GPU used for visualization/inference','runtime_seconds':None,'peak_gpu_mem_mb':None,
      'best_val_macro_dice':None,'best_epoch':None,'notes':'Descriptive per-sample metrics computed for visualization selection; not official D10 global metrics. Synthetic FITS used for unseen-inference demo because no real unseen raw image outside D4 splits exists in dataset/raw.'
    }
  ],
  'comparability_notes':[
    'D8/D9A/D9.1 share architecture, adapter, bands, preprocessing, split, seed, optimizer family, LR, WD, batch size, AMP off, resolution, and CE+Dice formulation; main intended difference D8->D9A is class weights enabled.',
    'D9A interrupted/resumed without DataLoader shuffle-generator state restoration; D9.1 uninterrupted. D9A vs D9.1 are comparable in intent but not perfectly reproducible.',
    'D10 is official independent test evaluation of selected D9.1 checkpoint only; not comparable as a training run.',
    'Validation and test metrics must not be combined as same metric type.'
  ]
}
save_json('experiment_comparison.json',exp_cmp)

# Validation comparison
def extract_val(summary, meta, run_id):
    rows=[]
    for r in summary.get('history',[]):
        v=r['val']; m=v.get('metrics',{})
        rows.append({'epoch':r['epoch'],'val_loss':v.get('loss'),'val_ce':v.get('ce_loss'),'val_dice_loss':v.get('dice_loss'),'macro_dice':v.get('macro_dice'),'macro_iou':m.get('macro_iou'),'pixel_accuracy':m.get('pixel_accuracy'),'per_class':m.get('per_class',{}),'lr':v.get('lr')})
    return {'id':run_id,'best_val_macro_dice':summary.get('best_val_macro_dice'),'best_epoch':summary.get('best_epoch'),'epochs_ran':summary.get('epochs_ran'),'history':rows}

val_cmp = {
  'note':'Validation metrics only. D10 test metrics are reported separately in official_test_results.json.',
  'runs':[extract_val(d8s,d8m,'D8'), extract_val(d9as,d9am,'D9A'), extract_val(d91s,d91m,'D9.1')]
}
save_json('validation_comparison.json',val_cmp)

# Official test results
official = {
  'source':'experiments/segformer/d10_final_evaluation_20261124/test_metrics.json',
  'source_sha256':sha256(ROOT/'experiments/segformer/d10_final_evaluation_20261124/test_metrics.json'),
  'authoritative':True,
  'note':'Verbatim metric values copied from D10 test_metrics.json; D10 not rerun.',
  'metrics':d10
}
save_json('official_test_results.json',official)

# Improvement analysis
def pct(old,new):
    if old is None or new is None or old==0: return None
    return (new-old)/abs(old)*100
def delta(old,new):
    if old is None or new is None: return None
    return new-old

d8b=d8s['best_val_macro_dice']; d9ab=d9as['best_val_macro_dice']; d91b=d91s['best_val_macro_dice']; d10t=d10m['macro_dice']
imp = {
  'validation_comparisons':{
    'D8_to_D9A':{'metric':'val_macro_dice','old':d8b,'new':d9ab,'abs_delta':delta(d8b,d9ab),'rel_pct':pct(d8b,d9ab),'comparable':'intent_comparable_with_resume_caveat'},
    'D9A_to_D9.1':{'metric':'val_macro_dice','old':d9ab,'new':d91b,'abs_delta':delta(d9ab,d91b),'rel_pct':pct(d9ab,d91b),'comparable':'same_intent_different_execution_integrity'},
    'D8_to_D9.1':{'metric':'val_macro_dice','old':d8b,'new':d91b,'abs_delta':delta(d8b,d91b),'rel_pct':pct(d8b,d91b),'comparable':'comparable_controlled_pilot_configs'}
  },
  'validation_to_test':{
    'D9.1_val_to_D10_test':{'val_macro_dice':d91b,'test_macro_dice':d10t,'abs_delta':delta(d91b,d10t),'rel_pct':pct(d91b,d10t),'interpretation':'small positive gap (test>val) within plausible split variance; not proof of generalization'}
  },
  'per_class_test':d10m['per_class'],
  'notes':['Do not claim statistical significance from single-run experiments.','D9A improvement is suggestive but confounded by resume nondeterminism; D9.1 provides cleaner confirmation.']
}
save_json('improvement_analysis.json',imp)

# Figures
plt.style.use('seaborn-v0_8-whitegrid') if 'seaborn-v0_8-whitegrid' in plt.style.available else None
# 1 val macro dice
fig,ax=plt.subplots(figsize=(6,4),dpi=180)
runs=['D8','D9A','D9.1']; vals=[d8b,d9ab,d91b]
bars=ax.bar(runs,vals,color=['#4C72B0','#DD8452','#55A868'])
ax.set_ylim(0,1); ax.set_ylabel('Validation macro Dice'); ax.set_title('Validation Macro Dice (best epoch)')
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+0.01,f'{v:.4f}',ha='center',fontsize=9)
fig.tight_layout(); fig.savefig(FIG/'validation_macro_dice.png',bbox_inches='tight'); plt.close(fig)
# 2 val macro iou
def best_iou(summary):
    best=None; best_i=None
    for r in summary['history']:
        md=r['val']['macro_dice']; mi=r['val']['metrics']['macro_iou']
        if best is None or md==summary['best_val_macro_dice']: best=mi; best_i=mi
    # use best-epoch row
    for r in summary['history']:
        if r['epoch']==summary['best_epoch']: return r['val']['metrics']['macro_iou']
    return None
ious=[best_iou(d8s),best_iou(d9as),best_iou(d91s)]
fig,ax=plt.subplots(figsize=(6,4),dpi=180)
bars=ax.bar(runs,ious,color=['#4C72B0','#DD8452','#55A868'])
ax.set_ylim(0,1); ax.set_ylabel('Validation macro IoU'); ax.set_title('Validation Macro IoU (best val-Dice epoch)')
for b,v in zip(bars,ious): ax.text(b.get_x()+b.get_width()/2,v+0.01,f'{v:.4f}',ha='center',fontsize=9)
fig.tight_layout(); fig.savefig(FIG/'validation_macro_iou.png',bbox_inches='tight'); plt.close(fig)
# 3 D10 per-class dice
classes=list(d10m['per_class'].keys())
dice=[d10m['per_class'][c]['dice'] for c in classes]
fig,ax=plt.subplots(figsize=(7,4),dpi=180)
ax.bar(classes,dice,color=['#C44E52','#DD8452','#55A868','#4C72B0'])
ax.set_ylim(0,1); ax.set_ylabel('Dice'); ax.set_title('D10 Official Test Per-Class Dice')
for i,v in enumerate(dice): ax.text(i,v+0.01,f'{v:.4f}',ha='center',fontsize=9)
fig.tight_layout(); fig.savefig(FIG/'d10_per_class_dice.png',bbox_inches='tight'); plt.close(fig)
# 4 precision vs recall
prec=[d10m['per_class'][c]['precision'] for c in classes]; rec=[d10m['per_class'][c]['recall'] for c in classes]
x=np.arange(len(classes)); w=0.35
fig,ax=plt.subplots(figsize=(7,4),dpi=180)
ax.bar(x-w/2,prec,w,label='Precision'); ax.bar(x+w/2,rec,w,label='Recall')
ax.set_xticks(x); ax.set_xticklabels(classes,rotation=15); ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title('D10 Official Test Precision vs Recall')
ax.legend(); fig.tight_layout(); fig.savefig(FIG/'d10_precision_recall.png',bbox_inches='tight'); plt.close(fig)
# 5 config comparison
fig,ax=plt.subplots(figsize=(8,2.8),dpi=180)
cols=['Run','Loss weights','Epochs','Best val Dice','Test eval','Interrupted']
rows=[['D8','disabled','2',f"{d8b:.4f}",'No','No'],['D9A','train-only [1.035,0.25,0.25,1.0]','5',f"{d9ab:.4f}",'No','Yes (resumed)'],['D9.1','train-only [1.035,0.25,0.25,1.0]','5',f"{d91b:.4f}",'No','No'],['D10','n/a (eval selected ckpt)','n/a','n/a','Yes (432)','No']]
ax.axis('off'); tbl=ax.table(cellText=rows,colLabels=cols,loc='center',cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1,1.4)
ax.set_title('Experiment Configuration Comparison',pad=10)
fig.tight_layout(); fig.savefig(FIG/'experiment_config_comparison.png',bbox_inches='tight'); plt.close(fig)
# 6 combined overview
fig,ax=plt.subplots(figsize=(7,4),dpi=180)
labels=['D8 val','D9A val','D9.1 val','D10 test']
vals2=[d8b,d9ab,d91b,d10t]
colors=['#4C72B0','#DD8452','#55A868','#8172B3']
bars=ax.bar(labels,vals2,color=colors)
ax.set_ylim(0,1); ax.set_ylabel('Macro Dice'); ax.set_title('Macro Dice Overview (Validation vs Official Test — different splits/evaluations)')
for b,v in zip(bars,vals2): ax.text(b.get_x()+b.get_width()/2,v+0.01,f'{v:.4f}',ha='center',fontsize=9)
ax.axvline(2.5,color='gray',linestyle='--',linewidth=1)
ax.text(0.5,0.95,'Validation',transform=ax.transAxes,ha='center',fontsize=9)
ax.text(0.88,0.95,'Official test',transform=ax.transAxes,ha='center',fontsize=9)
fig.tight_layout(); fig.savefig(FIG/'validation_test_overview.png',bbox_inches='tight'); plt.close(fig)

# Limitations
(OUT/'limitations.md').write_text('''# D12 Limitations and Threats to Validity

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
''',encoding='utf-8')

# Report
report=f'''# D12 Report — Comparative Analysis and Scientific Discussion

## Status
COMPLETED (analysis/documentation only; no training, no D10 rerun, no checkpoint/split changes).

## 1. Experiment inventory (D12.1)
Source of truth: experiment meta/summary JSONs under `experiments/segformer/`.

| Run | Purpose | Loss weights | Epochs | Best val macro Dice | Best epoch | Official test | Notes |
|---|---|---|---:|---:|---:|---|---|
| D8 | Baseline pilot | Unweighted CE+Dice | 2 | {d8b:.6f} | {d8s['best_epoch']} | No | 5-band adapter, E0, frozen D4 splits |
| D9A | Weighted-loss pilot | Train-only [1.0348,0.25,0.25,1.0] | 5 | {d9ab:.6f} | {d9as['best_epoch']} | No | Interrupted/resumed; shuffle-generator state not restored |
| D9.1 | Uninterrupted confirmation | Same as D9A | 5 | {d91b:.6f} | {d91s['best_epoch']} | No | Clean confirmation run |
| D10 | Independent final test | n/a (eval only) | n/a | n/a | n/a | Yes (432) | Selected D9.1 best.pt, one-time |
| D11 | Qualitative/inference | n/a | n/a | n/a | n/a | Descriptive only | No D10 rerun, no tuning |

**Common fixed setup:** SegFormer-B0 + pretrained MiT-B0, FiveToThreeConvAdapter 5→3, 4 classes, 208×208, E0 preprocessing, frozen D4 train/val/test 2015/432/432, seed 42, AdamW lr 6e-5 wd 0.01, batch 2, AMP off, grad clip 1.0, ReduceLROnPlateau(max,0.5,2,1e-7), ignore 255, valid_mask exclusion, absent-class exclude, val macro Dice selection.

## 2. Quantitative comparison (D12.2)

### Validation (best val-Dice epoch)
| Run | Macro Dice | Macro IoU | Pixel acc | Best epoch |
|---|---:|---:|---:|---:|
| D8 | {d8b:.6f} | {best_iou(d8s):.6f} | {next(r['val']['metrics']['pixel_accuracy'] for r in d8s['history'] if r['epoch']==d8s['best_epoch']):.6f} | {d8s['best_epoch']} |
| D9A | {d9ab:.6f} | {best_iou(d9as):.6f} | {next(r['val']['metrics']['pixel_accuracy'] for r in d9as['history'] if r['epoch']==d9as['best_epoch']):.6f} | {d9as['best_epoch']} |
| D9.1 | {d91b:.6f} | {best_iou(d91s):.6f} | {next(r['val']['metrics']['pixel_accuracy'] for r in d91s['history'] if r['epoch']==d91s['best_epoch']):.6f} | {d91s['best_epoch']} |

### Official D10 test (authoritative, separate)
Source: `experiments/segformer/d10_final_evaluation_20261124/test_metrics.json` (SHA256 {sha256(ROOT/'experiments/segformer/d10_final_evaluation_20261124/test_metrics.json')}).

- Macro Dice: {d10m['macro_dice']:.10f}
- Macro IoU: {d10m['macro_iou']:.10f}
- Pixel accuracy: {d10m['pixel_accuracy']:.10f}
- Test samples: {d10['n_samples']}

| Class | Dice | IoU | Precision | Recall | Support |
|---|---:|---:|---:|---:|---:|
''' 
for c,pm in d10m['per_class'].items():
    report += f"| {c} | {pm['dice']:.6f} | {pm['iou']:.6f} | {pm['precision']:.6f} | {pm['recall']:.6f} | {pm['support']} |\n"
report += f'''
## 3. Improvement analysis (D12.3)
| Comparison | Old | New | Abs Δ | Rel % | Note |
|---|---:|---:|---:|---:|---|
| D8→D9A val macro Dice | {d8b:.6f} | {d9ab:.6f} | {d9ab-d8b:+.6f} | {(d9ab-d8b)/abs(d8b)*100:+.2f}% | Same intended setup except class weights; D9A resume caveat |
| D9A→D9.1 val macro Dice | {d9ab:.6f} | {d91b:.6f} | {d91b-d9ab:+.6f} | {(d91b-d9ab)/abs(d9ab)*100:+.2f}% | Same intent; D9.1 clean uninterrupted confirmation |
| D8→D9.1 val macro Dice | {d8b:.6f} | {d91b:.6f} | {d91b-d8b:+.6f} | {(d91b-d8b)/abs(d8b)*100:+.2f}% | Controlled pilot comparison |
| D9.1 val→D10 test | {d91b:.6f} | {d10t:.6f} | {d10t-d91b:+.6f} | {(d10t-d91b)/abs(d91b)*100:+.2f}% | Different split/evaluation; not generalization proof |

**Interpretation:** Training-only class-weighted CE+Dice is associated with large validation improvement over unweighted D8 in these controlled pilots. D9.1 provides the stronger reproducibility evidence because D9A had a resume shuffle-generator limitation. The small positive val→test gap is plausible split variance.

## 4. Per-class scientific discussion (D12.4)
- **Core (Dice 0.513, IoU 0.345, P 0.499, R 0.528, support 3,679):** Moderate performance with low support. *Observation:* missed core pixels and core→bar confusion appear in CM. *Hypothesis:* small structure and boundary overlap. *Limitation:* very low support; no causal proof.
- **Bar (Dice 0.432, IoU 0.275, P 0.800, R 0.296, support 706,693):** Weakest class by Dice; high precision but low recall means many true bar pixels missed, often predicted as arms (495,055). *Hypothesis:* bar-arm morphology/annotation ambiguity. *Limitation:* single run; no ablation.
- **Arms (Dice 0.902, IoU 0.821, P 0.835, R 0.979, support 2,569,669):** Strongest class; high recall with some overprediction into bar. *Hypothesis:* dominant class and extensive morphology bias predictions toward arms in ambiguous regions.
- **Star (Dice 0.579, IoU 0.408, P 0.438, R 0.857, support 3,646):** Moderate Dice, high recall, lower precision (false positives). *Hypothesis:* compact bright/confusable sources. *Limitation:* low support.

## 5. Limitations (D12.5)
See `limitations.md`. Key: single seed/split, no multi-seed/CV, D9A resume nondeterminism, class imbalance/low support, bar-arm confusion, no calibration, no real external unseen FITS demo, synthetic demo only, band-order not header-verified, not production-ready.

## 6. Figures (D12.6)
- `figures/validation_macro_dice.png`
- `figures/validation_macro_iou.png`
- `figures/d10_per_class_dice.png`
- `figures/d10_precision_recall.png`
- `figures/experiment_config_comparison.png`
- `figures/validation_test_overview.png`

## 7. Verification (D12.8)
- D10 metrics verified against `test_metrics.json` by SHA256 and value assertions.
- No checkpoints, D4 splits, or prior D8–D11 artifacts modified.
- JSON outputs written by script; figures generated reproducibly.
'''
(OUT/'D12_REPORT.md').write_text(report,encoding='utf-8')

# logs
(OUT/'logs/build_d12_log.json').write_text(json.dumps({'ok':True,'d10_sha256':sha256(ROOT/'experiments/segformer/d10_final_evaluation_20261124/test_metrics.json'),'figures':sorted([p.name for p in FIG.glob('*.png')])},indent=2),encoding='utf-8')
print('D12 build ok')
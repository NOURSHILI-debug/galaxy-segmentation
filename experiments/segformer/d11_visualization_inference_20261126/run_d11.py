import json, os, sys, time, math, random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.dataloader import build_dataloader
from src.data.segmentation_dataset import GalaxySegmentationDataset
from src.preprocessing.pipeline import PreprocessingConfig
from src.training.checkpoint import load_checkpoint
from src.training.engine import build_model_from_config
from src.evaluation.metrics import SegmentationMetrics
from src.visualization.galaxy_viz import plot_four_panel, save_class_legend, colorize_mask, make_display_image
from src.data.mask_decoder import IGNORE_INDEX, NUM_CLASSES, TRAINING_ID_TO_CLASS_NAME

CKPT = ROOT/'experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt'
OUT = ROOT/'experiments/segformer/d11_visualization_inference_20261126'
VIZ = OUT/'visualizations'
CLS = [TRAINING_ID_TO_CLASS_NAME[i] for i in range(NUM_CLASSES)]

def load_model(device):
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    cfg = ck['config']
    model = build_model_from_config(cfg)
    load_checkpoint(CKPT, model=model, map_location=device, strict=True)
    model.to(device).eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model, ck

@torch.no_grad()
def predict_batch(model, batch, device):
    x = batch['image'].to(device)
    vm = batch.get('valid_mask')
    vm = vm.to(device) if vm is not None else None
    logits = model(x)
    if isinstance(logits, dict): logits = logits['logits']
    pred = logits.argmax(dim=1).cpu()
    return pred

def per_sample_metrics(pred, target, valid_mask, class_names):
    m = SegmentationMetrics({'num_classes':NUM_CLASSES,'ignore_index':IGNORE_INDEX,'absent_class_policy':'exclude','class_names':class_names})
    m.update(pred.unsqueeze(0), target.unsqueeze(0), valid_mask.unsqueeze(0) if valid_mask is not None else None, from_logits=False)
    return m.compute()

def collect_split(model, split, device, preproc, max_samples=None):
    ds = GalaxySegmentationDataset(split, repo_root=ROOT, preprocessing_config=preproc, band_indices=None)
    rows = []
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    for i in range(n):
        item = ds[i]
        batch = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v] for k,v in item.items()}
        pred = predict_batch(model, batch, device)[0]
        gt = item['mask']
        vm = item.get('valid_mask')
        met = per_sample_metrics(pred, gt, vm, CLS)
        rows.append({'index':i,'sample_id':item['sample_id'],'split':split,'image_path':item['image_path'],'mask_path':item['mask_path'],
                     'pred':pred,'gt':gt,'valid_mask':vm,'image':item['image'],
                     'macro_dice':met['macro_dice'],'per_class':met['per_class'],'confusion_matrix':met['confusion_matrix']})
    return rows

def save_selection(rows, out_path):
    slim=[]
    for r in rows:
        slim.append({k:r[k] for k in ['sample_id','split','image_path','mask_path','macro_dice','selection_reason']})
        slim[-1]['per_class_dice']={k:v['dice'] for k,v in r['per_class'].items()}
    out_path.write_text(json.dumps(slim, indent=2), encoding='utf-8')

def pick_examples(test_rows, val_rows):
    # deterministic selection
    def by_dice(rows):
        return sorted(rows, key=lambda r: (-(r['macro_dice'] or -1), r['sample_id']))
    test_sorted = by_dice(test_rows)
    selected = []
    used=set()
    def add(r, reason):
        if r['sample_id'] in used: return False
        rr=dict(r); rr['selection_reason']=reason; selected.append(rr); used.add(r['sample_id']); return True
    # strong/moderate/difficult
    for r in test_sorted[:2]: add(r,'strong_prediction_high_sample_macro_dice')
    mid = [r for r in test_sorted if r['macro_dice'] is not None]
    for r in mid[len(mid)//2:len(mid)//2+2]: add(r,'moderate_prediction_mid_sample_macro_dice')
    for r in reversed(test_sorted[-4:]): add(r,'difficult_prediction_low_sample_macro_dice')
    # class-specific: use per-class dice/recall proxies from confusion info
    def class_dice(r, idx):
        return r['per_class'][CLS[idx]]['dice']
    def class_recall(r, idx):
        return r['per_class'][CLS[idx]]['recall']
    # confusing core: core present but low core dice
    core_cand=[r for r in test_rows if r['per_class'][CLS[0]]['support']>0 and class_dice(r,0) is not None]
    core_cand.sort(key=lambda r: (class_dice(r,0), -r['per_class'][CLS[0]]['support']))
    for r in core_cand[:2]: add(r,'confusing_galaxy_core_low_core_dice')
    # difficult bar
    bar_cand=[r for r in test_rows if r['per_class'][CLS[1]]['support']>0 and class_dice(r,1) is not None]
    bar_cand.sort(key=lambda r: (class_dice(r,1), -r['per_class'][CLS[1]]['support']))
    for r in bar_cand[:2]: add(r,'difficult_galaxy_bar_low_bar_dice')
    # overlapping/poorly separated arms: arms present but low arms dice or confusion with bar
    arms_cand=[r for r in test_rows if r['per_class'][CLS[2]]['support']>0 and class_dice(r,2) is not None]
    arms_cand.sort(key=lambda r: (class_dice(r,2), -r['per_class'][CLS[2]]['support']))
    for r in arms_cand[:2]: add(r,'difficult_galaxy_arms_low_arms_dice')
    # star FP/missed: star support small; find missed (low recall) and false positives
    star_present=[r for r in test_rows if r['per_class'][CLS[3]]['support']>0 and class_recall(r,3) is not None]
    star_present.sort(key=lambda r: (class_recall(r,3), -r['per_class'][CLS[3]]['support']))
    for r in star_present[:1]: add(r,'missed_or_difficult_star_low_star_recall')
    star_fp=[r for r in test_rows if r['per_class'][CLS[3]]['fp']>0]
    star_fp.sort(key=lambda r: (-r['per_class'][CLS[3]]['fp'], r['sample_id']))
    for r in star_fp[:1]: add(r,'star_false_positive_high_star_fp')
    # add a couple val examples
    val_sorted=by_dice(val_rows)
    for r in val_sorted[:1]: add(r,'validation_strong_example')
    for r in val_sorted[len(val_sorted)//2:len(val_sorted)//2+1]: add(r,'validation_moderate_example')
    for r in reversed(val_sorted[-1:]): add(r,'validation_difficult_example')
    return selected

def plot_selected(selected, out_dir):
    for r in selected:
        sub='test_examples' if r['split']=='test' else 'validation_examples'
        name=f"{r['split']}_{r['sample_id']}_{r['selection_reason'][:40].replace(' ','_')}.png"
        plot_four_panel(image_5ch=r['image'], gt_mask=r['gt'], pred_mask=r['pred'], valid_mask=r.get('valid_mask'), sample_id=r['sample_id'],
                        title_extra=f"{r['split']} | macroDice={r['macro_dice']:.3f} | {r['selection_reason']}", save_path=out_dir/sub/name)

def make_error_charts(test_metrics_path, out_dir):
    d=json.loads(test_metrics_path.read_text(encoding='utf-8'))
    m=d['metrics']
    classes=list(m['per_class'].keys())
    dice=[m['per_class'][c]['dice'] for c in classes]
    iou=[m['per_class'][c]['iou'] for c in classes]
    prec=[m['per_class'][c]['precision'] for c in classes]
    rec=[m['per_class'][c]['recall'] for c in classes]
    x=np.arange(len(classes))
    fig,ax=plt.subplots(figsize=(8,4),dpi=180)
    ax.bar(x-0.2,dice,0.35,label='Dice')
    ax.bar(x+0.2,iou,0.35,label='IoU')
    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=15)
    ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title('D10 Test Per-Class Dice/IoU (official global metrics)')
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir/'per_class_dice_iou.png',bbox_inches='tight'); plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4),dpi=180)
    ax.bar(x-0.2,prec,0.35,label='Precision')
    ax.bar(x+0.2,rec,0.35,label='Recall')
    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=15)
    ax.set_ylim(0,1); ax.set_ylabel('Score'); ax.set_title('D10 Test Per-Class Precision/Recall (official global metrics)')
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir/'per_class_precision_recall.png',bbox_inches='tight'); plt.close(fig)

    cm=np.array(m['confusion_matrix'])
    fig,ax=plt.subplots(figsize=(6,5),dpi=180)
    im=ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=20); ax.set_yticklabels(classes)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Ground truth'); ax.set_title('D10 Global Confusion Matrix (official)')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j,i,f'{cm[i,j]}',ha='center',va='center',fontsize=8,color='black')
    fig.colorbar(im,ax=ax,shrink=0.8); fig.tight_layout(); fig.savefig(out_dir/'confusion_matrix.png',bbox_inches='tight'); plt.close(fig)

def sample_grid(selected, out_dir):
    n=min(len(selected),12)
    cols=4; rows=math.ceil(n/cols)
    fig,axes=plt.subplots(rows,cols,figsize=(4*cols,4*rows),dpi=150)
    axes=np.array(axes).reshape(rows,cols)
    for ax in axes.ravel(): ax.axis('off')
    for i,r in enumerate(selected[:n]):
        ax=axes.ravel()[i]
        disp = make_display_image(r['image'], r.get('valid_mask'))
        overlay = np.array(disp).copy()
        pred_rgb = colorize_mask(r['pred'], r.get('valid_mask'))
        vm=r.get('valid_mask')
        vm=np.ones(r['pred'].shape,dtype=bool) if vm is None else vm.numpy().astype(bool)
        show=vm & (r['pred'].numpy()!=IGNORE_INDEX)
        overlay[show] = (0.55*overlay[show] + 0.45*pred_rgb[show]).astype(np.uint8)
        ax.imshow(overlay)
        ax.set_title(f"{r['split']}:{r['sample_id']}\n{r['macro_dice']:.3f}",fontsize=7)
    fig.suptitle('D11 Selected Qualitative Examples (overlay)',fontsize=12)
    fig.tight_layout(); fig.savefig(out_dir/'sample_grid.png',bbox_inches='tight',facecolor='white'); plt.close(fig)

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    preproc = PreprocessingConfig()
    save_class_legend(VIZ/'class_legend.png')
    model, ck = load_model(device)
    print('model loaded')

    # Collect descriptive per-sample metrics (not official D10 global metrics)
    test_rows = collect_split(model, 'test', device, preproc)
    val_rows = collect_split(model, 'val', device, preproc)
    print('collected', len(test_rows), len(val_rows))

    selected = pick_examples(test_rows, val_rows)
    plot_selected(selected, VIZ)
    save_selection(selected, OUT/'selected_samples_manifest.json')
    sample_grid(selected, VIZ)

    make_error_charts(ROOT/'experiments/segformer/d10_final_evaluation_20261124/test_metrics.json', VIZ)

    # Save descriptive per-sample test metrics (clearly labeled)
    desc = [{'sample_id':r['sample_id'],'split':r['split'],'macro_dice':r['macro_dice'],
             'per_class_dice':{k:v['dice'] for k,v in r['per_class'].items()},
             'per_class_iou':{k:v['iou'] for k,v in r['per_class'].items()},
             'per_class_precision':{k:v['precision'] for k,v in r['per_class'].items()},
             'per_class_recall':{k:v['recall'] for k,v in r['per_class'].items()},
             'confusion_matrix':r['confusion_matrix']} for r in test_rows]
    (OUT/'descriptive_test_per_sample_metrics.json').write_text(json.dumps({'note':'Descriptive per-sample metrics computed for D11 visualization selection. Official D10 metrics remain global CM-based in test_metrics.json.','rows':desc}, indent=2), encoding='utf-8')

    # error analysis table
    cm=json.loads((ROOT/'experiments/segformer/d10_final_evaluation_20261124/test_metrics.json').read_text())['metrics']['confusion_matrix']
    err_table=[
        {'observed_problem':'Bar low recall / missed bar regions','relevant_class':'Galaxy bar (1)','evidence':f'D10 bar recall 0.296, FN={cm[1][0]+cm[1][2]+cm[1][3]} of support 706693; 495055 bar pixels predicted as arms','possible_explanation':'Bar-arm boundary ambiguity and elongated morphology; class weighting improved Dice over D8 but bar remains hard','limitation':'Single checkpoint/seed; qualitative examples are descriptive'},
        {'observed_problem':'Bar confusion with arms','relevant_class':'Galaxy bar (1), Galaxy arms (2)','evidence':'GT bar->pred arms = 495055; GT arms->pred bar = 50528','possible_explanation':'Overlapping/adjacent structures and annotation ambiguity in transition regions','limitation':'No causal attribution without controlled ablation'},
        {'observed_problem':'Core missed/confused with bar','relevant_class':'Galaxy center/core (0)','evidence':f'GT core->pred bar = {cm[0][1]}, recall 0.528, support only 3679 test pixels','possible_explanation':'Small core extent and proximity to bar; low support makes metrics noisy','limitation':'Very low test support; do not overinterpret'},
        {'observed_problem':'Star false positives/missed','relevant_class':'Star (3)','evidence':f'GT star->pred non-star FN={cm[3][0]+cm[3][1]+cm[3][2]}, FP={cm[0][3]+cm[1][3]+cm[2][3]}, precision 0.438 recall 0.857 support 3646','possible_explanation':'Compact bright sources can resemble star class; arms/background can create FP star pixels','limitation':'Low support; precision still limited'},
        {'observed_problem':'Arms boundary/overprediction into bar','relevant_class':'Galaxy arms (2)','evidence':'Arms Dice 0.902 but GT bar->arms large (495055); arms precision 0.835','possible_explanation':'Arms are dominant class and visually extensive; model favors arm predictions near ambiguous bar regions','limitation':'Imbalance and annotation overlap may contribute'},
    ]
    (OUT/'error_analysis_table.json').write_text(json.dumps(err_table, indent=2), encoding='utf-8')
    print('done', len(selected))

if __name__=='__main__':
    main()
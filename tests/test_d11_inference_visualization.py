import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from astropy.io import fits
from src.data.mask_decoder import IGNORE_INDEX, NUM_CLASSES
from src.visualization.galaxy_viz import colorize_mask, make_display_image, plot_four_panel, save_class_legend, IGNORE_COLOR
from src.inference.predict import predict_fits, load_inference_model


def make_synth_fits(path, bands=5, h=32, w=32, with_nan=False):
    rng = np.random.default_rng(0)
    arr = rng.normal(0, 0.1, (bands, h, w)).astype(np.float32)
    if with_nan:
        arr[0, 0, 0] = np.nan
    hdus = [fits.PrimaryHDU(arr[0])] + [fits.ImageHDU(arr[i]) for i in range(1, bands)]
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


class TinyModel(torch.nn.Module):
    def __init__(self, in_ch=5, n=4):
        super().__init__()
        self.in_channels = in_ch
        self.input_adapter = torch.nn.Conv2d(in_ch, 3, 1)
        self.net = torch.nn.Conv2d(3, n, 1)
    def forward(self, x):
        return self.net(self.input_adapter(x))


def save_tiny_ckpt(path):
    model = TinyModel()
    ckpt = {
        'format_version':1,
        'model_state': model.state_dict(),
        'optimizer_state': None,
        'scheduler_state': None,
        'epoch': 1,
        'best_val_macro_dice': 0.5,
        'config': {
            'model': {'name':'segformer_b0','encoder_checkpoint':'nvidia/mit-b0','pretrained':False,'num_classes':4,'ignore_index':255,'input_strategy':'five_channel_adapter','band_indices':None,'adapter_spec':{'type':'FiveToThreeConvAdapter','in_channels':5,'out_channels':3,'kernel_size':1,'bias':True,'init':'kaiming_uniform_weight_uniform_bias','trainable':True}},
            'loss': {'num_classes':4,'ignore_index':255},
            'metrics': {'num_classes':4,'ignore_index':255,'absent_class_policy':'exclude','class_names':['Galaxy center or core','Galaxy bar','Galaxy arms','Star']},
        },
        'metadata': {},
    }
    torch.save(ckpt, path)
    return path


class TestD11Visualization(unittest.TestCase):
    def test_four_panel_and_legend(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            img = torch.randn(5,32,32)
            gt = torch.zeros(32,32,dtype=torch.long); gt[:8,:]=1; gt[0,0]=255
            pred = torch.zeros(32,32,dtype=torch.long); pred[:,8:]=2
            vm = torch.ones(32,32,dtype=torch.bool); vm[1,1]=False
            out = td/'p.png'
            plot_four_panel(image_5ch=img, gt_mask=gt, pred_mask=pred, valid_mask=vm, sample_id='s1', save_path=out)
            self.assertTrue(out.exists())
            leg = td/'legend.png'; save_class_legend(leg); self.assertTrue(leg.exists())
            cm = colorize_mask(pred, vm)
            self.assertEqual(cm.shape, (32,32,3))
            self.assertTrue((cm[1,1]==IGNORE_COLOR).all())


class TestD11Inference(unittest.TestCase):
    def test_predict_fits_no_gt(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            fits_path = make_synth_fits(td/'in.fits', bands=5, h=32, w=32, with_nan=True)
            ckpt_path = save_tiny_ckpt(td/'ckpt.pt')
            # load_inference_model expects build_model_from_config; our tiny ckpt config uses five_channel_adapter and build_model_from_config will build SegFormer - heavy.
            # Instead test predict_fits by monkeypatching load_inference_model? simpler: test components and CLI validation separately.
            # We'll test predict_fits with a real small model by patching.
            from src.inference import predict as pred_mod
            orig = pred_mod.load_inference_model
            def fake_loader(cp, device='auto'):
                m = TinyModel().to('cpu').eval()
                ck = torch.load(cp, map_location='cpu', weights_only=False)
                return m, ck, torch.device('cpu')
            pred_mod.load_inference_model = fake_loader
            try:
                meta = predict_fits(fits_path, ckpt_path, td/'out', device='cpu')
            finally:
                pred_mod.load_inference_model = orig
            self.assertEqual(meta['n_bands'], 5)
            self.assertTrue(Path(meta['outputs']['prediction_npy']).exists())
            self.assertTrue(Path(meta['outputs']['metadata_json']).exists())
            pred = np.load(meta['outputs']['prediction_npy'])
            self.assertEqual(pred.shape, (32,32))
            uniq = set(np.unique(pred).tolist())
            self.assertTrue(uniq.issubset({0,1,2,3,255}))
            self.assertIn('class_proportions_note', meta)

    def test_invalid_band_count(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            fits_path = make_synth_fits(td/'bad.fits', bands=3, h=32, w=32)
            ckpt_path = save_tiny_ckpt(td/'ckpt.pt')
            from src.inference import predict as pred_mod
            orig = pred_mod.load_inference_model
            pred_mod.load_inference_model = lambda cp, device='auto': (TinyModel().eval(), torch.load(cp,map_location='cpu',weights_only=False), torch.device('cpu'))
            try:
                with self.assertRaises(Exception):
                    predict_fits(fits_path, ckpt_path, td/'out', device='cpu')
            finally:
                pred_mod.load_inference_model = orig

    def test_cli_missing_file(self):
        cmd = [sys.executable, '-m', 'src.inference.predict', '--input','nope.fits','--checkpoint','nope.pt','--output-dir','out']
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == '__main__':
    unittest.main()
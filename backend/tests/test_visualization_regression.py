import io, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualization.galaxy_viz import colorize_mask, overlay_prediction, make_display_image, CLASS_COLORS, IGNORE_COLOR
from src.data.mask_decoder import IGNORE_INDEX


def test_colorize_mask_preserves_spatial_layout_and_ids():
    mask = np.full((8, 8), IGNORE_INDEX, dtype=np.int64)
    mask[0:2, 0:2] = 0  # core
    mask[0:2, 4:6] = 1  # bar
    mask[4:6, 0:4] = 2  # arms
    mask[6, 6] = 3      # star
    rgb = colorize_mask(mask)
    assert rgb.shape == (8, 8, 3)
    assert np.array_equal(rgb[0, 0], CLASS_COLORS[0])
    assert np.array_equal(rgb[0, 4], CLASS_COLORS[1])
    assert np.array_equal(rgb[4, 1], CLASS_COLORS[2])
    assert np.array_equal(rgb[6, 6], CLASS_COLORS[3])
    assert np.array_equal(rgb[7, 7], IGNORE_COLOR)
    # ensure no transpose/stripe artifact: a whole row region stays same class
    assert np.all(rgb[4, 0:4] == CLASS_COLORS[2])


def test_png_roundtrip_preserves_class_colors():
    mask = np.zeros((4, 4), dtype=np.int64)
    mask[0, 0] = 0; mask[0, 1] = 1; mask[0, 2] = 2; mask[0, 3] = 3
    rgb = colorize_mask(mask)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode='RGB').save(buf, format='PNG')
    buf.seek(0)
    decoded = np.array(Image.open(buf).convert('RGB'))
    assert decoded.shape == (4, 4, 3)
    assert np.array_equal(decoded[0, 0], CLASS_COLORS[0])
    assert np.array_equal(decoded[0, 1], CLASS_COLORS[1])
    assert np.array_equal(decoded[0, 2], CLASS_COLORS[2])
    assert np.array_equal(decoded[0, 3], CLASS_COLORS[3])


def test_overlay_alignment_and_dimensions():
    img = np.zeros((5, 3), dtype=np.float32)
    img[1, 1] = 1.0
    disp = make_display_image(img[np.newaxis, ...], np.ones((5,3), dtype=bool))
    mask = np.full((5, 3), IGNORE_INDEX, dtype=np.int64)
    mask[2, 1] = 2
    ov = overlay_prediction(disp, mask, np.ones((5,3), dtype=bool), alpha=1.0)
    assert ov.shape == disp.shape == (5, 3, 3)
    assert np.array_equal(ov[2, 1], CLASS_COLORS[2])  # full alpha on class pixel
    # non-class pixel remains display
    assert np.array_equal(ov[0, 0], disp[0, 0])


def test_prediction_npy_roundtrip_shape_dtype_values(tmp_path):
    pred = np.array([[0,1,2],[3,255,0]], dtype=np.int64)
    p = tmp_path / 'prediction.npy'
    np.save(p, pred)
    loaded = np.load(p)
    assert loaded.shape == (2,3)
    assert loaded.dtype == np.int64
    assert np.array_equal(loaded, pred)
    assert set(np.unique(loaded)).issubset({0,1,2,3,255})
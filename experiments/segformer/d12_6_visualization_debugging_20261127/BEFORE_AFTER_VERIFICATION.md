# Before / After Verification

## Before (bug)
- Backend artifact (`dbe5ea2c1b12/outputs/1-49908/prediction.npy`): correct, shape (208,208), int64, unique [0,1,2,3,255].
- Backend `predicted_mask.png`: correct (208,208,3), 5 unique colors, no stripes.
- Frontend parser simulation (old logic, i8 read as Int32Array): first 20 = `[2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0,2,0]`, evens all 0, odds class values — explains vertical stripes.

## After (fix)
- Fixed parser simulation (Node, same NPY): shape [208,208], length 43264, counts `{0:10,1:465,2:42343,3:211,255:235}`, first 20 `[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]`.
- Frontend production build: success (`npm run build`).
- Backend pytest: 13 passed.
- Full suite: 461 passed, 2 skipped, 57 subtests passed.

## Visual alignment checks
- Predicted mask uses row-major HxW indexing (`i = y*width+x`, RGBA `i*4`) matching NumPy row-major layout.
- Overlay draws original display image then blends class color by same pixel index; opacity and class visibility toggles preserved.
- Categorical mask rendering uses nearest-neighbor/pixelated display.

## Not captured
- Automated browser screenshots not captured in this environment; no browser claim made.

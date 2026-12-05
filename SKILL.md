---
name: visual-defect-inspection
description: Set up an industrial visual inspection check that learns from good parts only and flags anything abnormal (broken, missing, contaminated, wrong colour or never-seen defects) on product images, then measures escape rate and false-reject rate the way a production line needs. Use for pharma blisters, packaging, PCBs, bottles, labels, castings or any "find the bad ones" image task, especially when few or no defect examples exist.
---

# Visual defect inspection (learn from good parts)

Build an anomaly-detection inspector that is trained only on **good** product images, so it also catches
defect types nobody listed. Report results in the terms a factory uses: **escape rate** (bad parts passed)
and **false reject rate** (good parts thrown away), not just accuracy.

## Steps

1. **Collect images.** Ask for a folder layout like:
   ```
   data/train/good/        30-200 images of good product (more is better)
   data/test/good/         good images NOT used for training
   data/test/<defect>/     one folder per defect type (broken, empty, foreign, ...)
   ```
   Images must be taken the same way: same camera, distance, lighting and part position. If parts move
   around, crop or align each part first (template match or contour) before training.
2. **Install** `pip install torch torchvision pillow numpy` (CPU is fine for teach-in and testing).
3. **Teach-in:** `python scripts/defect_inspect.py train data/train/good --model model.npz`
4. **Evaluate:** `python scripts/defect_inspect.py evaluate data/test --model model.npz`
   It prints escape rate, false reject rate, detection per defect type, and time per image, and writes
   `heatmaps/` showing where each anomaly is.
5. **Inspect new images:** `python scripts/defect_inspect.py inspect path/or/folder --model model.npz`
   gives PASS / REJECT with a score per image.
6. **Tune with the user**, in this order: fix imaging (lighting, focus, alignment) → add more good images →
   adjust `--sensitivity` (lower threshold = fewer escapes, more false rejects). In pharma and food, a
   missed defect costs more than a rejected good part, so start strict.

## How it works

A pretrained ResNet-18 (ImageNet weights, BSD licence) turns each image into a grid of patch features.
Teach-in stores a memory bank of patch features from good images (randomly subsampled to keep it fast).
At inspection time each patch is compared with its nearest good patch; the image score is the worst patch
distance, so even a small chip or speck raises the score. The reject threshold is set from held-out good
images that were kept out of the memory bank (their max score × a sensitivity margin).

## Production rules (tell the user)

- **Fail safe:** if the part is not found, the camera times out, or any error occurs, the result is
  **REJECT**, never PASS.
- **Commercial licences only:** PyTorch/torchvision (BSD), OpenCV (Apache-2.0), FastAPI (MIT). Avoid
  AGPL models (for example Ultralytics YOLO) in a product you sell unless you buy their licence.
- **Cameras:** global-shutter industrial cameras (GenICam: Basler, Hikrobot) with a hardware trigger
  from the machine; diffuse dome or ring LED lighting in a closed hood.
- **Line integration:** the reject decision goes to the PLC (Modbus TCP coil/register or digital I/O), with
  a READY signal the machine checks so a dead inspector stops or rejects instead of passing everything.
- **Validate before go-live:** at least a few hundred good parts and every known defect type; report escape
  rate, false reject rate and time per part against the line speed. Keep an audit log of every decision.
- Stacked or broken-underneath items cannot be seen from above in 2D; they need a height check (stereo or
  laser line) - say so if those defects matter.

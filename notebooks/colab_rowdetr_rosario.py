# %% [markdown]
# # Revision 3: RowDetr on CRDLD and detectors on real robot sequences (Rosario dataset)
#
# Part A trains RowDetr (Cheppally and Sharda, 2025) on CRDLD and predicts the 500 test images.
# Part B runs the CRDLD-trained detectors on real sequences recorded by a weeding robot in a
# soybean field (Rosario dataset; Pire et al., 2019), whose GPS-RTK trajectory gives the
# robot's true heading.
#
# Runtime > Change runtime type > T4 (or better) GPU. Run the cells in order. Each part ends by
# saving a zip in Google Drive; upload the zips to the chat. Part A's training is long (about
# 2 to 4 hours on a T4); it saves checkpoints to Drive, so it can resume after a disconnect.

# %% 0. Setup: paths (EDIT THESE to where your files are in Drive)
from google.colab import drive
drive.mount('/content/drive')

DRIVE = '/content/drive/MyDrive'
CRDLD_DATA = '/content/CropRowDetection/data'     # created by cell A0 (downloads CRDLD, about 3.9 GB)
CRDLD_LABELS = '/content/CropRowDetection/labels'
OUT = f'{DRIVE}/crdld/revision3'
# CRDLD-trained detectors (best.pt of each run) used in Part B
WEIGHTS = {
    's_w24':      f'{DRIVE}/sorghum/runs/yolo11s_seg_crdld/weights/best.pt',
    'n_w24':      f'{DRIVE}/sorghum/runs/crdld_n_w24/weights/best.pt',
    's_w12':      f'{DRIVE}/sorghum/runs/crdld_s_w12/weights/best.pt',
    's_w48':      f'{DRIVE}/sorghum/runs/crdld_s_w48/weights/best.pt',
    's_w12_e100': f'{DRIVE}/crdld/revision/runs/s_w12_e100/weights/best.pt',
    's_w48_e100': f'{DRIVE}/crdld/revision/runs/s_w48_e100/weights/best.pt',
}
UNET_WEIGHTS = f'{DRIVE}/sorghum/runs/unet_crdld_w24.pt'

import os
os.makedirs(OUT, exist_ok=True)
for p in [UNET_WEIGHTS, *WEIGHTS.values()]:
    print('OK       ' if os.path.exists(p) else 'NOT FOUND', p)

# %% [markdown]
# ## Part A. RowDetr on CRDLD

# %% A0. Download and prepare CRDLD (about 3.9 GB, 10-20 min; only needed for Part A)
!git clone -q https://github.com/JunfengGaolab/CropRowDetection /content/CropRowDetection
!cd /content/CropRowDetection && pip -q install -r codes/requirements-data.txt && python codes/prepare_dataset.py
!ls /content/CropRowDetection/data/*/test/image | head -3; ls /content/CropRowDetection/labels

# %% A1. Install RowDetr and rowmetrics
!git clone -q https://github.com/r4hul77/RowDetr-v2 /content/RowDetr
!git clone -q https://github.com/engjpaiva/rowmetrics /content/rowmetrics
!pip -q install mmengine mmcv-lite timm "kornia<0.8.3" sortedcontainers tensorboard
import torch, mmengine; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mmengine', mmengine.__version__)

# %% A2. Convert CRDLD to the RowDetr layout (same train/val/test split as the YOLO models)
!cd /content/rowmetrics/scripts && python crdld_to_rowdetr.py --data {CRDLD_DATA} --labels {CRDLD_LABELS} --out /content/crdld_rowdetr
!ls /content/crdld_rowdetr/test/images | wc -l

# %% A3. Smoke test: 1 epoch (a few minutes). If this fails, copy the last 30 lines of the error to the chat.
!cd /content/RowDetr && PYTHONPATH=/content/RowDetr python /content/rowmetrics/scripts/rowdetr_crdld.py train \
    --data /content/crdld_rowdetr --work /content/rowdetr_smoke --epochs 1 --batch 8 --workers 2 2>&1 | tail -30

# %% A4. Full training: 100 epochs, checkpoints in Drive (re-run this cell after a disconnect: it resumes)
WORK = f'{OUT}/rowdetr_work'
!cd /content/RowDetr && PYTHONPATH=/content/RowDetr python /content/rowmetrics/scripts/rowdetr_crdld.py train \
    --data /content/crdld_rowdetr --work {WORK} --epochs 100 --batch 16 --workers 2 2>&1 | grep -E "Epoch\(val\)|Saving|best|Error|error" | tail -40

# %% A5. Predict the 500 test images with the best checkpoint and save to Drive
import glob, shutil
ckpts = sorted(glob.glob(f'{WORK}/best_*.pth')) or sorted(glob.glob(f'{WORK}/epoch_*.pth'))
print('checkpoint:', ckpts[-1])
!cd /content/RowDetr && PYTHONPATH=/content/RowDetr python /content/rowmetrics/scripts/rowdetr_crdld.py predict \
    --data /content/crdld_rowdetr --work {WORK} --ckpt "{ckpts[-1]}" --out /content/pred_rowdetr
shutil.make_archive(f'{OUT}/preds_rowdetr', 'zip', '/content/pred_rowdetr')
print('saved', f'{OUT}/preds_rowdetr.zip')

# %% [markdown]
# ## Part B. Detectors on real robot sequences (Rosario dataset)
# Sequences 03 and 04 (about 6 minutes, 320 m). Frames are taken at 5 Hz (every 3rd image of the
# 15 Hz left camera).

# %% B1. Download sequences 03 and 04 with ground truth and calibration
import os, shutil
BASE = 'http://fs01.cifasis-conicet.gov.ar:90/~robot_desmalezador/robot'
R = '/content/rosario'
os.makedirs(R, exist_ok=True)
for s in ['03', '04']:
    for f in [f'sequence{s}.tar.gz', f'sequence{s}_gt.txt', f'calibration{s}.yaml']:
        !wget -q -nc -P {R} {BASE}/{f}
    !cd {R} && mkdir -p seq{s} && tar -xzf sequence{s}.tar.gz -C seq{s}
!du -sh {R}/*; find {R} -maxdepth 3 -type d | head -30; head -5 {R}/sequence03_gt.txt

# %% B2. Pick the left-camera frames at 5 Hz and show a few
import os, re, glob, matplotlib.pyplot as plt
R = '/content/rosario'
from PIL import Image
FR = {}
for s in ['03', '04']:
    imgs = sorted(glob.glob(f'{R}/seq{s}/**/left*/*.png', recursive=True)) or \
           sorted(glob.glob(f'{R}/seq{s}/**/*left*.png', recursive=True))
    FR[s] = imgs[::3]
    print(s, 'left images:', len(imgs), '-> at 5 Hz:', len(FR[s]), '| first:', imgs[0] if imgs else None)
fig, ax = plt.subplots(2, 3, figsize=(15, 6))
for a, p in zip(ax.ravel(), FR['03'][::len(FR['03']) // 6][:6]):
    a.imshow(Image.open(p)); a.set_title(os.path.basename(p), fontsize=8); a.axis('off')
plt.show()

# %% B3. Quick look: YOLO11s-seg (24 px) on the same frames (check that it finds the rows before running everything)
!pip -q install -U ultralytics
from ultralytics import YOLO
m = YOLO(WEIGHTS['s_w24'])
res = m.predict(FR['03'][::len(FR['03']) // 6][:6], imgsz=640, conf=0.25, iou=0.70, verbose=False)
fig, ax = plt.subplots(2, 3, figsize=(15, 6))
for a, r in zip(ax.ravel(), res):
    a.imshow(r.plot()[..., ::-1]); a.axis('off')
plt.show()

# %% B4. Run the YOLO detectors on all frames, one image at a time (txt polygons with confidence)
import gc, torch
from ultralytics import YOLO
P = '/content/pred_rosario'
for name, w in WEIGHTS.items():
    if not os.path.exists(w):
        print('skip', name); continue
    model = YOLO(w)
    for s in ['03', '04']:
        out = f'{P}/{name}/seq{s}'
        os.makedirs(out, exist_ok=True)
        for path in FR[s]:
            r = model.predict(path, imgsz=640, conf=0.25, iou=0.70, verbose=False)[0]
            stem = os.path.splitext(os.path.basename(path))[0]
            lines = []
            if r.masks is not None:
                for xy, c in zip(r.masks.xyn, r.boxes.conf.cpu().numpy()):
                    if len(xy) >= 3:
                        lines.append('0 ' + ' '.join(f'{v:.5f}' for v in xy.ravel()) + f' {c:.4f}')
            open(f'{out}/{stem}.txt', 'w').write('\n'.join(lines))
    del model; gc.collect(); torch.cuda.empty_cache()
    print('done', name)

# %% B5. SAM 2.1 with the three prompt types, prompted by YOLO11s-seg (24 px), as on CRDLD
import numpy as np, cv2
P = '/content/pred_rosario'
from ultralytics import SAM
sam = SAM('sam2.1_b.pt')
yolo = YOLO(WEIGHTS['s_w24'])

def centre_points(mask, fracs):
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None
    y0, y1 = ys.min(), ys.max()
    pts = []
    for f in fracs:
        y = int(y0 + f * (y1 - y0)); row = xs[ys == y]
        if len(row):
            pts.append([float(np.median(row)), float(y)])
    return pts or None

def to_line(m):
    m = m.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    c[:, 0] /= m.shape[1]; c[:, 1] /= m.shape[0]
    return '0 ' + ' '.join(f'{x:.5f} {y:.5f}' for x, y in c) + ' 1.0'

for s in ['03', '04']:
    for v in ['sam2_box', 'sam2_pts', 'sam2_neg']:
        os.makedirs(f'{P}/{v}/seq{s}', exist_ok=True)
    for k, path in enumerate(FR[s]):
        img = cv2.imread(path); H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(path))[0]
        r = yolo.predict(path, imgsz=640, conf=0.25, iou=0.70, verbose=False)[0]
        out = {'sam2_box': [], 'sam2_pts': [], 'sam2_neg': []}
        if r.masks is not None:
            masks = [cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0.5 for m in r.masks.data.cpu().numpy()]
            boxes = r.boxes.xyxy.cpu().numpy()
            rb = sam(img, bboxes=boxes.tolist(), verbose=False)[0]
            if rb.masks is not None:
                out['sam2_box'] = [l for l in (to_line(m) for m in rb.masks.data.cpu().numpy()) if l]
            for m in masks:
                pts = centre_points(m, np.linspace(0.1, 0.9, 5))
                if pts:
                    rp = sam(img, points=[pts], labels=[[1] * len(pts)], verbose=False)[0]
                    if rp.masks is not None and len(rp.masks.data):
                        l = to_line(rp.masks.data[0].cpu().numpy())
                        if l: out['sam2_pts'].append(l)
            rows = [(centre_points(m, (0.25, 0.5, 0.75)), m) for m in masks]
            rows = sorted([x for x in rows if x[0]], key=lambda x: np.mean([p[0] for p in x[0]]))
            for i, (pos, _) in enumerate(rows):
                neg = [q for j in (i - 1, i + 1) if 0 <= j < len(rows) for q in rows[j][0]]
                rn = sam(img, points=[pos + neg], labels=[[1] * len(pos) + [0] * len(neg)], verbose=False)[0]
                if rn.masks is not None and len(rn.masks.data):
                    l = to_line(rn.masks.data[0].cpu().numpy())
                    if l: out['sam2_neg'].append(l)
        for v, lines in out.items():
            open(f'{P}/{v}/seq{s}/{stem}.txt', 'w').write('\n'.join(lines))
        if k % 100 == 0:
            print(s, k, '/', len(FR[s]))

# %% B6. U-Net (only if you have its weights): semantic masks as PNG
if os.path.exists(UNET_WEIGHTS):
    !pip -q install segmentation-models-pytorch
    import torch, segmentation_models_pytorch as smp
    net = smp.Unet('resnet34', encoder_weights=None, classes=1)
    sd = torch.load(UNET_WEIGHTS, map_location='cpu', weights_only=False)
    if isinstance(sd, torch.nn.Module):
        net = sd
    else:
        sd = sd.get('state_dict', sd.get('model', sd))
        net.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
    net = net.cuda().eval()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    for s in ['03', '04']:
        out = f'{P}/unet/seq{s}'; os.makedirs(out, exist_ok=True)
        for path in FR[s]:
            im = np.array(Image.open(path).convert('RGB')); H, W = im.shape[:2]
            x = cv2.resize(im, (640, 352)).astype(np.float32) / 255
            x = torch.from_numpy(((x - mean) / std).transpose(2, 0, 1)[None]).float().cuda()
            with torch.no_grad():
                pm = torch.sigmoid(net(x))[0, 0].cpu().numpy()
            m = cv2.resize((pm > 0.5).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
            Image.fromarray(m).save(f'{out}/{os.path.splitext(os.path.basename(path))[0]}.png')
    print('U-Net done')
else:
    print('U-Net weights not found: skipped')

# %% B7. RowDetr on the robot frames (after Part A)
for s in ['03', '04']:
    tmp = f'/content/rosario_frames_{s}'
    os.makedirs(tmp, exist_ok=True)
    for p in FR[s]:
        dst = f'{tmp}/{os.path.basename(p)}'
        if not os.path.exists(dst): os.symlink(p, dst)
    !cd /content/RowDetr && PYTHONPATH=/content/RowDetr python /content/rowmetrics/scripts/rowdetr_crdld.py predict \
        --data /content/crdld_rowdetr --work {WORK} --ckpt "{ckpts[-1]}" --images {tmp} --out {P}/rowdetr/seq{s}

# %% B8. Save everything for the analysis: predictions, frame list, ground truth, calibration
import json, shutil, os
R, P = '/content/rosario', '/content/pred_rosario'
json.dump({s: [os.path.basename(p) for p in FR[s]] for s in FR}, open(f'{P}/frames.json', 'w'))
for s in ['03', '04']:
    for f in [f'sequence{s}_gt.txt', f'calibration{s}.yaml']:
        shutil.copy(f'{R}/{f}', P)
!find {R}/seq03 -maxdepth 2 | head -20 > {P}/layout.txt
shutil.make_archive(f'{OUT}/preds_rosario', 'zip', P)
print('saved', f'{OUT}/preds_rosario.zip', '| size MB:', round(os.path.getsize(f'{OUT}/preds_rosario.zip') / 1e6, 1))

# %% [markdown]
# # New experiments for the CEA revision (Google Colab, T4 GPU)
#
# A. Retrain the 12-px and 48-px YOLO11s-seg models for 100 epochs without early stopping
#    (same budget as the 24-px model) and export test predictions.
# B. SAM 2.1 with negative prompts: for each row detected by YOLO11s-seg (24 px), positive
#    points on that row and negative points on its neighbouring rows.
#
# Each section ends by zipping its predictions to Google Drive. Upload the zips to the chat.
# Runtime > Change runtime type > T4 GPU before starting.

# %% 0. Setup: paths (EDIT THESE to where your data is in Drive)
from google.colab import drive
drive.mount('/content/drive')

DRIVE = '/content/drive/MyDrive'
CRDLD_DATA = f'{DRIVE}/crdld/data'          # output of CRDLD codes/prepare_dataset.py: data/<crop>/<split>/image/*.png
CRDLD_LABELS = f'{DRIVE}/crdld/labels'      # folder with labels_sb_json.zip and labels_maize_json.zip
W24_WEIGHTS = f'{DRIVE}/crdld/runs/s_w24/weights/best.pt'   # YOLO11s-seg trained with 24-px labels
OUT = f'{DRIVE}/crdld/revision'

import os
os.makedirs(OUT, exist_ok=True)
for p in [CRDLD_DATA, CRDLD_LABELS, W24_WEIGHTS]:
    print(p, 'OK' if os.path.exists(p) else 'NOT FOUND - fix the path above')

# %% 1. Install
!pip -q install -U ultralytics
!git clone -q https://github.com/engjpaiva/rowmetrics /content/rowmetrics
import ultralytics; print(ultralytics.__version__)

# %% A1. Build the 12-px and 48-px YOLO-seg datasets (same split as before: --val-frac 0.1, seed 0)
for w in (12, 48):
    !python /content/rowmetrics/scripts/crdld_to_yoloseg.py --data {CRDLD_DATA} --labels {CRDLD_LABELS} --out /content/crdld_yolo_w{w} --width {w} --val-frac 0.1
!ls /content/crdld_yolo_w12 /content/crdld_yolo_w12/test/images | head

# %% A2. Train 100 epochs, no early stopping (patience=100), seed 0, deterministic
from ultralytics import YOLO
for w in (12, 48):
    model = YOLO('yolo11s-seg.pt')
    model.train(data=f'/content/crdld_yolo_w{w}/data.yaml', epochs=100, patience=100, imgsz=640,
                seed=0, deterministic=True, project=f'{OUT}/runs', name=f's_w{w}_e100', exist_ok=True)

# %% A3. Test predictions (txt polygons with confidence) + box/mask mAP50 on the test split
import glob, shutil
for w in (12, 48):
    model = YOLO(f'{OUT}/runs/s_w{w}_e100/weights/best.pt')
    test_imgs = sorted(glob.glob(f'/content/crdld_yolo_w{w}/test/images/*'))
    print(w, 'test images:', len(test_imgs))
    # same settings as the original predictions: conf 0.25, NMS IoU 0.70 (conf=0.001 changes NMS and drops rows)
    for _ in model.predict(source=f'/content/crdld_yolo_w{w}/test/images', imgsz=640, conf=0.25, iou=0.70,
                           save_txt=True, save_conf=True, stream=True, verbose=False,
                           project='/content/pred', name=f's_w{w}_e100', exist_ok=True):
        pass
    m = model.val(data=f'/content/crdld_yolo_w{w}/data.yaml', split='test', imgsz=640, batch=4, verbose=False)
    print(f'w{w}: box mAP50 {m.box.map50:.3f} | mask mAP50 {m.seg.map50:.3f}')
shutil.make_archive(f'{OUT}/preds_w12_w48_e100', 'zip', '/content/pred')
print('saved', f'{OUT}/preds_w12_w48_e100.zip')

# %% B1. SAM 2 with negative prompts
# For every image: YOLO11s-seg (24 px) gives one instance per row. For each row we take 3 positive
# points on its centreline (at 25, 50 and 75% of its height) and 3 negative points on each of its
# two neighbouring rows, and ask SAM 2.1 for one mask per row.
import numpy as np, cv2
from ultralytics import SAM

yolo = YOLO(W24_WEIGHTS)
sam = SAM('sam2.1_b.pt')
test_imgs = sorted(glob.glob('/content/crdld_yolo_w12/test/images/*'))   # same images for every width
dst = '/content/pred_sam_neg/labels'
os.makedirs(dst, exist_ok=True)


def centre_points(mask, fracs=(0.25, 0.5, 0.75)):
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None
    y0, y1 = ys.min(), ys.max()
    pts = []
    for f in fracs:
        y = int(y0 + f * (y1 - y0))
        row = xs[ys == y]
        if len(row):
            pts.append([float(np.median(row)), float(y)])
    return pts if pts else None


for k, path in enumerate(test_imgs):
    img = cv2.imread(path)
    H, W = img.shape[:2]
    r = yolo.predict(path, conf=0.25, imgsz=640, verbose=False)[0]
    lines = []
    if r.masks is not None:
        masks = r.masks.data.cpu().numpy()
        masks = [cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0.5 for m in masks]
        rows = [(centre_points(m), m) for m in masks]
        rows = [x for x in rows if x[0] is not None]
        rows.sort(key=lambda x: np.mean([p[0] for p in x[0]]))      # left to right
        for i, (pos, _) in enumerate(rows):
            neg = []
            for j in (i - 1, i + 1):
                if 0 <= j < len(rows):
                    neg += rows[j][0]
            pts = pos + neg
            lab = [1] * len(pos) + [0] * len(neg)
            res = sam(img, points=[pts], labels=[lab], verbose=False)[0]
            if res.masks is None or len(res.masks.data) == 0:
                continue
            m = res.masks.data[0].cpu().numpy().astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
            c[:, 0] /= m.shape[1]; c[:, 1] /= m.shape[0]
            lines.append('0 ' + ' '.join(f'{x:.5f} {y:.5f}' for x, y in c) + ' 1.0')
    stem = os.path.splitext(os.path.basename(path))[0]
    open(f'{dst}/{stem}.txt', 'w').write('\n'.join(lines))
    if k % 50 == 0:
        print(k, '/', len(test_imgs))

shutil.make_archive(f'{OUT}/preds_sam2_negative', 'zip', '/content/pred_sam_neg')
print('saved', f'{OUT}/preds_sam2_negative.zip')

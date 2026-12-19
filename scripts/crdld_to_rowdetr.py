"""Convert CRDLD (LabelMe polylines) into the RowDetr dataset layout, with the same
train/val/test split as crdld_to_yoloseg.py (val = 10% of train, random.seed(0)).

Layout written (as RowDetr's RowDetectionDataset expects):
  <out>/<split>/images/<crop>__<stem>.jpg
  <out>/<split>/labels/<crop>__<stem>.json   {"img_id": ..., "labels": [{"name": "row", "x": [...], "y": [...]}]}
Dots in file names are replaced by '_d_' (RowDetr cuts names at the first dot); names.json maps
the new names back to <crop>__<stem>. x, y are pixel coordinates of the polyline vertices, densified to one point every 10 image rows.
"""
import argparse, json, random
from pathlib import Path
import numpy as np
from PIL import Image

from crdld_to_yoloseg import load_label_zips


def densify(points, step=10):
    p = np.asarray(points, float)
    p = p[np.argsort(p[:, 1])]
    _, idx = np.unique(p[:, 1], return_index=True)
    p = p[idx]
    if len(p) < 2:
        return None
    ys = np.arange(p[0, 1], p[-1, 1] + 1e-6, step)
    if len(ys) < 3:
        ys = np.linspace(p[0, 1], p[-1, 1], 3)
    xs = np.interp(ys, p[:, 1], p[:, 0])
    return xs[::-1], ys[::-1]            # from the bottom of the image upwards


def main(a):
    labels = load_label_zips(a.labels)
    out = Path(a.out)
    random.seed(0)
    counts, names = {}, {}
    for (crop, split, stem), lm in sorted(labels.items()):
        img = Path(a.data) / crop / split / "image" / f"{stem}.png"
        if not img.exists():
            continue
        dst = split
        if split == "train" and random.random() < a.val_frac:
            dst = "val"
        rows = []
        for sh in lm["shapes"]:
            d = densify(sh["points"])
            if d is None:
                continue
            rows.append({"name": "row", "x": [float(v) for v in d[0]], "y": [float(v) for v in d[1]]})
        name = f"{crop}__{stem}".replace(".", "_d_")   # RowDetr cuts file names at the first dot
        names[name] = f"{crop}__{stem}"
        (out / dst / "images").mkdir(parents=True, exist_ok=True)
        (out / dst / "labels").mkdir(parents=True, exist_ok=True)
        Image.open(img).convert("RGB").save(out / dst / "images" / f"{name}.jpg", quality=95)
        (out / dst / "labels" / f"{name}.json").write_text(json.dumps({"img_id": name, "labels": rows}))
        counts[dst] = counts.get(dst, 0) + 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "names.json").write_text(json.dumps(names))
    print("images per split:", counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CRDLD data/<crop>/<split>/image/*.png")
    ap.add_argument("--labels", required=True, help="folder with labels_sb_json.zip and labels_maize_json.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    main(ap.parse_args())

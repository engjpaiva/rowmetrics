"""Convert CRDLD v3 LabelMe polylines into a YOLO-seg dataset (one instance per crop row).

Each annotated row (line or linestrip) becomes a polygon of constant width around
the polyline, so every row is a separate instance. The width is a parameter on
purpose: the paper shows how box/mask IoU changes with label width while the
row-level metrics do not.

Usage:
  python crdld_to_yoloseg.py --data data --labels labels --out crdld_yolo --width 24 --val-frac 0.1
where --data is the output of CRDLD's codes/prepare_dataset.py
(data/<crop>/<split>/image/*.png) and --labels holds labels_sb_json.zip and
labels_maize_json.zip from the CRDLD repository.
"""
import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np


def polyline_polygon(points, half_width, W, H):
    """Constant-width polygon around a polyline, clipped to the image."""
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return None
    seg = np.diff(p, axis=0)
    seg /= np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-seg[:, 1], seg[:, 0]], 1)
    # normal at each vertex: average of adjacent segment normals
    vn = np.vstack([nrm[:1], (nrm[:-1] + nrm[1:]) / 2, nrm[-1:]])
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
    left, right = p + half_width * vn, p - half_width * vn
    poly = np.vstack([left, right[::-1]])
    poly[:, 0] = poly[:, 0].clip(0, W - 1)
    poly[:, 1] = poly[:, 1].clip(0, H - 1)
    return poly


def load_label_zips(labels_dir):
    """{(crop, split, stem): labelme dict} from the two CRDLD label archives."""
    out = {}
    for crop, name in (("sugar_beet", "labels_sb_json.zip"), ("maize", "labels_maize_json.zip")):
        with zipfile.ZipFile(Path(labels_dir) / name) as z:
            for n in z.namelist():
                if n.endswith(".json"):
                    split = n.split("/")[0]
                    out[(crop, split, Path(n).stem)] = json.loads(z.read(n))
    return out


def main(a):
    labels = load_label_zips(a.labels)
    out = Path(a.out)
    random.seed(0)
    counts = {}
    for (crop, split, stem), lm in sorted(labels.items()):
        img = Path(a.data) / crop / split / "image" / f"{stem}.png"
        if not img.exists():
            continue
        dst_split = split
        if split == "train" and random.random() < a.val_frac:
            dst_split = "val"
        W, H = lm["imageWidth"], lm["imageHeight"]
        lines = []
        for sh in lm["shapes"]:
            poly = polyline_polygon(sh["points"], a.width / 2, W, H)
            if poly is None:
                continue
            xy = (poly / [W, H]).ravel()
            lines.append("0 " + " ".join(f"{v:.6f}" for v in xy))
        (out / dst_split / "images").mkdir(parents=True, exist_ok=True)
        (out / dst_split / "labels").mkdir(parents=True, exist_ok=True)
        name = f"{crop}__{stem}"
        shutil.copy(img, out / dst_split / "images" / f"{name}.png")
        (out / dst_split / "labels" / f"{name}.txt").write_text("\n".join(lines))
        counts[dst_split] = counts.get(dst_split, 0) + 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 1\nnames: ['row']\n")
    print("images per split:", counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--labels", default="labels")
    ap.add_argument("--out", default="crdld_yolo")
    ap.add_argument("--width", type=float, default=24, help="row polygon width in pixels (1280x720 originals)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    main(ap.parse_args())

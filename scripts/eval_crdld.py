"""Row-level evaluation on CRDLD v3 (polyline ground truth) for three output formats.

Usage:
  python eval_crdld.py <pred_dir> <crdld_labels_dir> --format yoloseg|semantic|lines [--conf 0.25]

  yoloseg : <crop>__<stem>.txt, YOLO-seg polygons "cls x1 y1 ... xn yn [conf]" (normalised);
            used for YOLO11-seg and SAM-2 instance outputs
  semantic: <crop>__<stem>.png, binary mask at any resolution (resized to the original);
            rows recovered by scanline tracking (U-Net)
  lines   : <crop>__<stem>.txt, one row per line "x1 y1 x2 y2 ... " (normalised polyline);
            classical methods (ExG + Hough)
"""
import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from crdld_to_yoloseg import load_label_zips  # noqa: E402
from rowmetrics import (aggregate, rows_from_mask, rows_from_polylines,  # noqa: E402
                        rows_from_semantic_mask, row_level_eval)


def pred_instance_mask(txt: Path, W: int, H: int, conf_thr: float) -> np.ndarray:
    """Rasterise YOLO-seg polygons into an instance-id mask (1..n)."""
    img = Image.new("I", (W, H), 0)
    draw = ImageDraw.Draw(img)
    if txt.exists():
        k = 0
        for line in txt.read_text().split("\n"):
            v = line.split()
            if len(v) < 7:
                continue
            vals = np.array(v[1:], dtype=float)
            if len(vals) % 2 == 1:              # trailing confidence
                conf, vals = vals[-1], vals[:-1]
                if conf < conf_thr:
                    continue
            xy = (vals.reshape(-1, 2) * [W, H]).ravel().tolist()
            k += 1
            draw.polygon(xy, fill=k)
    return np.array(img)


def predicted_rows(fmt, pred_dir, name, W, H, conf):
    if fmt == "yoloseg":
        return rows_from_mask(pred_instance_mask(pred_dir / f"{name}.txt", W, H, conf), min_pixels=200, instances=True)
    if fmt == "semantic":
        f = pred_dir / f"{name}.png"
        if not f.exists():
            return []
        m = Image.open(f).convert("L").resize((W, H), Image.NEAREST)
        return rows_from_semantic_mask(np.array(m) > 127)
    if fmt == "lines":
        f = pred_dir / f"{name}.txt"
        if not f.exists():
            return []
        pls = []
        for line in f.read_text().split("\n"):
            v = np.array(line.split(), dtype=float)
            if len(v) >= 4:
                pls.append(v.reshape(-1, 2) * [W, H])
        return [r for r in rows_from_polylines(pls) if len(r) > 10]
    raise ValueError(fmt)


def main(a):
    labels = load_label_zips(a.labels)
    pred_dir = Path(a.pred)
    per_img, per_crop = [], defaultdict(list)
    for (crop, split, stem), lm in sorted(labels.items()):
        if split != "test":
            continue
        W, H = lm["imageWidth"], lm["imageHeight"]
        ref = [r for r in rows_from_polylines([sh["points"] for sh in lm["shapes"]]) if len(r) > 10]
        if len(ref) < 2:
            continue
        pred = predicted_rows(a.format, pred_dir, f"{crop}__{stem}", W, H, a.conf)
        m = row_level_eval(pred, ref, tau=a.tau)
        m.update(image=stem, crop=crop)
        per_img.append(m); per_crop[crop].append(m)

    if not a.quiet:
        for name, rows in [("all", per_img)] + sorted(per_crop.items()):
            g = aggregate(rows)
            print(f"{name:<11} n={g['images']:4d}  Row-F1={g['row_f1']:.3f} (P {g['row_precision']:.3f}, R {g['row_recall']:.3f})  "
                  f"CRDA={g['crda']:.3f}  CLD={g['cld']:.3f}  cov={g['coverage']:.3f}  "
                  f"split={g['split_rate']:.3f}  merge={g['merge_rate']:.3f}  RCE={g['rce']:.3f}")
    return per_img


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("labels")
    ap.add_argument("--format", default="yoloseg", choices=["yoloseg", "semantic", "lines"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main(parse())

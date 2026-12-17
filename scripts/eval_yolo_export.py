"""Evaluate YOLO-format predictions with box-IoU metrics and row-level metrics.

Usage: python eval_yolo_export.py <export_dir> <split> [img_size]
Expects <export_dir>/labels_<split>/*.txt (reference, YOLO normalised xywh)
and     <export_dir>/pred_<split>/labels/*.txt (predictions, xywh + conf).
"""
import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rowmetrics import rows_from_boxes, row_level_eval, aggregate, median_spacing  # noqa: E402


def load_yolo(path: Path, size: int, with_conf: bool = False):
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 4)), np.zeros(0)
    a = np.loadtxt(path, ndmin=2)
    xc, yc, w, h = (a[:, 1:5] * size).T
    boxes = np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], 1)
    conf = a[:, 5] if with_conf and a.shape[1] > 5 else np.ones(len(a))
    return boxes, conf


def iou_matrix(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def box_match(pred, conf, ref, thr=0.5):
    """Greedy one-to-one matching by confidence at IoU >= thr (COCO style)."""
    if len(pred) == 0 or len(ref) == 0:
        return 0, len(pred), len(ref)
    M = iou_matrix(pred[np.argsort(-conf)], ref)
    used, tp = set(), 0
    for i in range(len(M)):
        cand = [j for j in np.argsort(-M[i]) if j not in used and M[i, j] >= thr]
        if cand:
            used.add(cand[0]); tp += 1
    return tp, len(pred) - tp, len(ref) - tp


def ref_rows(ref_boxes):
    """Reference boxes are also fragmented; group them into rows first."""
    w = np.median(ref_boxes[:, 2] - ref_boxes[:, 0])
    return rows_from_boxes(ref_boxes, gap=0.5 * w)


def main(export_dir, split, size=416):
    export = Path(export_dir)
    per_img, box_tp, box_fp, box_fn, n_ref_boxes, n_ref_rows = [], 0, 0, 0, 0, 0
    for lab in sorted((export / f"labels_{split}").glob("*.txt")):
        ref, _ = load_yolo(lab, size)
        pred, conf = load_yolo(export / f"pred_{split}" / "labels" / lab.name, size, True)
        tp, fp, fn = box_match(pred, conf, ref)
        box_tp += tp; box_fp += fp; box_fn += fn

        R = ref_rows(ref)
        n_ref_boxes += len(ref); n_ref_rows += len(R)
        s = median_spacing(R)
        P = rows_from_boxes(pred, gap=0.5 * s)
        m = row_level_eval(P, R, s=s)
        m["image"] = lab.stem
        m["box_tp"], m["box_fp"], m["box_fn"] = tp, fp, fn
        per_img.append(m)

    bp = box_tp / (box_tp + box_fp); br = box_tp / (box_tp + box_fn)
    agg = aggregate(per_img)
    print(f"\n== {split}: {len(per_img)} images, {n_ref_boxes} reference boxes -> {n_ref_rows} reference rows ==")
    print(f"box  IoU>=0.5 @conf0.25 : P={bp:.3f} R={br:.3f} F1={2*bp*br/(bp+br):.3f}  (TP {box_tp}, FP {box_fp}, FN {box_fn})")
    print(f"row-level (tau=0.25)    : P={agg['row_precision']:.3f} R={agg['row_recall']:.3f} F1={agg['row_f1']:.3f}  "
          f"(TP {agg['tp']}, FP {agg['fp']}, FN {agg['fn']})")
    print(f"                          CRDA={agg["crda"]:.3f}  CLD={agg["cld"]:.3f}  coverage={agg['coverage']:.3f}  "
          f"split={agg['split_rate']:.3f}  merge={agg['merge_rate']:.3f}  RCE={agg['rce']:.3f}")
    return per_img, agg


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    for sp in (sys.argv[2:3] or ["test", "valid"]):
        main(d, sp)

"""Extra CRDLD methods for the navigation and row-level analyses.

* "YOLO11s-seg w24 boxes": the bounding boxes of the YOLO11s-seg (24 px) instances,
  converted to rows with the box branch of the protocol (gap = 0.5 * median spacing).
  Puts boxes, masks and lines on one dataset.
* "Ceiling boxes", "Ceiling instance 24 px", "Ceiling semantic 24 px": the reference
  annotation itself converted into each representation (a perfect model). Their
  navigation error separates what a representation and its conversion cost from
  what a model costs.

Appends rows to results/nav_results.json (same fields as nav_eval.py).
"""
import os, sys, json, contextlib, io
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
DATA = os.environ.get("ROWMETRICS_DATA", "data")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import eval_crdld as E  # noqa: E402
from nav_eval import fit, central, gt_mask, LAB  # noqa: E402
from crdld_to_yoloseg import load_label_zips, polyline_polygon  # noqa: E402
from rowmetrics import (local_spacing, row_level_eval, rows_from_polylines, rows_from_boxes,  # noqa: E402
                        rows_from_mask, rows_from_semantic_mask, median_spacing)

W24 = Path(DATA) / "crdld_export2" / "s_w24" / "labels"
METHODS = ["YOLO11s-seg w24 boxes", "Ceiling boxes", "Ceiling instance 24 px", "Ceiling semantic 24 px"]


def boxes_from_yoloseg(txt, W, H, conf_thr=0.25):
    out = []
    if not txt.exists():
        return np.zeros((0, 4))
    for line in txt.read_text().split("\n"):
        v = line.split()
        if len(v) < 7:
            continue
        vals = np.array(v[1:], dtype=float)
        if len(vals) % 2 == 1:
            if vals[-1] < conf_thr:
                continue
            vals = vals[:-1]
        xy = vals.reshape(-1, 2) * [W, H]
        out.append([xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()])
    return np.array(out).reshape(-1, 4)


def pred_rows(name, lm, ref, W, H, key):
    s = median_spacing(ref)
    if name == "YOLO11s-seg w24 boxes":
        return rows_from_boxes(boxes_from_yoloseg(W24 / f"{key}.txt", W, H), 0.5 * s)
    if name == "Ceiling boxes":
        bx = []
        for sh in lm["shapes"]:
            p = np.asarray(sh["points"], float)
            bx.append([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
        return rows_from_boxes(np.array(bx), 0.5 * s)
    if name == "Ceiling instance 24 px":
        im = Image.new("I", (W, H), 0); d = ImageDraw.Draw(im)
        for k, sh in enumerate(lm["shapes"], 1):
            p = polyline_polygon(sh["points"], 12, W, H)
            if p is not None:
                d.polygon(p.ravel().tolist(), fill=k)
        return rows_from_mask(np.array(im), min_pixels=200, instances=True)
    if name == "Ceiling semantic 24 px":
        return rows_from_semantic_mask(gt_mask(lm, 24))
    raise ValueError(name)


def run(name):
    labels = {k: v for k, v in load_label_zips(LAB).items() if k[1] == "test"}
    out = []
    for (crop, _, stem), lm in sorted(labels.items()):
        W, H = lm["imageWidth"], lm["imageHeight"]
        ref = [r for r in rows_from_polylines([s["points"] for s in lm["shapes"]]) if len(r) > 10]
        if len(ref) < 2:
            continue
        key = f"{crop}__{stem}"
        pred = [r for r in pred_rows(name, lm, ref, W, H, key) if len(r) > 10]
        m = row_level_eval(pred, ref)
        S = local_spacing(ref)
        s_bot = float(S.at(np.array([H - 1]))[0])
        cr = central(ref, W, H)
        cp = central(pred, W, H)
        if cp is None:
            head, lat, fail = np.nan, np.nan, True
        else:
            head = abs(np.degrees(np.arctan(cp[1]) - np.arctan(cr[1])))
            lat = abs((cp[0] + cp[1] * (H - 1)) - (cr[0] + cr[1] * (H - 1))) / s_bot
            fail = lat > 0.5
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        out.append(dict(method=name, image=key, crop=crop, heading=head, lateral=lat, fail=bool(fail),
                        rule_ok=None, iou=None, row_f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                        crda=m["crda"], coverage=m["coverage"], cld=m["cld"], precision=m["row_precision"],
                        recall=m["row_recall"], rce=m["rce"], tp=tp, fp=fp, fn=fn,
                        merge=m["merge_rate"], split=m["split_rate"]))
    return out


if __name__ == "__main__":
    with contextlib.redirect_stderr(io.StringIO()), Pool(2) as p:
        res = p.map(run, METHODS)
    new = [r for part in res for r in part]
    path = os.path.join(HERE, "..", "results", "nav_results.json")
    rows = [r for r in json.load(open(path)) if r["method"] not in METHODS] + new
    json.dump(rows, default=float, fp=open(path, "w"))
    for name in METHODS:
        R = [r for r in new if r["method"] == name]
        tp, fp, fn = (sum(r[k] for r in R) for k in ("tp", "fp", "fn"))
        h = [r["heading"] for r in R if not r["fail"]]
        f5 = np.mean([r["fail"] or r["heading"] > 5 for r in R]) * 100
        print(f"{name:24s} Row-F1 {2*tp/(2*tp+fp+fn):.3f} P {tp/(tp+fp):.3f} R {tp/(tp+fn):.3f} "
              f"CRDA {np.mean([r['crda'] for r in R]):.3f} cov {np.mean([r['coverage'] for r in R]):.3f} "
              f"merge {np.mean([r['merge'] for r in R]):.3f} | fail {np.mean([r['fail'] for r in R])*100:.1f}% "
              f"fail5 {f5:.1f}% medH {np.median(h):.2f} meanH {np.mean(h):.2f}")

"""Controlled test of CRDA's insensitivity to false rows, and the effect of fixing N.
(a) Inject k false rows midway between neighbouring reference rows into YOLO11s-seg (24 px)
    predictions; (b) evaluate tuned ExG+Hough with CRDA computed on the N_ref longest
    predicted rows only (the fixed-N setting of Vidovic et al., 2016).
Writes results/crda_injection.json (Section 5.5, Fig. 3, Table 8). k = 4 is computed after
k = 0, 1, 2, 3, 5 so that the values first reported for those k are unchanged."""
import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import contextlib, io, json, sys
import numpy as np
import eval_crdld as E
from crdld_to_yoloseg import load_label_zips
from rowmetrics import Row, rows_from_polylines, row_level_eval

LAB = os.path.join(DATA, "crdld/labels")
labels = {k: v for k, v in load_label_zips(LAB).items() if k[1] == "test"}
rng = np.random.default_rng(0)

def midrows(ref, k):
    """k false rows, each midway between a random pair of neighbouring reference rows."""
    ref = sorted(ref, key=lambda r: r.x.mean()); out = []
    pairs = [(a, b) for a, b in zip(ref[:-1], ref[1:])]
    for _ in range(k):
        a, b = pairs[rng.integers(len(pairs))]
        ys, ia, ib = np.intersect1d(a.y, b.y, return_indices=True)
        if len(ys) < 20: continue
        x = (a.x[ia] + b.x[ib]) / 2
        out.append(Row(ys, x, x - 12, x + 12))
    return out

res = {}
for k in [0, 1, 2, 3, 5, 4]:
    tp = fp = fn = 0; crda = []
    for (crop, _, stem), lm in sorted(labels.items()):
        W, H = lm["imageWidth"], lm["imageHeight"]
        ref = [r for r in rows_from_polylines([s["points"] for s in lm["shapes"]]) if len(r) > 10]
        if len(ref) < 2: continue
        pred = E.predicted_rows("yoloseg", __import__("pathlib").Path(os.path.join(DATA, "crdld_export2/s_w24/labels")), f"{crop}__{stem}", W, H, 0.25)
        m = row_level_eval(pred + midrows(ref, k), ref)
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]; crda.append(m["crda"])
    res[k] = dict(precision=tp / (tp + fp), row_f1=2 * tp / (2 * tp + fp + fn), crda=float(np.mean(crda)))
    print(f"inject {k}: precision {res[k]['precision']:.3f}  Row-F1 {res[k]['row_f1']:.3f}  CRDA {res[k]['crda']:.3f}")

# fixed-N CRDA for Hough
from pathlib import Path
fixedn = {}
for name, d in [("Hough generic", os.path.join(DATA, "crdld_export3/hough")), ("Hough tuned", os.path.join(DATA, "hough_tuned_f1"))]:
    free, fixed = [], []
    for (crop, _, stem), lm in sorted(labels.items()):
        W, H = lm["imageWidth"], lm["imageHeight"]
        ref = [r for r in rows_from_polylines([s["points"] for s in lm["shapes"]]) if len(r) > 10]
        if len(ref) < 2: continue
        pred = E.predicted_rows("lines", Path(d), f"{crop}__{stem}", W, H, 0.25)
        free.append(row_level_eval(pred, ref)["crda"])
        keep = sorted(pred, key=len, reverse=True)[:len(ref)]
        fixed.append(row_level_eval(keep, ref)["crda"])
    print(f"{name}: CRDA free-N {np.mean(free):.3f}  fixed-N (N_ref longest) {np.mean(fixed):.3f}")
    fixedn[name] = {"crda_free_n": float(np.mean(free)), "crda_fixed_n": float(np.mean(fixed))}
json.dump({"injection": {str(k): res[k] for k in sorted(res)}, "hough_fixed_n": fixedn},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "crda_injection.json"), "w"), indent=1)

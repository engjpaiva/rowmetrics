"""Downstream validation on CRDLD: navigation-line error of the central crop row.

For every test image and method, the central row is selected by the same rule for
reference and prediction (the row whose fitted line is closest to the image centre
at the bottom edge). A straight line x = a + b*y is fitted to it, and we record
  heading error  = |atan(b_pred) - atan(b_ref)| in degrees
  lateral error  = |x_pred(H-1) - x_ref(H-1)| / s(H-1)   (fraction of local spacing)
  failure        = no predicted row, or lateral error > 0.5 (wrong row selected)
Per-image metrics (pixel IoU, Row-F1, CRDA, coverage, CLD) are stored alongside, so
that we can test which metric predicts navigation error.
"""
import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import contextlib
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import eval_crdld as E  # noqa: E402
from crdld_to_yoloseg import load_label_zips, polyline_polygon  # noqa: E402
from rowmetrics import local_spacing, row_level_eval, rows_from_polylines  # noqa: E402

LAB = os.path.join(DATA, "crdld/labels")
X2, X3 = os.path.join(DATA, "crdld_export2"), os.path.join(DATA, "crdld_export3")
X4 = os.path.join(DATA, "crdld_export4")
METHODS = {
    "YOLO11s-seg w24": (f"{X2}/s_w24/labels", "yoloseg"),
    "YOLO11n-seg w24": (f"{X2}/n_w24/labels", "yoloseg"),
    "YOLO11s-seg w48": (f"{X2}/s_w48/labels", "yoloseg"),
    "YOLO11s-seg w12": (f"{X2}/s_w12/labels", "yoloseg"),
    "U-Net": (f"{X3}/unet", "semantic"),
    "SAM-2 box": (f"{X3}/sam2_box", "yoloseg"),
    "SAM-2 pts": (f"{X3}/sam2_pts", "yoloseg"),
    "YOLO11s-seg w12 e100": (os.path.join(DATA, "crdld_export5/s_w12_e100/labels"), "yoloseg"),
    "YOLO11s-seg w48 e100": (os.path.join(DATA, "crdld_export5/s_w48_e100/labels"), "yoloseg"),
    "SAM-2 neg": (f"{X4}/sam2_neg", "yoloseg"),
    "ExG+Hough (tuned)": (os.path.join(DATA, "hough_tuned_f1"), "lines"),
}


def fit(row):
    b, a = np.polyfit(row.y, row.x, 1)      # x = a + b*y
    return a, b


def central(rows, W, H):
    best, bd = None, np.inf
    for r in rows:
        if len(r) < 20:
            continue
        a, b = fit(r)
        d = abs(a + b * (H - 1) - W / 2)
        if d < bd:
            best, bd = (a, b), d
    return best


def gt_mask(lm, width=24):
    W, H = lm["imageWidth"], lm["imageHeight"]
    im = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im)
    for sh in lm["shapes"]:
        p = polyline_polygon(sh["points"], width / 2, W, H)
        if p is not None:
            d.polygon(p.ravel().tolist(), fill=1)
    return np.array(im, bool)


def run(name):
    d, fmt = METHODS[name]
    d = Path(d)
    labels = {k: v for k, v in load_label_zips(LAB).items() if k[1] == "test"}
    out = []
    for (crop, _, stem), lm in sorted(labels.items()):
        W, H = lm["imageWidth"], lm["imageHeight"]
        ref = [r for r in rows_from_polylines([s["points"] for s in lm["shapes"]]) if len(r) > 10]
        if len(ref) < 2:
            continue
        key = f"{crop}__{stem}"
        pred = E.predicted_rows(fmt, d, key, W, H, 0.25)
        m = row_level_eval(pred, ref)
        S = local_spacing(ref)
        s_bot = float(S.at(np.array([H - 1]))[0])
        cr = central(ref, W, H)
        # does the rule pick the annotated centre row?
        cl = [s for s in lm["shapes"] if s["label"] == "center_row"]
        rule_ok = None
        if cl:
            a, b = fit(rows_from_polylines([cl[0]["points"]])[0])
            rule_ok = bool(abs((a + b * (H - 1)) - (cr[0] + cr[1] * (H - 1))) < 1e-6)
        cp = central(pred, W, H)
        if cp is None:
            head, lat, fail = np.nan, np.nan, True
        else:
            head = abs(np.degrees(np.arctan(cp[1]) - np.arctan(cr[1])))
            lat = abs((cp[0] + cp[1] * (H - 1)) - (cr[0] + cr[1] * (H - 1))) / s_bot
            fail = lat > 0.5
        iou = None
        if fmt != "lines":
            pm = E.pred_instance_mask(d / f"{key}.txt", W, H, 0.25) > 0 if fmt == "yoloseg" else \
                np.array(Image.open(d / f"{key}.png").convert("L").resize((W, H), Image.NEAREST)) > 127
            g = gt_mask(lm); u = (pm | g).sum()
            iou = float((pm & g).sum() / u) if u else None
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        out.append(dict(method=name, image=key, crop=crop, heading=head, lateral=lat, fail=bool(fail),
                        rule_ok=rule_ok, iou=iou, row_f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                        crda=m["crda"], coverage=m["coverage"], cld=m["cld"], precision=m["row_precision"],
                        recall=m["row_recall"], rce=m["rce"]))
    return out


if __name__ == "__main__":
    with contextlib.redirect_stderr(io.StringIO()), Pool(2) as p:
        res = p.map(run, list(METHODS))
    rows = [r for part in res for r in part]
    json.dump(rows, default=float, fp=open(os.path.join(DATA, "nav_results.json"), "w"))
    print("rows:", len(rows))

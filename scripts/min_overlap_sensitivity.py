"""Sensitivity of the row-level metrics to a minimum-overlap matching rule.

A predicted row can match a reference row only if it covers at least
`min_overlap` of the reference row's image rows. 0 is the default protocol.
Writes results/min_overlap.json and prints Row-F1 / CRDA / coverage per method.
"""
import os, sys, json, contextlib, io
from multiprocessing import Pool
import numpy as np
from scipy.stats import kendalltau
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rowmetrics import rows_from_polylines, row_level_eval  # noqa: E402
import eval_crdld as E  # noqa: E402
from crdld_to_yoloseg import load_label_zips  # noqa: E402

LAB = os.path.join(DATA, "crdld", "labels")
X2, X3 = os.path.join(DATA, "crdld_export2"), os.path.join(DATA, "crdld_export3")
METHODS = {
    "YOLO11s-seg w24": (os.path.join(X2, "s_w24", "labels"), "yoloseg"),
    "YOLO11n-seg w24": (os.path.join(X2, "n_w24", "labels"), "yoloseg"),
    "YOLO11s-seg w48": (os.path.join(X2, "s_w48", "labels"), "yoloseg"),
    "YOLO11s-seg w12": (os.path.join(X2, "s_w12", "labels"), "yoloseg"),
    "U-Net": (os.path.join(X3, "unet"), "semantic"),
    "SAM-2 box": (os.path.join(X3, "sam2_box"), "yoloseg"),
    "SAM-2 pts": (os.path.join(X3, "sam2_pts"), "yoloseg"),
}
LEVELS = [0.0, 0.3, 0.5]


def run(name):
    from pathlib import Path
    d, fmt = METHODS[name]
    d = Path(d)
    labels = {k: v for k, v in load_label_zips(LAB).items() if k[1] == "test"}
    acc = {lv: dict(tp=0, fp=0, fn=0, crda=[], cov=[]) for lv in LEVELS}
    for (crop, _, stem), lm in sorted(labels.items()):
        W, H = lm["imageWidth"], lm["imageHeight"]
        ref = [r for r in rows_from_polylines([s["points"] for s in lm["shapes"]]) if len(r) > 10]
        if len(ref) < 2:
            continue
        pred = E.predicted_rows(fmt, d, f"{crop}__{stem}", W, H, 0.25)
        for lv in LEVELS:
            m = row_level_eval(pred, ref, min_overlap=lv)
            a = acc[lv]
            a["tp"] += m["tp"]; a["fp"] += m["fp"]; a["fn"] += m["fn"]
            a["crda"].append(m["crda"]); a["cov"].append(m["coverage"])
    res = {}
    for lv, a in acc.items():
        tp, fp, fn = a["tp"], a["fp"], a["fn"]
        res[str(lv)] = dict(row_f1=2 * tp / (2 * tp + fp + fn), precision=tp / (tp + fp), recall=tp / (tp + fn),
                            crda=float(np.mean(a["crda"])), coverage=float(np.mean(a["cov"])))
    return name, res


if __name__ == "__main__":
    # the semantic/yoloseg loaders print warnings on empty files; keep the console clean
    with contextlib.redirect_stderr(io.StringIO()), Pool(2) as p:
        out = dict(p.map(run, list(METHODS)))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "min_overlap.json"), "w"), indent=1)
    for name, r in out.items():
        print(f"{name:18s} " + "  ".join(f"mo={lv}: F1 {r[lv]['row_f1']:.3f} P {r[lv]['precision']:.3f} R {r[lv]['recall']:.3f} CRDA {r[lv]['crda']:.3f}"
                                         for lv in r))
    base = [out[m]["0.0"]["row_f1"] for m in METHODS]
    for lv in ["0.3", "0.5"]:
        print("Kendall Row-F1 ranking vs mo=0:", lv, round(kendalltau(base, [out[m][lv]["row_f1"] for m in METHODS])[0], 2))

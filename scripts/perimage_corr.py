"""Per-image agreement between metrics and heading error, within each model (Section 5.7).

For each of the seven models of Table 11, Spearman rho between a per-image metric and the per-image
heading error of nav_eval.py, on the common images the model did not fail; the median over the
models is reported. Also: Kendall tau of box and mask mAP50 against navigation for the four
original YOLO models on the common image set. Writes results/perimage_corr.json.
"""
import json, collections
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau, spearmanr

R = Path(__file__).parent.parent / "results"
nav = json.load(open(R / "nav_results.json"))
summ = {r["model"]: r for r in json.load(open(R / "crdld_summary.json"))}
by = collections.defaultdict(dict)
for r in nav:
    by[r["method"]][r["image"]] = r
ims = sorted(by["YOLO11s-seg w24"])
Y4 = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12"]
S7 = Y4 + ["U-Net", "SAM-2 box", "SAM-2 pts"]
BASE8 = S7 + ["ExG+Hough (tuned)"]
fail = {m: np.array([by[m][i]["fail"] for i in ims]) for m in by}
common = np.ones(len(ims), bool)
for m in BASE8:
    common &= ~fail[m]
arr = lambda m, k: np.array([np.nan if by[m][i].get(k) is None else by[m][i][k] for i in ims], float)
out = {"within_model_spearman": {}, "map_tau": {}}
for k in ["iou", "crda", "coverage", "row_f1"]:
    rs = {}
    for m in S7:
        ok = common & ~fail[m]
        x, y = arr(m, k)[ok], arr(m, "heading")[ok]
        g = np.isfinite(x) & np.isfinite(y)
        rs[m] = float(spearmanr(x[g], y[g])[0])
    out["within_model_spearman"][k] = {"per_model": rs, "median": float(np.median(list(rs.values())))}
lat = [-np.nanmean(arr(m, "lateral")[common]) for m in Y4]
hd = [-np.nanmean(arr(m, "heading")[common]) for m in Y4]
for name, key in [("box_map50", "box_map50"), ("mask_map50", "mask_map50")]:
    x = [summ[m][key] for m in Y4]
    out["map_tau"][name] = {o: dict(zip(["tau", "p"], map(float, kendalltau(x, y)))) for o, y in [("heading", hd), ("lateral", lat)]}
out["lateral_spread_common"] = float(max(lat) - min(lat))
json.dump(out, open(R / "perimage_corr.json", "w"), indent=1)
print(json.dumps({k: v["median"] for k, v in out["within_model_spearman"].items()}), out["map_tau"], out["lateral_spread_common"])

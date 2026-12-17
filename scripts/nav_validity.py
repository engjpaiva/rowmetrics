"""Validity of evaluation metrics against the navigation-line errors.

Reads results/nav_results.json (per image and method: heading, lateral, fail and
per-image row-level metrics) and results/crdld_summary.json (dataset-level mAP).

Outputs results/nav_validity.json with:
  * failure rates with the lateral criterion and with lateral OR heading > 5 deg
  * navigation errors on the common set of images that no method failed
  * equivalence of each model to YOLO11s-seg w24 (margins 0.5 deg, 0.05 s)
  * rank agreement (Kendall tau, exact p, bootstrap CI over images) between each
    metric and mean heading / lateral error
  * pairwise decision agreement: for every pair of models, does a significant
    metric difference coincide with a significant navigation difference?
"""
import json, os, itertools, collections
import numpy as np
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
B, SEED = 2000, 0
H_MARGIN, L_MARGIN, H_FAIL = 0.5, 0.05, 5.0

nav = json.load(open(os.path.join(RES, "nav_results.json")))
summ = {s["model"]: s for s in json.load(open(os.path.join(RES, "crdld_summary.json")))}
ALIAS = {"U-Net": "U-Net ResNet-34", "SAM-2 box": "SAM-2 (box prompts)",
         "SAM-2 pts": "SAM-2 (point prompts)", "ExG+Hough (tuned)": None}
LEARNED = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12", "U-Net"]
ALL7 = LEARNED + ["SAM-2 box", "SAM-2 pts"]
METHODS = ALL7 + ["ExG+Hough (tuned)"]

by = collections.defaultdict(dict)
for r in nav:
    by[r["method"]][r["image"]] = r
images = sorted(by["YOLO11s-seg w24"])
idx = {m: [by[m][i] for i in images] for m in METHODS}
arr = lambda m, k: np.array([np.nan if r[k] is None else r[k] for r in idx[m]], float)

out = {}
# failure rates
out["failure"] = {}
for m in METHODS:
    lat_fail = np.array([r["fail"] for r in idx[m]])
    h = arr(m, "heading")
    both = lat_fail | (np.nan_to_num(h, nan=999) > H_FAIL)
    out["failure"][m] = {"lateral_only_pct": 100 * lat_fail.mean(), "lateral_or_heading5_pct": 100 * both.mean()}

# common set: images no method failed (lateral criterion)
ok = np.ones(len(images), bool)
for m in METHODS:
    ok &= ~np.array([r["fail"] for r in idx[m]])
out["common_set_n"] = int(ok.sum())
out["common_set"] = {m: {"median_heading": float(np.median(arr(m, "heading")[ok])),
                         "mean_heading": float(np.mean(arr(m, "heading")[ok])),
                         "median_lateral": float(np.median(arr(m, "lateral")[ok])),
                         "mean_lateral": float(np.mean(arr(m, "lateral")[ok]))} for m in METHODS}

rng = np.random.default_rng(SEED)
boot = rng.integers(0, len(images), size=(B, len(images)))


def paired(a, b, mask=None):
    """Mean difference a-b over images where both are finite, with bootstrap CI."""
    good = np.isfinite(a) & np.isfinite(b) if mask is None else mask & np.isfinite(a) & np.isfinite(b)
    d = np.where(good, a - b, np.nan)
    est = np.nanmean(d)
    bs = np.array([np.nanmean(d[s]) for s in boot])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi)


# equivalence to the reference model on the common set
ref = "YOLO11s-seg w24"
out["equivalence_vs_s24"] = {}
for m in ALL7:
    if m == ref:
        continue
    h = paired(arr(m, "heading"), arr(ref, "heading"), ok)
    l = paired(arr(m, "lateral"), arr(ref, "lateral"), ok)
    out["equivalence_vs_s24"][m] = {
        "heading_diff": h, "lateral_diff": l,
        "heading_equivalent": bool(-H_MARGIN < h[1] and h[2] < H_MARGIN),
        "lateral_equivalent": bool(-L_MARGIN < l[1] and l[2] < L_MARGIN),
        "heading_significant": bool(h[1] > 0 or h[2] < 0),
        "lateral_significant": bool(l[1] > 0 or l[2] < 0)}

# rank agreement: metric (higher = better) vs navigation quality (-mean error)
PER_IMAGE = {"Row-F1": "row_f1", "CRDA": "crda", "Coverage": "coverage", "Pixel IoU": "iou"}
DATASET = {"Box mAP50": "box_map50", "Mask mAP50": "mask_map50"}


def model_means(models, key, sel=None):
    return np.array([np.nanmean(arr(m, key)[sel] if sel is not None else arr(m, key)) for m in models])


def nav_quality(models, key, sel):
    # heading/lateral only on images where that method did not fail, restricted to sel
    vals = []
    for m in models:
        a = arr(m, key)
        f = np.array([r["fail"] for r in idx[m]])
        a = np.where(f, np.nan, a)
        vals.append(-np.nanmean(a[sel]))
    return np.array(vals)


out["rank_agreement"] = {}
for setname, models in [("learned5", LEARNED), ("learned_plus_sam7", ALL7)]:
    out["rank_agreement"][setname] = {}
    for nk in ["heading", "lateral"]:
        y = nav_quality(models, nk, np.arange(len(images)))
        res = {}
        for name, k in PER_IMAGE.items():
            x = model_means(models, k)
            t, p = kendalltau(x, y)
            bs = []
            for s in boot[:1000]:
                xb = model_means(models, k, s); yb = nav_quality(models, nk, s)
                bs.append(kendalltau(xb, yb)[0])
            res[name] = {"tau": float(t), "p": float(p), "ci": [float(v) for v in np.nanpercentile(bs, [2.5, 97.5])]}
        for name, k in DATASET.items():
            ms = [m for m in models if summ[ALIAS.get(m, m)].get(k) is not None]
            if len(ms) < 3:
                continue
            x = np.array([summ[ALIAS.get(m, m)][k] for m in ms])
            yy = nav_quality(ms, nk, np.arange(len(images)))
            t, p = kendalltau(x, yy)
            res[name] = {"tau": float(t), "p": float(p), "n_models": len(ms)}
        out["rank_agreement"][setname][nk] = res

# pairwise decision agreement among the seven learned/foundation models
out["pairwise"] = {}
pairs = list(itertools.combinations(ALL7, 2))
for name, k in PER_IMAGE.items():
    counts = collections.Counter()
    detail = []
    for a, b in pairs:
        md = paired(arr(a, k), arr(b, k))
        msig = 0 if md[1] <= 0 <= md[2] else int(np.sign(md[0]))
        # navigation: lower heading error is better -> sign of (b - a)
        nd = paired(arr(b, "heading"), arr(a, "heading"), ok)
        nsig = 0 if nd[1] <= 0 <= nd[2] else int(np.sign(nd[0]))
        nequiv = -H_MARGIN < nd[1] and nd[2] < H_MARGIN
        if msig != 0 and nsig == msig:
            c = "agree"
        elif msig != 0 and nsig == -msig:
            c = "opposite"
        elif msig != 0 and nsig == 0:
            c = "metric_only"
        elif msig == 0 and nsig != 0:
            c = "navigation_only"
        else:
            c = "both_ns"
        counts[c] += 1
        counts["metric_sig_but_nav_equivalent"] += int(msig != 0 and nequiv)
        detail.append({"a": a, "b": b, "metric": md, "heading": nd, "class": c, "nav_equivalent": bool(nequiv)})
    out["pairwise"][name] = {"counts": dict(counts), "pairs": detail}

json.dump(out, open(os.path.join(RES, "nav_validity.json"), "w"), indent=1, default=float)

# console summary
print("common set n =", out["common_set_n"])
for m in METHODS:
    f = out["failure"][m]; c = out["common_set"][m]
    print(f"{m:20s} fail {f['lateral_only_pct']:5.1f}% / {f['lateral_or_heading5_pct']:5.1f}%  "
          f"common: med head {c['median_heading']:.2f} mean {c['mean_heading']:.2f} med lat {c['median_lateral']:.3f}")
for m, e in out["equivalence_vs_s24"].items():
    print(f"equiv {m:16s} head {e['heading_diff'][0]:+.3f} [{e['heading_diff'][1]:+.3f},{e['heading_diff'][2]:+.3f}] eq={e['heading_equivalent']} "
          f"lat {e['lateral_diff'][0]:+.4f} [{e['lateral_diff'][1]:+.4f},{e['lateral_diff'][2]:+.4f}] eq={e['lateral_equivalent']}")
for s, d in out["rank_agreement"].items():
    for nk, res in d.items():
        print(s, nk, {k: (round(v["tau"], 2), round(v["p"], 3), [round(c, 2) for c in v.get("ci", [])]) for k, v in res.items()})
for name, d in out["pairwise"].items():
    print("pairwise", name, d["counts"])

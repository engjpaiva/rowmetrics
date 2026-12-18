"""Second round of metric-navigation validity analyses (revision).

Reads results/nav_results.json, results/crdld_summary.json and results/min_overlap.json.
Writes results/nav_validity2.json with:
  * Kendall tau and exact p for every metric x navigation outcome, for the 5-, 7-, 9- and
    10-model sets
  * pairwise decision agreement split into navigation-equivalent and non-equivalent pairs
  * strict failure rates (lateral > 0.5 s or heading > 5 deg) compared with YOLO11s-seg w24
    by an exact McNemar test on discordant images
  * equivalence to YOLO11s-seg w24 under three margin pairs
  * rank agreement of Row-F1 computed with a minimum overlap of 0.3 and 0.5
"""
import json, os, itertools, collections
import numpy as np
from scipy.stats import kendalltau, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
nav = json.load(open(os.path.join(RES, "nav_results.json")))
mo = json.load(open(os.path.join(RES, "min_overlap.json")))
rng = np.random.default_rng(0)

by = collections.defaultdict(dict)
for r in nav:
    by[r["method"]][r["image"]] = r
images = sorted(by["YOLO11s-seg w24"])
REF = "YOLO11s-seg w24"
L5 = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12", "U-Net"]
S7 = L5 + ["SAM-2 box", "SAM-2 pts"]
S9 = S7 + ["YOLO11s-seg w12 e100", "YOLO11s-seg w48 e100"]
S10 = S9 + ["SAM-2 neg"]
BASE8 = S7 + ["ExG+Hough (tuned)"]


def arr(m, k):
    return np.array([np.nan if by[m][i].get(k) is None else by[m][i][k] for i in images], float)


fail = {m: np.array([by[m][i]["fail"] for i in images]) for m in by}
strict = {m: np.array([by[m][i]["fail"] or (by[m][i]["heading"] or 0) > 5 for i in images]) for m in by}
common = np.ones(len(images), bool)
for m in BASE8:
    common &= ~fail[m]
B = rng.integers(0, len(images), size=(2000, len(images)))


def paired(a, b, mask):
    d = np.where(mask & np.isfinite(a) & np.isfinite(b), a - b, np.nan)
    bs = np.array([np.nanmean(d[s]) for s in B])
    return float(np.nanmean(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


out = {"common_n": int(common.sum())}

# 1. failure tests
out["strict_failure"] = {}
for m in S10 + ["ExG+Hough (tuned)", "YOLO11s-seg w24 boxes", "Ceiling boxes", "Ceiling instance 24 px", "Ceiling semantic 24 px"]:
    if m not in by:
        continue
    a, b = strict[m], strict[REF]
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    out["strict_failure"][m] = {"pct": 100 * a.mean(), "lateral_pct": 100 * fail[m].mean(),
                                "worse_only": n10, "better_only": n01, "mcnemar_p": float(p)}

# 2. equivalence under three margins (common images; SAM-neg on its own non-failed common images)
MARGINS = {"strict": (0.25, 0.025), "default": (0.5, 0.05), "loose": (1.0, 0.10)}
out["equivalence"] = {}
for m in S10:
    if m == REF:
        continue
    mask = common & ~fail[m]
    h = paired(arr(m, "heading"), arr(REF, "heading"), mask)
    l = paired(arr(m, "lateral"), arr(REF, "lateral"), mask)
    out["equivalence"][m] = {"heading": h, "lateral": l}
    for name, (hm, lm) in MARGINS.items():
        out["equivalence"][m][name] = bool(-hm < h[1] and h[2] < hm and -lm < l[1] and l[2] < lm
                                           and out["strict_failure"][m]["mcnemar_p"] >= 0.05)

# 3. rank agreement with exact p for several model sets
PER_IMAGE = {"Row-F1": "row_f1", "CRDA": "crda", "Coverage": "coverage", "Pixel IoU": "iou"}


def navq(models, key):
    return np.array([-np.nanmean(np.where(fail[m], np.nan, arr(m, key))) for m in models])


out["rank"] = {}
for sname, models in [("5", L5), ("7", S7), ("9", S9), ("10", S10)]:
    out["rank"][sname] = {}
    for nk in ["heading", "lateral"]:
        y = navq(models, nk)
        res = {}
        for name, k in PER_IMAGE.items():
            x = np.array([np.nanmean(arr(m, k)) for m in models])
            t, p = kendalltau(x, y)
            res[name] = {"tau": float(t), "p": float(p)}
        # strict failure rate as outcome is handled separately
        out["rank"][sname][nk] = res
    # agreement with strict failure rate (lower is better)
    y = -np.array([strict[m].mean() for m in models])
    out["rank"][sname]["strict_failure"] = {
        name: dict(zip(["tau", "p"], map(float, kendalltau([np.nanmean(arr(m, k)) for m in models], y))))
        for name, k in PER_IMAGE.items()}

# 4. Row-F1 with minimum overlap (model-level values from min_overlap.json)
MO_NAMES = {"YOLO11s-seg w24": "YOLO11s-seg w24", "YOLO11n-seg w24": "YOLO11n-seg w24",
            "YOLO11s-seg w48": "YOLO11s-seg w48", "YOLO11s-seg w12": "YOLO11s-seg w12", "U-Net": "U-Net",
            "SAM-2 box": "SAM-2 box", "SAM-2 pts": "SAM-2 pts"}
out["rank_min_overlap"] = {}
for lv in ["0.0", "0.3", "0.5"]:
    out["rank_min_overlap"][lv] = {}
    for sname, models in [("5", L5), ("7", S7)]:
        x = [mo[MO_NAMES[m]][lv]["row_f1"] for m in models]
        out["rank_min_overlap"][lv][sname] = {nk: dict(zip(["tau", "p"], map(float, kendalltau(x, navq(models, nk)))))
                                              for nk in ["heading", "lateral"]}

# 5. pairwise agreement split by navigation equivalence (default margins)
hm, lmg = MARGINS["default"]
out["pairwise_split"] = {}
for name, k in PER_IMAGE.items():
    c = collections.Counter()
    for a, b in itertools.combinations(S7, 2):
        md = paired(arr(a, k), arr(b, k), np.ones(len(images), bool))
        msig = 0 if md[1] <= 0 <= md[2] else int(np.sign(md[0]))
        nd = paired(arr(b, "heading"), arr(a, "heading"), common)
        nsig = 0 if nd[1] <= 0 <= nd[2] else int(np.sign(nd[0]))
        equiv = -hm < nd[1] and nd[2] < hm
        grp = "equivalent" if equiv else "different"
        if msig and nsig == msig:
            cls = "agree"
        elif msig and nsig == -msig:
            cls = "opposite"
        elif msig:
            cls = "metric_only"
        elif nsig:
            cls = "navigation_only"
        else:
            cls = "both_ns"
        c[f"{grp}:{cls}"] += 1
        c[f"{grp}:n"] += 1
    out["pairwise_split"][name] = dict(c)

json.dump(out, open(os.path.join(RES, "nav_validity2.json"), "w"), indent=1)

print("common", out["common_n"])
for m, v in out["strict_failure"].items():
    print(f"{m:24s} strict fail {v['pct']:5.1f}%  vs w24: worse {v['worse_only']:3d} better {v['better_only']:3d} p={v['mcnemar_p']:.3g}")
for m, v in out["equivalence"].items():
    print(f"equiv {m:22s} H {v['heading'][0]:+.3f} [{v['heading'][1]:+.3f},{v['heading'][2]:+.3f}] "
          f"L {v['lateral'][0]:+.4f} | strict {v['strict']} default {v['default']} loose {v['loose']}")
for s, d in out["rank"].items():
    for nk, res in d.items():
        print("rank", s, nk, {k: (round(v['tau'], 2), round(v['p'], 3)) for k, v in res.items()})
for lv, d in out["rank_min_overlap"].items():
    print("Row-F1 mo", lv, {s: {nk: (round(v['tau'], 2), round(v['p'], 3)) for nk, v in dd.items()} for s, dd in d.items()})
for name, c in out["pairwise_split"].items():
    print("pairs", name, dict(sorted(c.items())))

"""Fourth round of metric-navigation analyses (answers to the third independent review).

Reads results/nav_results.json, results/crdld_summary.json, results/nav_sim.json and the CRDLD
predictions in $ROWMETRICS_DATA (for pixel IoU at each model's own label width).
Writes results/nav_validity4.json with:
  1. pixel IoU of every mask model against a reference drawn at its own training label width
     (12, 24 or 48 px), pooled over the 500 test images and per image
  2. Kendall tau between the Table 7 metrics (and own-width pixel IoU) and the navigation outcomes,
     for the six navigation-equivalent YOLO models, 7 and 10 models
  3. pairwise decision agreement over the 7 models with own-width pixel IoU
  4. leave-one-model-out range of every tau of item 2 (7 and 10 models)
  5. image bootstrap (2,000 resamples) of the difference in tau between metrics, for the
     primary outcome (strict-failure rate) and for heading error
  6. wrong-row selections (lateral error > 0.5 s) per model with exact 95% intervals
  7. the full equivalence rule against YOLO11s-seg (24 px) on all 500 images (heading and lateral
     on the images where both models give a line; strict failure on all images)
"""
import os, sys, json, itertools, collections
import numpy as np
from scipy.stats import kendalltau, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
RES = os.path.join(HERE, "..", "results")
import analyze_crdld as A                                   # model paths, gt_mask, pred_mask

nav = json.load(open(os.path.join(RES, "nav_results.json")))
summ = {r["model"]: r for r in json.load(open(os.path.join(RES, "crdld_summary.json")))}
sim = json.load(open(os.path.join(RES, "nav_sim.json")))["results"]
rng = np.random.default_rng(0)

ALIAS = {"U-Net": "U-Net ResNet-34", "SAM-2 box": "SAM-2 (box prompts)", "SAM-2 pts": "SAM-2 (point prompts)",
         "SAM-2 neg": "SAM-2 (negative prompts)"}
WIDTH = {"YOLO11s-seg w12": 12, "YOLO11s-seg w12 e100": 12, "YOLO11s-seg w48": 48, "YOLO11s-seg w48 e100": 48}
by = collections.defaultdict(dict)
for r in nav:
    by[r["method"]][r["image"]] = r
images = sorted(by["YOLO11s-seg w24"])
N = len(images)
REF = "YOLO11s-seg w24"
EQ6 = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12",
       "YOLO11s-seg w12 e100", "YOLO11s-seg w48 e100"]
S7 = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12", "U-Net", "SAM-2 box", "SAM-2 pts"]
S10 = S7 + ["YOLO11s-seg w12 e100", "YOLO11s-seg w48 e100", "SAM-2 neg"]
BASE8 = S7 + ["ExG+Hough (tuned)"]
HM, LM, FM = 0.5, 0.05, 0.025


def arr(m, k):
    return np.array([np.nan if by[m][i].get(k) is None else by[m][i][k] for i in images], float)


fail = {m: np.array([by[m][i]["fail"] for i in images]) for m in by}
strict = {m: np.array([by[m][i]["fail"] or (by[m][i]["heading"] or 0) > 5 for i in images], float) for m in by}
common = np.ones(N, bool)
for m in BASE8:
    common &= ~fail[m]
B = rng.integers(0, N, size=(2000, N))      # same resamples as nav_validity3.py


def paired(a, b, mask):
    d = np.where(mask & np.isfinite(a) & np.isfinite(b), a - b, np.nan)
    bs = np.array([np.nanmean(d[s]) for s in B])
    return float(np.nanmean(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fdiff(a, b):
    d = strict[a] - strict[b]
    bs = d[B].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mcnemar(a, b):
    x, y = strict[a].astype(bool), strict[b].astype(bool)
    n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
    return float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0


def nav_compare(a, b, mask=None):
    mask = common & ~fail[a] & ~fail[b] if mask is None else mask
    return {"heading": paired(arr(a, "heading"), arr(b, "heading"), mask),
            "lateral": paired(arr(a, "lateral"), arr(b, "lateral"), mask),
            "strict_fail": fdiff(a, b), "mcnemar_p": mcnemar(a, b)}


def within(ci, m):
    return -m < ci[1] and ci[2] < m


out = {}

# 1. own-width pixel IoU
labels = {k: v for k, v in A.load_label_zips(A.LAB).items() if k[1] == "test"}
gt = {w: {f"{c}__{s}": A.gt_mask(lm, w) for (c, _, s), lm in labels.items()} for w in (12, 24, 48)}
own_iou, own_iou_img = {}, {}
for m in S10:
    d, fmt = A.MODELS[ALIAS.get(m, m)][:2]
    w = WIDTH.get(m, 24)
    inter = union = 0
    per = {}
    for (c, _, s), lm in labels.items():
        key = f"{c}__{s}"
        pm = A.pred_mask(fmt, d, key, lm["imageWidth"], lm["imageHeight"])
        g = gt[w][key]
        i, u = int((pm & g).sum()), int((pm | g).sum())
        inter += i; union += u
        per[key] = i / u if u else np.nan
    own_iou[m] = inter / union
    own_iou_img[m] = np.array([per[i] for i in images], float)
    print(f"own-width IoU {m:22s} width {w:2d}: {own_iou[m]:.3f}  (24-px reference: {summ[ALIAS.get(m, m)]['pixel_iou']:.3f})", flush=True)
out["own_width_pixel_iou"] = {m: {"width_px": WIDTH.get(m, 24), "pixel_iou": own_iou[m],
                                  "pixel_iou_24px_reference": summ[ALIAS.get(m, m)]["pixel_iou"]} for m in S10}

# 2. rank agreement
METRICS = {"Row-F1": lambda m: summ[ALIAS.get(m, m)]["row_f1"], "CRDA": lambda m: summ[ALIAS.get(m, m)]["crda"],
           "Coverage": lambda m: summ[ALIAS.get(m, m)]["coverage"],
           "Pixel IoU (24-px reference)": lambda m: summ[ALIAS.get(m, m)]["pixel_iou"],
           "Pixel IoU (own width)": lambda m: own_iou[m]}


def navq(models, key):
    return np.array([-np.nanmean(np.where(fail[m], np.nan, arr(m, key))) for m in models])


OUTCOMES = {
    "strict_failure": lambda ms: -np.array([strict[m].mean() for m in ms]),
    "heading": lambda ms: navq(ms, "heading"),
    "lateral": lambda ms: navq(ms, "lateral"),
    "sim_held_rms": lambda ms: -np.array([sim[m]["held_1s"]["rms_cm"] for m in ms]),
    "sim_indep_rms": lambda ms: -np.array([sim[m]["independent"]["rms_cm"] for m in ms]),
}
SETS = {"eq6": EQ6, "7": S7, "10": S10}
out["rank"], out["leave_one_out"] = {}, {}
for sname, models in SETS.items():
    out["rank"][sname], out["leave_one_out"][sname] = {}, {}
    for oname, f in OUTCOMES.items():
        y = f(models)
        out["rank"][sname][oname], out["leave_one_out"][sname][oname] = {}, {}
        for name, g in METRICS.items():
            x = [g(m) for m in models]
            t, p = kendalltau(x, y)
            out["rank"][sname][oname][name] = {"tau": float(t), "p": float(p)}
            # 4. leave one model out
            loo = {}
            for k, m in enumerate(models):
                keep = [j for j in range(len(models)) if j != k]
                loo[m] = float(kendalltau([x[j] for j in keep], y[keep])[0])
            out["leave_one_out"][sname][oname][name] = {"min": min(loo.values()), "max": max(loo.values()),
                                                        "drop_giving_min": min(loo, key=loo.get), "all": loo}

# 3. pairwise agreement with own-width per-image IoU (same rule as nav_validity3.py)
pairs = []
for a, b in itertools.combinations(S7, 2):
    c = nav_compare(b, a)
    different = not (within(c["heading"], HM) and within(c["lateral"], LM) and within(c["strict_fail"], FM))
    if not (c["heading"][1] <= 0 <= c["heading"][2]):
        direction = int(np.sign(c["heading"][0]))
    elif c["mcnemar_p"] < 0.05:
        direction = int(np.sign(c["strict_fail"][0]))
    else:
        direction = 0
    pairs.append((a, b, different, direction))
cnt = collections.Counter()
for a, b, diff, direction in pairs:
    md = paired(own_iou_img[a], own_iou_img[b], np.ones(N, bool))
    msig = 0 if md[1] <= 0 <= md[2] else int(np.sign(md[0]))
    grp = "different" if diff else "equivalent"
    cls = ("agree" if msig == direction else "opposite") if msig and direction else \
          ("metric_only" if msig else ("navigation_only" if direction else "both_ns"))
    cnt[f"{grp}:{cls}"] += 1
    cnt[f"{grp}:n"] += 1
out["pairwise_own_width_iou"] = dict(sorted(cnt.items()))

# 5. image bootstrap of tau differences (per-image means; heading over images with a line)
PI = {"Row-F1": lambda m: arr(m, "row_f1"), "CRDA": lambda m: arr(m, "crda"), "Coverage": lambda m: arr(m, "coverage"),
      "Pixel IoU (24-px reference)": lambda m: arr(m, "iou"), "Pixel IoU (own width)": lambda m: own_iou_img[m]}
COMPARE = [("CRDA", "Pixel IoU (own width)"), ("Coverage", "Pixel IoU (own width)"),
           ("CRDA", "Pixel IoU (24-px reference)"), ("CRDA", "Row-F1"), ("Coverage", "Row-F1")]
out["tau_difference_bootstrap"] = {}
for sname in ["7", "10"]:
    models = SETS[sname]
    X = {name: np.array([g(m) for m in models]) for name, g in PI.items()}          # models x images
    H = np.array([np.where(fail[m], np.nan, arr(m, "heading")) for m in models])
    F = np.array([strict[m] for m in models])
    res = {}
    for oname in ["strict_failure", "heading"]:
        taus = collections.defaultdict(list)
        for s in B:
            y = -np.nanmean(H[:, s], 1) if oname == "heading" else -F[:, s].mean(1)
            for name in PI:
                taus[name].append(kendalltau(np.nanmean(X[name][:, s], 1), y)[0])
        y0 = -np.nanmean(H, 1) if oname == "heading" else -F.mean(1)
        res[oname] = {"tau": {name: {"tau": float(kendalltau(np.nanmean(X[name], 1), y0)[0]),
                                     "ci95": [float(np.nanpercentile(taus[name], 2.5)), float(np.nanpercentile(taus[name], 97.5))]}
                              for name in PI}}
        for a, b in COMPARE:
            d = np.array(taus[a]) - np.array(taus[b])
            t0 = kendalltau(np.nanmean(X[a], 1), y0)[0] - kendalltau(np.nanmean(X[b], 1), y0)[0]
            res[oname][f"{a} minus {b}"] = {"diff": float(t0), "ci95": [float(np.nanpercentile(d, 2.5)),
                                                                       float(np.nanpercentile(d, 97.5))]}
    out["tau_difference_bootstrap"][sname] = res

# 6. wrong-row selections
out["wrong_row"] = {}
for m in S10:
    k = int((arr(m, "lateral") > 0.5).sum())
    ci = binomtest(k, N).proportion_ci(method="exact")
    out["wrong_row"][m] = {"images": k, "n": N, "pct_ci95": [100 * ci.low, 100 * ci.high]}

# 7. equivalence on all images
out["vs_w24_all_images"] = {}
for m in S10:
    if m == REF:
        continue
    both = ~fail[m] & ~fail[REF]
    c = nav_compare(m, REF, both)
    c["n_both"] = int(both.sum())
    c["equivalent"] = bool(within(c["heading"], HM) and within(c["lateral"], LM) and within(c["strict_fail"], FM))
    out["vs_w24_all_images"][m] = c

json.dump(out, open(os.path.join(RES, "nav_validity4.json"), "w"), indent=1)

for s, d in out["rank"].items():
    for o, r in d.items():
        print("rank", s, o, {k: (round(v["tau"], 2), round(v["p"], 3)) for k, v in r.items()})
for s, d in out["leave_one_out"].items():
    for o in ["strict_failure", "heading"]:
        print("loo", s, o, {k: (round(v["min"], 2), round(v["max"], 2), v["drop_giving_min"]) for k, v in d[o].items()})
print("pairwise own-width IoU", out["pairwise_own_width_iou"])
for s, d in out["tau_difference_bootstrap"].items():
    for o, r in d.items():
        print("tau diff", s, o, {k: (round(v["diff"], 2), [round(x, 2) for x in v["ci95"]]) for k, v in r.items() if k != "tau"})
print("wrong row", {m: (v["images"], [round(x, 2) for x in v["pct_ci95"]]) for m, v in out["wrong_row"].items()})
for m, c in out["vs_w24_all_images"].items():
    print(f"all-images {m:22s} n {c['n_both']} H {c['heading'][0]:+.3f} [{c['heading'][1]:+.3f},{c['heading'][2]:+.3f}] "
          f"L {c['lateral'][0]:+.4f} [{c['lateral'][1]:+.4f},{c['lateral'][2]:+.4f}] "
          f"F {100*c['strict_fail'][0]:+.1f} [{100*c['strict_fail'][1]:+.1f},{100*c['strict_fail'][2]:+.1f}] equiv={c['equivalent']}")

"""Third round of metric-navigation analyses (second revision).

Reads results/nav_results.json, results/crdld_summary.json and results/min_overlap.json.
Writes results/nav_validity3.json with:
  1. strict-failure differences to YOLO11s-seg w24 with 95% paired-bootstrap intervals
  2. a full equivalence rule (heading and lateral intervals within the margins AND
     strict-failure difference interval within +/- 2.5 percentage points)
  3. Kendall tau (exact p) between the dataset-level metric values reported in Table 7
     (Row-F1 micro-averaged, CRDA, coverage, pooled pixel IoU) and navigation outcomes,
     for the six navigation-equivalent YOLO models, 7 and 10 models
  4. pairwise decision agreement over the 7 models, with pairs classed as navigation-
     different when heading, lateral or strict-failure differ beyond the margins
  5. sensitivity of the U-Net vs YOLO11s-seg comparison to the common image set
  6. closed-loop simulation variants: coupled error signs, heading error scaled by 0.5 and 2,
     with Clopper-Pearson intervals on the share of runs that leave the row
"""
import json, os, itertools, collections, importlib.util
import numpy as np
from scipy.stats import kendalltau, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
nav = json.load(open(os.path.join(RES, "nav_results.json")))
summ = {r["model"]: r for r in json.load(open(os.path.join(RES, "crdld_summary.json")))}
rng = np.random.default_rng(0)

ALIAS = {"U-Net": "U-Net ResNet-34", "SAM-2 box": "SAM-2 (box prompts)", "SAM-2 pts": "SAM-2 (point prompts)",
         "SAM-2 neg": "SAM-2 (negative prompts)"}
by = collections.defaultdict(dict)
for r in nav:
    by[r["method"]][r["image"]] = r
images = sorted(by["YOLO11s-seg w24"])
REF = "YOLO11s-seg w24"
EQ6 = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12",
       "YOLO11s-seg w12 e100", "YOLO11s-seg w48 e100"]
S7 = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12", "U-Net", "SAM-2 box", "SAM-2 pts"]
S10 = S7 + ["YOLO11s-seg w12 e100", "YOLO11s-seg w48 e100", "SAM-2 neg"]
BASE8 = S7 + ["ExG+Hough (tuned)"]
HM, LM, FM = 0.5, 0.05, 0.025          # heading (deg), lateral (fraction of s), strict-failure rate


def arr(m, k):
    return np.array([np.nan if by[m][i].get(k) is None else by[m][i][k] for i in images], float)


fail = {m: np.array([by[m][i]["fail"] for i in images]) for m in by}
strict = {m: np.array([by[m][i]["fail"] or (by[m][i]["heading"] or 0) > 5 for i in images], float) for m in by}
common = np.ones(len(images), bool)
for m in BASE8:
    common &= ~fail[m]
B = rng.integers(0, len(images), size=(2000, len(images)))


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
    """a minus b: heading, lateral (non-failed common images), strict-failure difference."""
    mask = common & ~fail[a] & ~fail[b] if mask is None else mask
    return {"heading": paired(arr(a, "heading"), arr(b, "heading"), mask),
            "lateral": paired(arr(a, "lateral"), arr(b, "lateral"), mask),
            "strict_fail": fdiff(a, b), "mcnemar_p": mcnemar(a, b)}


def within(ci, m):
    return -m < ci[1] and ci[2] < m


out = {}
# 1-2. failure differences and the full equivalence rule
out["vs_w24"] = {}
for m in S10:
    if m == REF:
        continue
    c = nav_compare(m, REF)
    c["equivalent"] = bool(within(c["heading"], HM) and within(c["lateral"], LM) and within(c["strict_fail"], FM))
    out["vs_w24"][m] = c

# 3. rank agreement with Table 7 values
TABLE7 = {"Row-F1": "row_f1", "CRDA": "crda", "Coverage": "coverage", "Pixel IoU": "pixel_iou"}


def metric(m, k):
    return summ[ALIAS.get(m, m)][k]


def navq(models, key):
    return np.array([-np.nanmean(np.where(fail[m], np.nan, arr(m, key))) for m in models])


spec = importlib.util.spec_from_file_location("nav_sim", os.path.join(HERE, "nav_sim.py"))
sim_mod = importlib.util.module_from_spec(spec)
_dump = json.dump
json.dump = lambda *a, **k: None          # import nav_sim without overwriting its results file
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(sim_mod)
json.dump = _dump
sim_base = sim_mod.out

outcomes = {
    "heading": lambda ms: navq(ms, "heading"),
    "lateral": lambda ms: navq(ms, "lateral"),
    "strict_failure": lambda ms: -np.array([strict[m].mean() for m in ms]),
    "sim_held_rms": lambda ms: -np.array([sim_base[m]["held_1s"]["rms_cm"] for m in ms]),
    "sim_indep_rms": lambda ms: -np.array([sim_base[m]["independent"]["rms_cm"] for m in ms]),
}
out["rank"] = {}
for sname, models in [("eq6", EQ6), ("7", S7), ("10", S10)]:
    out["rank"][sname] = {}
    for oname, f in outcomes.items():
        y = f(models)
        out["rank"][sname][oname] = {}
        for name, k in TABLE7.items():
            t, p = kendalltau([metric(m, k) for m in models], y)
            out["rank"][sname][oname][name] = {"tau": float(t), "p": float(p)}

# 4. pairwise agreement over the 7 models with the full rule
PER_IMAGE = {"Row-F1": "row_f1", "CRDA": "crda", "Coverage": "coverage", "Pixel IoU": "iou"}
pairs = []
for a, b in itertools.combinations(S7, 2):
    c = nav_compare(b, a)                                  # positive = b navigates worse
    different = not (within(c["heading"], HM) and within(c["lateral"], LM) and within(c["strict_fail"], FM))
    # direction: a is better (+1) if b has the larger heading error (significant) or, failing that,
    # significantly more strict failures
    if not (c["heading"][1] <= 0 <= c["heading"][2]):
        direction = int(np.sign(c["heading"][0]))
    elif c["mcnemar_p"] < 0.05:
        direction = int(np.sign(c["strict_fail"][0]))
    else:
        direction = 0
    pairs.append((a, b, different, direction))
out["pairs_different"] = [[a, b, d] for a, b, diff, d in pairs if diff]
out["pairwise"] = {}
for name, k in PER_IMAGE.items():
    cnt = collections.Counter()
    for a, b, diff, direction in pairs:
        md = paired(arr(a, k), arr(b, k), np.ones(len(images), bool))   # a minus b: + means a scores higher
        msig = 0 if md[1] <= 0 <= md[2] else int(np.sign(md[0]))
        grp = "different" if diff else "equivalent"
        if msig and direction and msig == direction:
            cls = "agree"
        elif msig and direction and msig == -direction:
            cls = "opposite"
        elif msig:
            cls = "metric_only"
        elif direction:
            cls = "navigation_only"
        else:
            cls = "both_ns"
        cnt[f"{grp}:{cls}"] += 1
        cnt[f"{grp}:n"] += 1
    out["pairwise"][name] = dict(sorted(cnt.items()))

# 5. U-Net vs w24 on all images where both succeed (not only the common set)
both = ~fail["U-Net"] & ~fail[REF]
out["unet_all_images"] = {"n": int(both.sum()), **nav_compare("U-Net", REF, both)}
out["unet_common"] = {"n": int((common & both).sum()), **nav_compare("U-Net", REF)}


# 6. simulation variants and Clopper-Pearson intervals
def simulate(method, hold, couple=False, hscale=1.0, seed=0):
    S, V, DT, LD, WMAX, LENGTH, RUNS = sim_mod.S, sim_mod.V, sim_mod.DT, sim_mod.LD, sim_mod.WMAX, sim_mod.LENGTH, sim_mod.RUNS
    r = np.random.default_rng(seed)
    E = np.array(sim_mod.err[method])
    e = np.zeros(RUNS); psi = np.zeros(RUNS); w = np.zeros(RUNS)
    track, dep, outside = [], np.zeros(RUNS), np.zeros(RUNS, bool)
    for k in range(int(LENGTH / (V * DT))):
        if k % hold == 0:
            idx = r.integers(0, len(E), RUNS)
            eh, el = E[idx, 0] * hscale, E[idx, 1]
            sh = r.choice([-1, 1], RUNS)
            sl = sh if couple else r.choice([-1, 1], RUNS)
        seen = np.isfinite(eh)
        e_p = e + np.where(seen, sl * el, 0)
        psi_p = psi + np.where(seen, sh * eh, 0)
        xr = LD * np.cos(psi_p) + e_p * np.sin(psi_p)
        yr = -LD * np.sin(psi_p) - e_p * np.cos(psi_p)
        w = np.where(seen, np.clip(V * 2 * np.sin(np.arctan2(yr, xr)) / LD, -WMAX, WMAX), w)
        psi = psi + w * DT
        e = e + V * np.sin(psi) * DT
        track.append(e.copy())
        now = np.abs(e) > S / 2
        dep += now & ~outside
        outside = now
    T = np.abs(np.array(track))
    n_dep = int((dep > 0).sum())
    ci = binomtest(n_dep, RUNS).proportion_ci(method="exact")
    return {"rms_cm": float(100 * np.sqrt((T ** 2).mean())), "runs_with_departure": n_dep, "runs": RUNS,
            "departure_pct_ci": [100 * ci.low, 100 * ci.high]}


SIMM = S10 + ["ExG+Hough (tuned)", "YOLO11s-seg w24 boxes", "Ceiling instance 24 px", "Ceiling semantic 24 px", "Ceiling boxes"]
VARIANTS = {"base": {}, "coupled_signs": {"couple": True}, "heading_x0.5": {"hscale": 0.5}, "heading_x2": {"hscale": 2.0}}
out["sim"] = {v: {m: simulate(m, 10, **kw) for m in SIMM} for v, kw in VARIANTS.items()}
out["sim_rank"] = {}
for v in VARIANTS:
    out["sim_rank"][v] = {}
    for sname, models in [("7", S7), ("10", S10)]:
        y = -np.array([out["sim"][v][m]["rms_cm"] for m in models])
        out["sim_rank"][v][sname] = {name: float(kendalltau([metric(m, k) for m in models], y)[0]) for name, k in TABLE7.items()}
out["wrong_row_images"] = {m: int((arr(m, "lateral") > 0.5).sum()) for m in EQ6 + ["U-Net"]}

json.dump(out, open(os.path.join(RES, "nav_validity3.json"), "w"), indent=1)

for m, c in out["vs_w24"].items():
    print(f"{m:22s} H {c['heading'][0]:+.3f} [{c['heading'][1]:+.3f},{c['heading'][2]:+.3f}] "
          f"L {c['lateral'][0]:+.4f} [{c['lateral'][1]:+.4f},{c['lateral'][2]:+.4f}] "
          f"F {100*c['strict_fail'][0]:+.1f} [{100*c['strict_fail'][1]:+.1f},{100*c['strict_fail'][2]:+.1f}] pp "
          f"McN p={c['mcnemar_p']:.3g} equiv={c['equivalent']}")
for s, d in out["rank"].items():
    for o, res in d.items():
        print("rank", s, o, {k: (round(v["tau"], 2), round(v["p"], 3)) for k, v in res.items()})
print("different pairs", len(out["pairs_different"]), out["pairs_different"])
for name, c in out["pairwise"].items():
    print("pairs", name, c)
print("unet all", out["unet_all_images"]["n"], out["unet_all_images"]["heading"], out["unet_all_images"]["strict_fail"])
print("unet common", out["unet_common"]["n"], out["unet_common"]["heading"])
for v, d in out["sim"].items():
    print("sim", v, {m: (round(x["rms_cm"], 2), x["runs_with_departure"], [round(c, 1) for c in x["departure_pct_ci"]]) for m, x in d.items()})
for v, d in out["sim_rank"].items():
    print("sim rank", v, {s: {k: round(t, 2) for k, t in dd.items()} for s, dd in d.items()})
print("wrong-row images", out["wrong_row_images"])

"""Navigation-line error with a line extracted independently of the row-level protocol.

Addresses the circularity of nav_eval.py, whose navigation line is fitted to the centreline that
the protocol extracts (the same centreline that CRDA and coverage measure). Here the line is fitted
directly to the raw prediction pixels, as a simple row-following pipeline would do, with no
centreline extraction, no grouping, no scanline tracking and no matching:

  * instance masks (YOLO11-seg, SAM 2): every instance is a candidate row;
  * semantic masks (U-Net): every 8-connected component is a candidate row;
  * candidates are cut to the lower half of the image (the near field a robot steers on) and
    must keep at least 300 pixels there;
  * a line x = a + b*y is fitted by least squares to the candidate's pixels in that region;
  * the candidate whose line is closest to the image centre at the bottom edge is the
    navigation row (the same selection rule as for the reference).

The reference line, the errors, the failure criteria and the common image set are those of
nav_eval.py. Output: results/nav_independent.json (per-image errors) and printed summaries.
The ExG + Hough pipeline outputs lines, which are used as they are.
"""
import os, sys, json, collections, itertools, contextlib, io
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import kendalltau, binomtest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
DATA = os.environ.get("ROWMETRICS_DATA", "data")
RES = HERE.parent / "results"
import eval_crdld as E  # noqa: E402
import nav_eval as N  # noqa: E402
from crdld_to_yoloseg import load_label_zips  # noqa: E402
from rowmetrics import local_spacing, rows_from_polylines  # noqa: E402

METHODS = {k: v for k, v in N.METHODS.items()}
MIN_PIX = 300


def candidates(fmt, d, key, W, H):
    if fmt == "yoloseg":
        lab = E.pred_instance_mask(d / f"{key}.txt", W, H, 0.25)
        ids = [i for i in np.unique(lab) if i > 0]
        comps = [lab == i for i in ids]
    elif fmt == "semantic":
        f = d / f"{key}.png"
        if not f.exists():
            return []
        m = np.array(Image.open(f).convert("L").resize((W, H), Image.NEAREST)) > 127
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        comps = [lab == i for i in range(1, n + 1)]
    else:                                    # lines: use the method's own lines
        rows = E.predicted_rows(fmt, d, key, W, H, 0.25)
        return [N.fit(r) for r in rows if len(r) >= 20]
    lines = []
    for c in comps:
        c = c.copy(); c[: H // 2] = False
        ys, xs = np.nonzero(c)
        if len(ys) < MIN_PIX or ys.max() - ys.min() < 20:
            continue
        b, a = np.polyfit(ys, xs, 1)
        lines.append((a, b))
    return lines


def run(name):
    d, fmt = METHODS[name]
    d = Path(d)
    labels = {k: v for k, v in load_label_zips(N.LAB).items() if k[1] == "test"}
    out = []
    for (crop, _, stem), lm in sorted(labels.items()):
        W, H = lm["imageWidth"], lm["imageHeight"]
        ref = [r for r in rows_from_polylines([s["points"] for s in lm["shapes"]]) if len(r) > 10]
        if len(ref) < 2:
            continue
        key = f"{crop}__{stem}"
        s_bot = float(local_spacing(ref).at(np.array([H - 1]))[0])
        cr = N.central(ref, W, H)
        cands = candidates(fmt, d, key, W, H)
        if not cands:
            head, lat, fail = np.nan, np.nan, True
        else:
            a, b = min(cands, key=lambda l: abs(l[0] + l[1] * (H - 1) - W / 2))
            head = abs(np.degrees(np.arctan(b) - np.arctan(cr[1])))
            lat = abs((a + b * (H - 1)) - (cr[0] + cr[1] * (H - 1))) / s_bot
            fail = lat > 0.5
        out.append(dict(method=name, image=key, heading=head, lateral=lat, fail=bool(fail)))
    return out


def analyse(rows):
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["method"]][r["image"]] = r
    images = sorted(by["YOLO11s-seg w24"])
    old = json.load(open(RES / "nav_results.json"))
    oby = collections.defaultdict(dict)
    for r in old:
        oby[r["method"]][r["image"]] = r
    summ = {r["model"]: r for r in json.load(open(RES / "crdld_summary.json"))}
    ALIAS = {"U-Net": "U-Net ResNet-34", "SAM-2 box": "SAM-2 (box prompts)", "SAM-2 pts": "SAM-2 (point prompts)",
             "SAM-2 neg": "SAM-2 (negative prompts)"}
    S7 = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12", "U-Net", "SAM-2 box", "SAM-2 pts"]
    S10 = S7 + ["YOLO11s-seg w12 e100", "YOLO11s-seg w48 e100", "SAM-2 neg"]
    BASE8 = S7 + ["ExG+Hough (tuned)"]
    fail = {m: np.array([by[m][i]["fail"] for i in images]) for m in by}
    strict = {m: np.array([by[m][i]["fail"] or (by[m][i]["heading"] or 0) > 5 for i in images], float) for m in by}
    arr = lambda m, k: np.array([np.nan if by[m][i][k] is None else by[m][i][k] for i in images], float)
    common = np.ones(len(images), bool)
    for m in BASE8:
        common &= ~fail[m]
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(images), size=(2000, len(images)))

    def paired(a, b, mask):
        dd = np.where(mask & np.isfinite(a) & np.isfinite(b), a - b, np.nan)
        bs = np.array([np.nanmean(dd[s]) for s in B])
        return float(np.nanmean(dd)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def fdiff(a, b):
        dd = strict[a] - strict[b]; bs = dd[B].mean(1)
        return float(dd.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def mcn(a, b):
        x, y = strict[a].astype(bool), strict[b].astype(bool)
        n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
        return float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0

    within = lambda ci, m: -m < ci[1] and ci[2] < m
    out = {"common_n": int(common.sum()), "per_method": {}, "vs_w24": {}, "rank": {}, "pairs": {}}
    for m in METHODS:
        h = arr(m, "heading"); l = arr(m, "lateral")
        ok = common & ~fail[m]
        # agreement with the protocol-based line on the same images
        oh = np.array([oby[m][i]["heading"] if oby[m][i]["heading"] is not None else np.nan for i in images], float)
        out["per_method"][m] = {"fail_pct": 100 * fail[m].mean(), "strict_pct": 100 * strict[m].mean(),
                                "heading_median": float(np.nanmedian(h[ok])), "heading_mean": float(np.nanmean(h[ok])),
                                "lateral_median": float(np.nanmedian(l[ok])),
                                "heading_vs_protocol_spearman": float(
                                    __import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(h[ok], oh[ok], nan_policy="omit")[0])}
    REF = "YOLO11s-seg w24"
    for m in S10:
        if m == REF:
            continue
        mask = common & ~fail[m] & ~fail[REF]
        c = {"heading": paired(arr(m, "heading"), arr(REF, "heading"), mask),
             "lateral": paired(arr(m, "lateral"), arr(REF, "lateral"), mask),
             "strict_fail": fdiff(m, REF), "mcnemar_p": mcn(m, REF)}
        c["equivalent"] = bool(within(c["heading"], 0.5) and within(c["lateral"], 0.05) and within(c["strict_fail"], 0.025))
        out["vs_w24"][m] = c
    T7 = {"Row-F1": "row_f1", "CRDA": "crda", "Coverage": "coverage", "Pixel IoU": "pixel_iou"}
    navq = lambda ms, k: np.array([-np.nanmean(np.where(fail[m] | ~common, np.nan, arr(m, k))) for m in ms])
    for sname, ms in [("7", S7), ("10", S10)]:
        out["rank"][sname] = {}
        for oname, y in [("heading", navq(ms, "heading")), ("lateral", navq(ms, "lateral")),
                         ("strict_failure", -np.array([strict[m].mean() for m in ms]))]:
            out["rank"][sname][oname] = {n: dict(zip(["tau", "p"], map(float, kendalltau(
                [summ[ALIAS.get(m, m)][k] for m in ms], y)))) for n, k in T7.items()}
    PI = {"Row-F1": "row_f1", "CRDA": "crda", "Coverage": "coverage", "Pixel IoU": "iou"}
    oarr = lambda m, k: np.array([np.nan if oby[m][i].get(k) is None else oby[m][i][k] for i in images], float)
    pairs = []
    for a, b in itertools.combinations(S7, 2):
        mask = common & ~fail[a] & ~fail[b]
        h = paired(arr(b, "heading"), arr(a, "heading"), mask)
        l = paired(arr(b, "lateral"), arr(a, "lateral"), mask)
        f = fdiff(b, a)
        diff = not (within(h, 0.5) and within(l, 0.05) and within(f, 0.025))
        if not (h[1] <= 0 <= h[2]):
            direc = int(np.sign(h[0]))
        elif mcn(b, a) < 0.05:
            direc = int(np.sign(f[0]))
        else:
            direc = 0
        pairs.append((a, b, diff, direc))
    out["pairs_different"] = [[a, b, d] for a, b, diff, d in pairs if diff]
    for n, k in PI.items():
        cnt = collections.Counter()
        for a, b, diff, direc in pairs:
            md = paired(oarr(a, k), oarr(b, k), np.ones(len(images), bool))
            ms = 0 if md[1] <= 0 <= md[2] else int(np.sign(md[0]))
            g = "different" if diff else "equivalent"
            cls = ("agree" if ms and direc and ms == direc else "opposite" if ms and direc else
                   "metric_only" if ms else "navigation_only" if direc else "both_ns")
            cnt[f"{g}:{cls}"] += 1; cnt[f"{g}:n"] += 1
        out["pairs"][n] = dict(sorted(cnt.items()))
    return out


if __name__ == "__main__":
    with contextlib.redirect_stderr(io.StringIO()), Pool(2) as p:
        res = p.map(run, list(METHODS))
    rows = [r for part in res for r in part]
    out = analyse(rows)
    json.dump({"per_image": rows, "summary": out}, open(RES / "nav_independent.json", "w"), default=float, indent=0)
    print("common images", out["common_n"])
    for m, v in out["per_method"].items():
        print(f"{m:22s} fail {v['fail_pct']:5.1f} strict {v['strict_pct']:5.1f} H med {v['heading_median']:.2f} "
              f"mean {v['heading_mean']:.2f} L med {v['lateral_median']:.3f} rho(protocol) {v['heading_vs_protocol_spearman']:.2f}")
    for m, c in out["vs_w24"].items():
        print(f"vs w24 {m:22s} H {c['heading'][0]:+.3f} [{c['heading'][1]:+.3f},{c['heading'][2]:+.3f}] "
              f"F {100*c['strict_fail'][0]:+.1f} [{100*c['strict_fail'][1]:+.1f},{100*c['strict_fail'][2]:+.1f}] p={c['mcnemar_p']:.3g} eq={c['equivalent']}")
    for s, d in out["rank"].items():
        for o, r in d.items():
            print("rank", s, o, {k: (round(v["tau"], 2), round(v["p"], 3)) for k, v in r.items()})
    print("different pairs", len(out["pairs_different"]), out["pairs_different"])
    for n, c in out["pairs"].items():
        print("pairs", n, c)

"""Detectors trained on CRDLD, run on real robot sequences (Rosario dataset, sequences 03 and 04).

Pire et al. (2019) recorded a weeding robot driving along soybean rows with a forward-looking
ZED camera (672 x 376 px) and GPS-RTK ground truth. The predictions were produced with
notebooks/colab_rowdetr_rosario.py (left camera, every third frame, 5 Hz). No row annotations
exist, so each detector is judged by how its navigation line behaves on the robot's straight
runs, against the robot's measured heading:

  availability  share of straight-run frames with a central row;
  switches      jumps of the central row's bottom intercept by more than half the row spacing
                between consecutive frames (wrong-row selections), per 100 m travelled;
  jitter        median absolute change of the line angle between consecutive frames (0.2 s);
  tracking      Pearson r between the line angle in the image and the robot's heading relative
                to the row (from GPS-RTK), after removing each straight run's mean.

Straight runs: |yaw rate| < 5 deg/s and speed > 0.2 m/s over a centred 2-s window, at least 10 s
long; the row bearing is the principal direction of the run's positions. The row spacing in the
image is the median gap between adjacent rows at the bottom edge in the YOLO11s-seg (24 px)
predictions of that sequence, used for every method. Lines come from the row-level protocol
(nav_eval.central) and, as a check, from the protocol-independent fit of nav_independent.py.
Writes results/rosario.json.
"""
import os, sys, json, glob
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau, pearsonr

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import eval_crdld as E  # noqa: E402
import nav_eval as N  # noqa: E402
import nav_independent as NI  # noqa: E402

DATA = Path(os.environ.get("ROWMETRICS_DATA", "data")) / "rosario" / "preds_rosario"
RES = HERE.parent / "results"
W, H = 672, 376
SEQS = ["03", "04"]
METHODS = {"YOLO11s-seg w24": ("s_w24", "yoloseg"), "YOLO11n-seg w24": ("n_w24", "yoloseg"),
           "YOLO11s-seg w48": ("s_w48", "yoloseg"), "YOLO11s-seg w12": ("s_w12", "yoloseg"),
           "YOLO11s-seg w12 e100": ("s_w12_e100", "yoloseg"), "YOLO11s-seg w48 e100": ("s_w48_e100", "yoloseg"),
           "U-Net": ("unet", "semantic"), "SAM-2 box": ("sam2_box", "yoloseg"),
           "SAM-2 pts": ("sam2_pts", "yoloseg"), "SAM-2 neg": ("sam2_neg", "yoloseg")}
if (DATA / "rowdetr").exists():
    METHODS["RowDetr"] = ("rowdetr", "lines")
ALIAS = {"U-Net": "U-Net ResNet-34", "SAM-2 box": "SAM-2 (box prompts)", "SAM-2 pts": "SAM-2 (point prompts)",
         "SAM-2 neg": "SAM-2 (negative prompts)"}


def ground_truth(seq):
    g = np.loadtxt(DATA / f"sequence{seq}_gt.txt")
    t, x, y = g[:, 0], g[:, 1], g[:, 2]
    head, rate, speed = (np.full(len(t), np.nan) for _ in range(3))
    for i in range(len(t)):
        j0, j1 = np.searchsorted(t, t[i] - 1.0), min(np.searchsorted(t, t[i] + 1.0), len(t) - 1)
        if j1 <= j0:
            continue
        dx, dy, dt = x[j1] - x[j0], y[j1] - y[j0], t[j1] - t[j0]
        head[i] = np.degrees(np.arctan2(dy, dx)); speed[i] = np.hypot(dx, dy) / dt
    uh = np.degrees(np.unwrap(np.radians(np.nan_to_num(head))))
    for i in range(len(t)):
        j0, j1 = np.searchsorted(t, t[i] - 1.0), min(np.searchsorted(t, t[i] + 1.0), len(t) - 1)
        if j1 > j0:
            rate[i] = (uh[j1] - uh[j0]) / (t[j1] - t[j0])
    straight = (np.abs(rate) < 5) & (speed > 0.2)
    seg = np.zeros(len(t), int); k = 0
    i = 0
    while i < len(t):
        if straight[i]:
            j = i
            while j + 1 < len(t) and straight[j + 1]:
                j += 1
            if t[j] - t[i] >= 10:
                k += 1; seg[i:j + 1] = k
            i = j + 1
        else:
            i += 1
    rel = np.full(len(t), np.nan)
    for s in range(1, k + 1):
        m = seg == s
        P = np.c_[x[m], y[m]]; P = P - P.mean(0)
        v = np.linalg.svd(P, full_matrices=False)[2][0]
        bearing = np.degrees(np.arctan2(v[1], v[0]))
        d = (uh[m] - bearing + 180) % 360 - 180
        if np.median(np.abs(d)) > 90:                 # principal axis points backwards
            d = (d + 360) % 360 - 180
        rel[m] = d
    dist = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return dict(t=t, seg=seg, rel=rel, dist=dist, n_seg=k)


def frame_gt(gt, ts):
    idx = np.clip(np.searchsorted(gt["t"], ts), 1, len(gt["t"]) - 1)
    idx = np.where(np.abs(gt["t"][idx - 1] - ts) < np.abs(gt["t"][idx] - ts), idx - 1, idx)
    ok = np.abs(gt["t"][idx] - ts) < 0.3
    return np.where(ok, gt["seg"][idx], 0), np.where(ok, gt["rel"][idx], np.nan), gt["dist"][idx]


def rows_of(name, seq, stem):
    d, fmt = METHODS[name]
    return E.predicted_rows(fmt, DATA / d / f"seq{seq}", stem, W, H, 0.25)


def spacing(seq, stems):
    gaps = []
    for st in stems:
        xs = sorted(N.fit(r)[0] + N.fit(r)[1] * (H - 1) for r in rows_of("YOLO11s-seg w24", seq, st) if len(r) >= 20)
        gaps += [b - a for a, b in zip(xs, xs[1:]) if b - a > 20]
    return float(np.median(gaps))


def lines(name, seq, stem, independent):
    if independent:
        d, fmt = METHODS[name]
        c = NI.candidates(fmt, DATA / d / f"seq{seq}", stem, W, H)
        return min(c, key=lambda l: abs(l[0] + l[1] * (H - 1) - W / 2)) if c else None
    return N.central(rows_of(name, seq, stem), W, H)


def evaluate(independent):
    frames = json.load(open(DATA / "frames.json"))
    out = {}
    for name in METHODS:
        avail, sw, jit, th_all, ps_all, metres = [], 0, [], [], [], 0.0
        for seq in SEQS:
            stems = [os.path.splitext(f)[0] for f in frames[seq]]
            ts = np.array([float(s.split("_")[1]) for s in stems])
            gt = ground_truth(seq)
            seg, rel, dist = frame_gt(gt, ts)
            sp = SPACING[seq]
            prev = None
            for k, st in enumerate(stems):
                if seg[k] == 0:
                    prev = None; continue
                l = lines(name, seq, st, independent)
                avail.append(l is not None)
                if l is None:
                    prev = None; continue
                a, b = l
                theta, xb = np.degrees(np.arctan(b)), a + b * (H - 1)
                if prev is not None and prev[0] == seg[k]:
                    jit.append(abs(theta - prev[1]))
                    sw += abs(xb - prev[2]) > 0.5 * sp
                th_all.append((seg[k] + 100 * int(seq), theta)); ps_all.append(rel[k])
                prev = (seg[k], theta, xb)
            for s in set(seg[seg > 0]):
                m = seg == s
                metres += dist[m].max() - dist[m].min()
        th = np.array(th_all); ps = np.array(ps_all)
        # remove each straight run's mean (camera mounting and row bearing offsets)
        for g in np.unique(th[:, 0]):
            m = th[:, 0] == g
            th[m, 1] -= th[m, 1].mean(); ps[m] -= np.nanmean(ps[m])
        ok = np.isfinite(ps)
        out[name] = {"availability_pct": 100 * float(np.mean(avail)), "switches_per_100m": 100 * sw / metres,
                     "switches": int(sw), "jitter_deg_median": float(np.median(jit)),
                     "tracking_r": float(pearsonr(th[ok, 1], ps[ok])[0]), "frames": len(avail), "metres": metres}
    return out


if __name__ == "__main__":
    frames = json.load(open(DATA / "frames.json"))
    SPACING = {s: spacing(s, [os.path.splitext(f)[0] for f in frames[s]]) for s in SEQS}
    gts = {s: ground_truth(s) for s in SEQS}
    print("row spacing at the bottom edge (px):", SPACING, "| straight runs:", {s: g["n_seg"] for s, g in gts.items()})
    res = {"spacing_px": SPACING, "protocol_line": evaluate(False), "independent_line": evaluate(True)}
    # sign of tracking: the image angle and the relative yaw are related through the camera; use
    # the sign of the majority so that larger means better tracking for every method
    for key in ["protocol_line", "independent_line"]:
        sgn = np.sign(np.median([v["tracking_r"] for v in res[key].values()]))
        for v in res[key].values():
            v["tracking_r"] *= sgn
    summ = {r["model"]: r for r in json.load(open(RES / "crdld_summary.json"))}
    T7 = {"Row-F1": "row_f1", "CRDA": "crda", "Coverage": "coverage", "Pixel IoU": "pixel_iou"}
    ms = [m for m in METHODS if ALIAS.get(m, m) in summ]
    res["rank"] = {}
    for key in ["protocol_line", "independent_line"]:
        res["rank"][key] = {}
        for oname, sign in [("availability_pct", 1), ("switches_per_100m", -1), ("jitter_deg_median", -1), ("tracking_r", 1)]:
            y = [sign * res[key][m][oname] for m in ms]
            res["rank"][key][oname] = {n: dict(zip(["tau", "p"], map(float, kendalltau([summ[ALIAS.get(m, m)][k] for m in ms], y))))
                                       for n, k in T7.items()}
    json.dump(res, open(RES / "rosario.json", "w"), indent=1)
    for key in ["protocol_line", "independent_line"]:
        print("\n", key)
        for m, v in res[key].items():
            print(f"{m:22s} avail {v['availability_pct']:5.1f}%  switches/100m {v['switches_per_100m']:5.2f} ({v['switches']})"
                  f"  jitter {v['jitter_deg_median']:.2f} deg  r {v['tracking_r']:+.2f}  frames {v['frames']} m {v['metres']:.0f}")
        for o, r in res["rank"][key].items():
            print("  rank", o, {k: (round(x["tau"], 2), round(x["p"], 3)) for k, x in r.items()})

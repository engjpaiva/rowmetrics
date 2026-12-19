"""All CRDLD models side by side: pixel IoU (the usual segmentation metric) versus
row-level metrics, with bootstrap CIs and ranking agreement.

Usage: python analyze_crdld.py
Paths below point at the exports unpacked in $ROWMETRICS_DATA.
"""
import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import contextlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import kendalltau

import eval_crdld as E
from crdld_to_yoloseg import load_label_zips, polyline_polygon

LAB = os.path.join(DATA, "crdld/labels")
X2, X3 = Path(os.path.join(DATA, "crdld_export2")), Path(os.path.join(DATA, "crdld_export3"))
X4 = Path(os.path.join(DATA, "crdld_export4"))
MODELS = {  # name: (dir, format, representation, box mAP50, mask mAP50)
    "YOLO11s-seg w24": (X2 / "s_w24/labels", "yoloseg", "instance", 0.9798, 0.4899),
    "YOLO11n-seg w24": (X2 / "n_w24/labels", "yoloseg", "instance", 0.9816, 0.4572),
    "YOLO11s-seg w48": (X2 / "s_w48/labels", "yoloseg", "instance", 0.9601, 0.3763),
    "YOLO11s-seg w12": (X2 / "s_w12/labels", "yoloseg", "instance", 0.9774, 0.0563),
    "YOLO11s-seg w12 e100": (Path(os.path.join(DATA, "crdld_export5")) / "s_w12_e100/labels", "yoloseg", "instance", None, None),
    "YOLO11s-seg w48 e100": (Path(os.path.join(DATA, "crdld_export5")) / "s_w48_e100/labels", "yoloseg", "instance", None, None),
    "SAM-2 (negative prompts)": (X4 / "sam2_neg", "yoloseg", "instance", None, None),
    "SAM-2 (point prompts)": (X3 / "sam2_pts", "yoloseg", "instance", None, None),
    "SAM-2 (box prompts)": (X3 / "sam2_box", "yoloseg", "instance", None, None),
    "U-Net ResNet-34": (X3 / "unet", "semantic", "semantic", None, None),
    "ExG + Hough": (X3 / "hough", "lines", "lines", None, None),
}


def gt_mask(lm, width=24):
    W, H = lm["imageWidth"], lm["imageHeight"]
    im = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im)
    for sh in lm["shapes"]:
        p = polyline_polygon(sh["points"], width / 2, W, H)
        if p is not None:
            d.polygon(p.ravel().tolist(), fill=1)
    return np.array(im, bool)


def pred_mask(fmt, d, name, W, H):
    if fmt == "yoloseg":
        return E.pred_instance_mask(d / f"{name}.txt", W, H, 0.25) > 0
    if fmt == "semantic":
        f = d / f"{name}.png"
        return np.array(Image.open(f).convert("L").resize((W, H), Image.NEAREST)) > 127
    return None


def main():
    labels = {k: v for k, v in load_label_zips(LAB).items() if k[1] == "test"}
    gts = {f"{c}__{s}": gt_mask(lm) for (c, _, s), lm in labels.items()}
    res = {}
    for name, (d, fmt, rep, bmap, mmap) in MODELS.items():
        a = E.parse([str(d), LAB, "--format", fmt, "--quiet"])
        per = E.main(a)
        inter = union = 0
        if fmt != "lines":
            for (c, _, s), lm in labels.items():
                key = f"{c}__{s}"
                pm = pred_mask(fmt, d, key, lm["imageWidth"], lm["imageHeight"])
                g = gts[key]; inter += (pm & g).sum(); union += (pm | g).sum()
        res[name] = dict(per=per, rep=rep, bmap=bmap, mmap=mmap,
                         iou=inter / union if union else None)
        print(f"done {name}", flush=True)

    imgs = [r["image"] for r in res["YOLO11s-seg w24"]["per"]]
    rng = np.random.default_rng(0); n = len(imgs); idx = rng.integers(0, n, (2000, n))
    arr = lambda nm, k: np.array([r[k] for r in res[nm]["per"]], float)

    def f1(nm, ii):
        tp, fp, fn = (arr(nm, k)[ii].sum(-1) for k in ("tp", "fp", "fn"))
        return 2 * tp / (2 * tp + fp + fn)

    table = []
    for nm, r in res.items():
        assert [x["image"] for x in r["per"]] == imgs
        fb, cb = f1(nm, idx), arr(nm, "crda")[idx].mean(-1)
        row = dict(model=nm, rep=r["rep"], box_map50=r["bmap"], mask_map50=r["mmap"],
                   pixel_iou=None if r["iou"] is None else float(r["iou"]),
                   row_f1=float(f1(nm, np.arange(n))), row_f1_ci=[float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))],
                   crda=float(arr(nm, "crda").mean()), crda_ci=[float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))],
                   precision=float(arr(nm, "tp").sum() / (arr(nm, "tp").sum() + arr(nm, "fp").sum())),
                   recall=float(arr(nm, "tp").sum() / (arr(nm, "tp").sum() + arr(nm, "fn").sum())),
                   coverage=float(arr(nm, "coverage").mean()), split=float(arr(nm, "split_rate").mean()),
                   merge=float(np.nanmean(arr(nm, "merge_rate"))), rce=float(arr(nm, "rce").mean()))
        table.append(row)
    table.sort(key=lambda r: -r["crda"])

    print(f"\n{'model':<24}{'rep':<10}{'pixIoU':>8}{'maskmAP':>9}{'Row-F1 [95% CI]':>24}{'CRDA [95% CI]':>24}{'P':>7}{'R':>7}{'cov':>7}{'split':>7}{'merge':>7}{'RCE':>7}")
    for r in table:
        fmt = lambda v: "   -   " if v is None else f"{v:7.3f}"
        print(f"{r['model']:<24}{r['rep']:<10}{fmt(r['pixel_iou']):>8}{fmt(r['mask_map50']):>9}"
              f"{r['row_f1']:>8.3f} [{r['row_f1_ci'][0]:.3f},{r['row_f1_ci'][1]:.3f}]"
              f"{r['crda']:>8.3f} [{r['crda_ci'][0]:.3f},{r['crda_ci'][1]:.3f}]"
              f"{r['precision']:7.3f}{r['recall']:7.3f}{r['coverage']:7.3f}{r['split']:7.3f}{r['merge']:7.3f}{r['rce']:7.3f}")

    mask_models = [r for r in table if r["pixel_iou"] is not None]
    iou = [r["pixel_iou"] for r in mask_models]
    print(f"\nRanking agreement over {len(mask_models)} mask-producing models (Kendall tau):")
    print(f"  pixel IoU vs Row-F1: {kendalltau(iou, [r['row_f1'] for r in mask_models])[0]:.2f}")
    print(f"  pixel IoU vs CRDA  : {kendalltau(iou, [r['crda'] for r in mask_models])[0]:.2f}")
    print(f"  Row-F1 vs CRDA (all {len(table)}): {kendalltau([r['row_f1'] for r in table], [r['crda'] for r in table])[0]:.2f}")
    print("  order by pixel IoU:", " > ".join(r["model"] for r in sorted(mask_models, key=lambda r: -r["pixel_iou"])))
    print("  order by Row-F1   :", " > ".join(r["model"] for r in sorted(mask_models, key=lambda r: -r["row_f1"])))
    print("  order by CRDA     :", " > ".join(r["model"] for r in sorted(mask_models, key=lambda r: -r["crda"])))
    json.dump(table, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "crdld_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    with contextlib.redirect_stderr(io.StringIO()):
        main()

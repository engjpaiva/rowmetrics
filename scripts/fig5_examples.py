"""Fig. 5: example CRDLD test images with predictions, reference rows and navigation lines.

Usage: python fig5_examples.py <folder with the three CRDLD test images> <output png>
The images are not redistributed here; they are in CRDLD (de Silva et al., 2024b), named
<crop>__<stem>.png as in the predictions. Predictions are read from $ROWMETRICS_DATA.
"""
import os, sys, json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
STROKE = [pe.withStroke(linewidth=1.8, foreground="black")]

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import eval_crdld as E
import nav_eval as N
import nav_extra as X
from crdld_to_yoloseg import load_label_zips
from rowmetrics import rows_from_polylines

IMG = Path(sys.argv[1]); OUT = sys.argv[2]
labels = {f"{c}__{s}": lm for (c, sp, s), lm in load_label_zips(N.LAB).items() if sp == "test"}
nav = {(r["method"], r["image"]): r for r in json.load(open(os.path.join(HERE, "..", "results", "nav_results.json")))}

MAIZE = "maize___Color_1653656467214.46044921875000"
BEET1 = "sugar_beet___Color_1653730380067.99731445312500"
BEET2 = "sugar_beet___Color_1653648742639.53417968750000"
PANELS = [  # (image, method, title)
    (MAIZE, "YOLO11s-seg w24", "(a) YOLO11s-seg, 24 px: instance masks"),
    (MAIZE, "YOLO11s-seg w24 boxes", "(b) Same model: axis-aligned boxes"),
    (BEET1, "U-Net", "(c) U-Net: semantic mask"),
    (BEET1, "SAM-2 box", "(d) SAM 2, box prompts"),
    (BEET2, "YOLO11s-seg w24", "(e) YOLO11s-seg, 24 px"),
    (BEET2, "YOLO11s-seg w12", "(f) YOLO11s-seg, 12 px: wrong row"),
]


def method_output(method, key, lm, ref):
    W, H = lm["imageWidth"], lm["imageHeight"]
    if method.endswith("boxes"):
        bx = X.boxes_from_yoloseg(X.W24 / f"{key}.txt", W, H)
        return X.pred_rows(method, lm, ref, W, H, key), None, bx
    d, fmt = N.METHODS[method]
    rows = E.predicted_rows(fmt, Path(d), key, W, H, 0.25)
    if fmt == "yoloseg":
        m = E.pred_instance_mask(Path(d) / f"{key}.txt", W, H, 0.25)
    else:
        m = np.array(Image.open(Path(d) / f"{key}.png").convert("L").resize((W, H), Image.NEAREST)) > 127
    return rows, m, None


rng = np.random.default_rng(3)
fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.9), dpi=300)
for ax, (key, method, title) in zip(axes.ravel(), PANELS):
    lm = labels[key]
    W, H = lm["imageWidth"], lm["imageHeight"]
    ref = [r for r in rows_from_polylines([sh["points"] for sh in lm["shapes"]]) if len(r) > 10]
    rows, mask, boxes = method_output(method, key, lm, ref)
    im = np.asarray(Image.open(IMG / f"{key}.png").convert("RGB")).astype(float) / 255
    if mask is not None:
        lab = np.asarray(mask).astype(int)
        col = np.zeros((lab.max() + 1, 3)); col[1:] = rng.uniform(0.2, 1, (lab.max(), 3))
        if lab.max() == 1:
            col[1] = [0.1, 0.5, 1.0]
        over = col[lab]
        a = (lab > 0)[..., None] * 0.45
        im = im * (1 - a) + over * a
    ax.imshow(im)
    if boxes is not None:
        for x0, y0, x1, y1 in boxes:
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#00e5ff", lw=0.8))
    for r in ref:
        ax.plot(r.x, r.y, color="white", lw=0.8, ls=(0, (3, 2)), path_effects=STROKE)
    for r in rows:
        ax.plot(r.x, r.y, color="#ffd60a", lw=0.9)
    ys = np.array([H * 0.35, H - 1])
    cr, cp = N.central(ref, W, H), N.central(rows, W, H)
    if cr:
        ax.plot(cr[0] + cr[1] * ys, ys, color="#00c853", lw=2.2)
    if cp:
        ax.plot(cp[0] + cp[1] * ys, ys, color="#ff1744", lw=1.4)
    r = nav.get((method, key), {})
    h = r.get("heading")
    txt = f"Row-F1 {r.get('row_f1', float('nan')):.2f}  CRDA {r.get('crda', float('nan')):.2f}  " \
          f"cov. {r.get('coverage', float('nan')):.2f}\nheading error " + ("n/a" if h is None else f"{h:.1f}°") + \
          ("  WRONG ROW" if (r.get("lateral") or 0) > 0.5 else "")
    ax.text(8, H - 10, txt, color="white", fontsize=5.6, va="bottom",
            bbox=dict(facecolor="black", alpha=0.6, pad=1.5, lw=0))
    ax.set_title(title, fontsize=7, loc="left", pad=2)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
handles = [Line2D([], [], color="white", ls=(0, (3, 2)), lw=1, label="Reference rows", path_effects=STROKE),
           Line2D([], [], color="#ffd60a", lw=1, label="Predicted rows (protocol)"),
           Line2D([], [], color="#00c853", lw=2.2, label="Reference navigation line"),
           Line2D([], [], color="#ff1744", lw=1.4, label="Predicted navigation line"),
           Patch(facecolor="#1a80ff", alpha=0.45, label="Predicted mask"),
           Patch(facecolor="none", edgecolor="#00e5ff", label="Predicted box")]
leg = fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
for t in leg.get_texts():
    t.set_color("black")
fig.patch.set_facecolor("white")
plt.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.07, wspace=0.03, hspace=0.12)
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT)
for key, method, _ in PANELS:
    r = nav.get((method, key), {})
    print(method, key[:30], {k: r.get(k) for k in ["row_f1", "crda", "coverage", "heading", "lateral"]})

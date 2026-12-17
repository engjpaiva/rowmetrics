import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import sys, io, contextlib, json, numpy as np
from multiprocessing import Pool
import eval_crdld as E
L = os.path.join(DATA, "crdld/labels")
X2, X3 = os.path.join(DATA, "crdld_export2"), os.path.join(DATA, "crdld_export3")
M = {"YOLO11s-seg w24": (f"{X2}/s_w24/labels","yoloseg"), "YOLO11n-seg w24": (f"{X2}/n_w24/labels","yoloseg"),
     "YOLO11s-seg w48": (f"{X2}/s_w48/labels","yoloseg"), "YOLO11s-seg w12": (f"{X2}/s_w12/labels","yoloseg"),
     "U-Net": (f"{X3}/unet","semantic"), "SAM-2 box": (f"{X3}/sam2_box","yoloseg"), "SAM-2 pts": (f"{X3}/sam2_pts","yoloseg")}
TAUS = [0.10, 0.15, 0.25, 0.35, 0.50]
def run(args):
    name, tau = args; d, fmt = M[name]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        per = E.main(E.parse([d, L, "--format", fmt, "--tau", str(tau), "--quiet"]))
    tp=sum(r["tp"] for r in per); fp=sum(r["fp"] for r in per); fn=sum(r["fn"] for r in per)
    return name, tau, 2*tp/(2*tp+fp+fn), float(np.mean([r["crda"] for r in per]))
if __name__ == "__main__":
    with Pool(2) as p: res = p.map(run, [(n,t) for n in M for t in TAUS])
    json.dump(res, open(os.path.join(DATA, "tau_sens.json"),"w"))

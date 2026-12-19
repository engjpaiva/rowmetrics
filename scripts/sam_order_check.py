"""Sensitivity of the SAM 2 results to the order in which overlapping instance masks are
rasterised (later instances overwrite earlier ones). Re-evaluates each SAM 2 variant with the
instances in reverse order and with the larger masks drawn first. Writes results/sam_order_check.json."""
import os, sys, json, tempfile
from pathlib import Path
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import eval_crdld as E
from rowmetrics import aggregate

DATA = os.environ.get("ROWMETRICS_DATA", "data")
LAB = os.path.join(DATA, "crdld/labels")
VAR = {"SAM-2 box": "crdld_export3/sam2_box", "SAM-2 pts": "crdld_export3/sam2_pts", "SAM-2 neg": "crdld_export4/sam2_neg"}


def area(line):
    v = np.array(line.split()[1:], float)
    if len(v) % 2: v = v[:-1]
    xy = v.reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


out = {}
for name, rel in VAR.items():
    src = Path(DATA) / rel
    out[name] = {}
    for order in ["as_saved", "reversed", "large_first"]:
        with tempfile.TemporaryDirectory() as tmp:
            for f in src.glob("*.txt"):
                lines = [l for l in f.read_text().split("\n") if l.strip()]
                if order == "reversed": lines = lines[::-1]
                if order == "large_first": lines = sorted(lines, key=area, reverse=True)
                (Path(tmp) / f.name).write_text("\n".join(lines))
            g = aggregate(E.main(E.parse([tmp, LAB, "--format", "yoloseg", "--quiet"])))
        out[name][order] = {k: float(g[k]) for k in ["row_f1", "crda", "coverage", "split_rate", "merge_rate"]}
        print(name, order, {k: round(v, 3) for k, v in out[name][order].items()}, flush=True)
json.dump(out, open(os.path.join(HERE, "..", "results", "sam_order_check.json"), "w"), indent=1)

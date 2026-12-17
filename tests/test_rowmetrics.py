"""Sanity tests on a synthetic field: 8 vertical rows, spacing 50 px, 416x416."""
import os, sys
DATA = os.environ.get("ROWMETRICS_DATA", "data")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from rowmetrics import (rows_from_boxes, rows_from_mask, rows_from_polylines,
                        row_level_eval)

H, W, S, N = 416, 416, 50, 8
XC = [33 + S * k for k in range(N)]                  # row centres
HALF = 8                                             # row half-width (px)


def ref_rows():
    return rows_from_polylines([[[x, 0], [x, H - 1]] for x in XC], half_width=HALF)


def box(x, y0, y1, half=HALF):
    return [x - half, y0, x + half, y1]


def box_iou_f1(pred_boxes, ref_boxes, thr=0.5):
    """Standard one-to-one box matching at IoU >= thr (greedy), for contrast."""
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua
    used, tp = set(), 0
    for p in pred_boxes:
        best = max(((iou(p, r), j) for j, r in enumerate(ref_boxes) if j not in used),
                   default=(0, None))
        if best[0] >= thr:
            used.add(best[1]); tp += 1
    fp, fn = len(pred_boxes) - tp, len(ref_boxes) - tp
    return 2 * tp / (2 * tp + fp + fn)


REF_BOXES = [box(x, 0, H) for x in XC]
REF = ref_rows()


def run(name, pred_boxes):
    m = row_level_eval(rows_from_boxes(pred_boxes, gap=0.5 * S), REF, s=S)
    print(f"{name:<22} boxIoU-F1={box_iou_f1(pred_boxes, REF_BOXES):.3f}  "
          f"row-F1={m['row_f1']:.3f}  CLD={m['cld']:.3f}  cov={m['coverage']:.3f}  "
          f"split={m['split_rate']:.3f}  merge={m['merge_rate']:.3f}  RCE={m['rce']:.3f}")
    return m


def test_all():
    # 1. perfect
    m = run("perfect", REF_BOXES)
    assert m["row_f1"] == 1 and m["cld"] < 1e-9 and m["coverage"] == 1
    assert m["split_rate"] == 0 and m["merge_rate"] == 0 and m["rce"] == 0

    # 2. every row detected as 3 fragments: box IoU punishes, row metrics do not
    frag = [box(x, y0, y0 + 138) for x in XC for y0 in (0, 139, 278)]
    m = run("fragments (3 per row)", frag)
    assert m["row_f1"] == 1 and m["coverage"] > 0.99

    # 3. a duplicate box on every row
    dup = REF_BOXES + [box(x + 2, 10, H - 10) for x in XC]
    m = run("duplicates", dup)
    assert m["row_f1"] == 1

    # 4. rows 3 and 4 merged into one wide box
    merged = [b for k, b in enumerate(REF_BOXES) if k not in (3, 4)]
    merged.append([XC[3] - HALF, 0, XC[4] + HALF, H])
    m = run("merge (rows 3+4)", merged)
    assert m["merge_rate"] > 0 and m["row_recall"] == 6 / 8

    # 5. one row missed
    m = run("one row missed", REF_BOXES[:-1])
    assert abs(m["row_recall"] - 7 / 8) < 1e-9 and abs(m["rce"] - 1 / 8) < 1e-9

    # 6. lateral offset of 0.2 s: matched, CLD = 0.2
    m = run("offset 0.2 s", [box(x + 0.2 * S, 0, H) for x in XC])
    assert m["row_f1"] == 1 and abs(m["cld"] - 0.2) < 1e-6

    # 7. offset of 0.4 s: beyond tau = 0.25, rows no longer matched
    m = run("offset 0.4 s", [box(x + 0.4 * S, 0, H) for x in XC])
    assert m["row_f1"] == 0

    # 8. half of every row missing (stand gap): coverage drops, F1 stays
    m = run("upper half only", [box(x, 0, H // 2) for x in XC])
    assert m["row_f1"] == 1 and abs(m["coverage"] - 0.5) < 0.01

    # 9. mask input gives the same answer as perfect boxes
    mask = np.zeros((H, W), np.uint8)
    for x in XC:
        mask[:, x - HALF:x + HALF + 1] = 1
    mm = row_level_eval(rows_from_mask(mask), REF, s=S)
    print(f"{'mask, perfect':<22} row-F1={mm['row_f1']:.3f}  CLD={mm['cld']:.3f}  cov={mm['coverage']:.3f}")
    assert mm["row_f1"] == 1 and mm["cld"] < 1e-9

    # 10. mask with one row broken in two (gap in the middle): split detected
    mask2 = mask.copy()
    mask2[190:230, XC[2] - HALF:XC[2] + HALF + 1] = 0
    ms = row_level_eval(rows_from_mask(mask2), REF, s=S)
    print(f"{'mask, row 2 broken':<22} row-F1={ms['row_f1']:.3f}  cov={ms['coverage']:.3f}  split={ms['split_rate']:.3f}")
    assert abs(ms["split_rate"] - 1 / 8) < 1e-9 and ms["fp"] == 1

    print("all tests passed")


if __name__ == "__main__":
    test_all()

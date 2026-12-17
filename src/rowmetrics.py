"""
rowmetrics: row-level evaluation of crop-row detection.

Every prediction (boxes, masks or polylines) and every reference row is turned
into a centerline x = c(y) with a left/right extent per image row y. Predicted
and reference rows are matched one-to-one (Hungarian assignment on the mean
lateral deviation, normalised by the reference row spacing s), and five
row-level metrics are computed:

    row_f1    row-level F1 after matching
    crda      Crop Row Detection Accuracy (Vidovic et al., 2016), sigma = tau
    cld       centerline deviation, mean over matched pairs, in units of s
    coverage  fraction of each reference row's length followed within tau*s
    split     share of reference rows touched by 2+ predicted rows
    merge     share of predicted rows whose extent spans 2+ reference rows
    rce       row-count error, |N_pred - N_ref| / N_ref

Rows are assumed roughly vertical in the image (nadir UAV imagery). For other
orientations, rotate the image so that rows run top to bottom first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import warnings

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

BIG = 1e9


@dataclass
class Row:
    """One crop row: for each covered image row y, its centre and extent."""
    y: np.ndarray          # int image rows, sorted ascending
    x: np.ndarray          # centre x at each y
    xl: np.ndarray         # left extent at each y
    xr: np.ndarray         # right extent at each y
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)


# --------------------------------------------------------------------------
# Step 1: conversion to a common representation
# --------------------------------------------------------------------------

def rows_from_mask(mask: np.ndarray, min_pixels: int = 50,
                   instances: bool | None = None) -> list[Row]:
    """Instance or semantic mask -> Rows.

    mask: 2-D array. Non-zero = crop row.
    instances=True: each non-zero id is one row (also when only one id is present).
    instances=False: connected components of mask > 0 are the rows.
    instances=None (default): ids are used when more than one id is present,
    otherwise connected components.
    """
    mask = np.asarray(mask)
    ids = np.unique(mask[mask > 0])
    use_ids = (len(ids) > 1) if instances is None else bool(instances)
    if use_ids:
        labels, n = mask, None
        comp_ids = ids
    else:
        labels, n = ndimage.label(mask > 0)
        comp_ids = np.arange(1, n + 1)
    rows = []
    for k in comp_ids:
        ys, xs = np.nonzero(labels == k)
        if len(ys) < min_pixels:
            continue
        uy = np.unique(ys)
        # mean, min and max x per image row, vectorised
        order = np.argsort(ys, kind="stable")
        ys_s, xs_s = ys[order], xs[order]
        starts = np.searchsorted(ys_s, uy, side="left")
        sums = np.add.reduceat(xs_s, starts)
        counts = np.diff(np.append(starts, len(ys_s)))
        xl = np.minimum.reduceat(xs_s, starts)
        xr = np.maximum.reduceat(xs_s, starts)
        rows.append(Row(uy, sums / counts, xl.astype(float), xr.astype(float),
                        {"source": "mask", "id": int(k)}))
    return rows


def rows_from_boxes(boxes: np.ndarray, gap: float) -> list[Row]:
    """Boxes [x1, y1, x2, y2] (pixels) -> Rows, grouping boxes by x-centre.

    gap: two boxes whose centres differ by more than this (pixels) belong to
    different rows. Use 0.5 * s, half the reference row spacing. Grouping is
    what stops fragments and duplicates of one row from counting as errors.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return []
    xc = (boxes[:, 0] + boxes[:, 2]) / 2
    order = np.argsort(xc)
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if xc[b] - xc[a] > gap:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)

    rows = []
    for g in groups:
        bx = boxes[g]
        y0, y1 = int(np.floor(bx[:, 1].min())), int(np.ceil(bx[:, 3].max()))
        ys = np.arange(y0, y1)
        x, xl, xr, keep = [], [], [], []
        for y in ys:
            cover = bx[(bx[:, 1] <= y) & (bx[:, 3] > y)]
            if len(cover) == 0:
                continue          # vertical gap between boxes of the same row
            keep.append(y)
            x.append(((cover[:, 0] + cover[:, 2]) / 2).mean())
            xl.append(cover[:, 0].min())
            xr.append(cover[:, 2].max())
        rows.append(Row(np.array(keep), np.array(x), np.array(xl), np.array(xr),
                        {"source": "boxes", "n_boxes": len(g)}))
    return rows


def rows_from_polylines(polylines: list[np.ndarray], half_width: float = 0.0) -> list[Row]:
    """Polylines [[x, y], ...] (pixels) -> Rows, interpolated at every y."""
    rows = []
    for pl in polylines:
        pl = np.asarray(pl, dtype=float)
        pl = pl[np.argsort(pl[:, 1])]
        ys = np.arange(int(np.ceil(pl[0, 1])), int(np.floor(pl[-1, 1])) + 1)
        x = np.interp(ys, pl[:, 1], pl[:, 0])
        rows.append(Row(ys, x, x - half_width, x + half_width, {"source": "polyline"}))
    return rows


# --------------------------------------------------------------------------
# Step 2: spacing and matching
# --------------------------------------------------------------------------

def median_spacing(ref: list[Row]) -> float:
    """Median horizontal distance between neighbouring reference rows."""
    if len(ref) < 2:
        raise ValueError("row spacing needs at least two reference rows")
    y_all = np.unique(np.concatenate([r.y for r in ref]))
    gaps = []
    for y in y_all:
        xs = sorted(r.x[i] for r in ref
                    for i in [np.searchsorted(r.y, y)] if i < len(r.y) and r.y[i] == y)
        if len(xs) >= 2:
            gaps.extend(np.diff(xs))
    return float(np.median(gaps))


class Spacing:
    """Row spacing in pixels, constant or varying with image row y (perspective)."""

    def __init__(self, value: float, table: np.ndarray | None = None, y0: int = 0):
        self.value, self.table, self.y0 = float(value), table, y0

    def at(self, y: np.ndarray) -> np.ndarray:
        if self.table is None:
            return np.full(len(y), self.value)
        i = np.clip(np.asarray(y) - self.y0, 0, len(self.table) - 1)
        return self.table[i]


def local_spacing(ref: list[Row]) -> Spacing:
    """Spacing per image row: median gap between neighbouring reference rows at
    that y, interpolated where fewer than two rows are present. Needed for
    ground-level images, where rows converge towards the vanishing point."""
    glob = median_spacing(ref)
    y0 = int(min(r.y.min() for r in ref)); y1 = int(max(r.y.max() for r in ref))
    ys = np.arange(y0, y1 + 1)
    xs = np.full((len(ref), len(ys)), np.nan)
    for k, r in enumerate(ref):
        xs[k, r.y - y0] = r.x
    xs.sort(axis=0)                                  # NaNs go last
    gaps = np.diff(xs, axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tab = np.nanmedian(np.where(gaps > 0, gaps, np.nan), axis=0)
    ok = np.isfinite(tab)
    if ok.sum() == 0:
        return Spacing(glob)
    tab = np.interp(ys, ys[ok], tab[ok])
    return Spacing(glob, tab, y0)


def _aligned(p: Row, g: Row):
    """Indices of the image rows that p and g share."""
    common, ip, ig = np.intersect1d(p.y, g.y, assume_unique=True, return_indices=True)
    return common, ip, ig


def mean_lateral_dev(p: Row, g: Row, S: Spacing) -> float:
    """Mean |c_p(y) - c_g(y)| / s(y) over shared y. BIG if no overlap."""
    common, ip, ig = _aligned(p, g)
    if len(common) == 0:
        return BIG
    return float((np.abs(p.x[ip] - g.x[ig]) / S.at(common)).mean())


def _overlap(p: Row, g: Row) -> float:
    """Share of the reference row's image rows that the prediction also covers."""
    common, _, _ = _aligned(p, g)
    return len(common) / len(g) if len(g) else 0.0


def match(pred: list[Row], ref: list[Row], S: Spacing, tau: float, min_overlap: float = 0.0):
    """Hungarian matching on lateral deviation; pairs with cost >= tau dropped.

    min_overlap: minimum share of the reference row's length that a prediction
    must share with it to be matchable (0 = no requirement, the default).
    """
    if not pred or not ref:
        return [], np.zeros((len(pred), len(ref)))
    D = np.array([[mean_lateral_dev(p, g, S) if _overlap(p, g) >= min_overlap else np.inf
                   for g in ref] for p in pred])
    ri, ci = linear_sum_assignment(np.where(D < tau, D, BIG))
    pairs = [(i, j) for i, j in zip(ri, ci) if D[i, j] < tau]
    return pairs, D


# --------------------------------------------------------------------------
# Step 3: metrics
# --------------------------------------------------------------------------

def _near_fraction(p: Row, g: Row, S: Spacing, tau: float) -> float:
    """Share of g's length where p's centre lies within tau * s(y) of g's centre."""
    common, ip, ig = _aligned(p, g)
    if len(g) == 0 or len(common) == 0:
        return 0.0
    return float((np.abs(p.x[ip] - g.x[ig]) < tau * S.at(common)).sum() / len(g))


def _spans_fraction(p: Row, g: Row) -> float:
    """Share of p's length whose extent [xl, xr] contains g's centre."""
    common, ip, ig = _aligned(p, g)
    if len(p) == 0 or len(common) == 0:
        return 0.0
    inside = (p.xl[ip] <= g.x[ig]) & (g.x[ig] <= p.xr[ip])
    return float(inside.sum() / len(p))


def row_level_eval(pred: list[Row], ref: list[Row], s: float | None = None,
                   tau: float = 0.25, min_frac: float = 0.10, min_overlap: float = 0.0) -> dict:
    """All row-level metrics for one image.

    s:        reference row spacing in pixels; None = local spacing per image
              row from the reference (use for perspective images)
    tau:      match threshold, as a fraction of s
    min_frac: share of a row's length needed to count a touch (split/merge)
    min_overlap: minimum shared length (fraction of the reference row) for a match
    """
    S = local_spacing(ref) if s is None else (s if isinstance(s, Spacing) else Spacing(s))
    pairs, D = match(pred, ref, S, tau, min_overlap)
    tp = len(pairs)
    fp, fn = len(pred) - tp, len(ref) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    by_ref = {j: i for i, j in pairs}

    # CRDA (Vidovic et al., 2016): quadratic score per image row,
    # s = max(1 - ((x - x*) / (sigma * d))^2, 0), averaged over all reference
    # rows and their image rows; unmatched reference rows score 0.
    # sigma = tau (0.25 is the value used for UAV imagery in the literature).
    crda_num, crda_den = 0.0, 0
    for j, g in enumerate(ref):
        crda_den += len(g)
        if j in by_ref:
            common, ip, ig = _aligned(pred[by_ref[j]], g)
            dx = pred[by_ref[j]].x[ip] - g.x[ig]
            crda_num += np.clip(1 - (dx / (tau * S.at(common))) ** 2, 0, None).sum()
    crda = crda_num / crda_den if crda_den else 0.0

    cov = [_near_fraction(pred[by_ref[j]], g, S, tau) if j in by_ref else 0.0
           for j, g in enumerate(ref)]

    split = np.mean([sum(_near_fraction(p, g, S, tau) >= min_frac for p in pred) >= 2
                     for g in ref]) if ref else 0.0
    merge = np.mean([sum(_spans_fraction(p, g) >= min_frac for g in ref) >= 2
                     for p in pred]) if pred else 0.0

    return {
        "n_pred": len(pred), "n_ref": len(ref), "spacing_px": S.value,
        "tp": tp, "fp": fp, "fn": fn,
        "row_precision": prec, "row_recall": rec, "row_f1": f1,
        "crda": float(crda),
        "cld": float(np.mean([D[i, j] for i, j in pairs])) if pairs else np.nan,
        "coverage": float(np.mean(cov)) if cov else 0.0,
        "split_rate": float(split),
        "merge_rate": float(merge),
        "rce": abs(len(pred) - len(ref)) / len(ref) if ref else np.nan,
    }


def aggregate(per_image: list[dict]) -> dict:
    """Dataset-level summary: micro F1 over all rows, means of the rest."""
    tp = sum(r["tp"] for r in per_image)
    fp = sum(r["fp"] for r in per_image)
    fn = sum(r["fn"] for r in per_image)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    mean = lambda k: float(np.nanmean([r[k] for r in per_image]))
    return {
        "images": len(per_image), "tp": tp, "fp": fp, "fn": fn,
        "row_precision": prec, "row_recall": rec,
        "row_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "crda": mean("crda"), "cld": mean("cld"), "coverage": mean("coverage"),
        "split_rate": mean("split_rate"), "merge_rate": mean("merge_rate"),
        "rce": mean("rce"),
    }


def rows_from_semantic_mask(mask: np.ndarray, max_jump: float = 12.0,
                            max_gap: int = 25, min_len: int = 40) -> list[Row]:
    """Binary (semantic) mask -> Rows by scanline tracking, bottom to top.

    In each image row the mask is split into runs; run centres are linked to the
    nearest active track within max_jump pixels. A track that finds no run for
    max_gap image rows is closed. This separates neighbouring rows even where
    their pixels touch near the vanishing point, which connected components
    cannot do. Generic post-processing, no learned parameters.
    """
    m = np.asarray(mask) > 0
    H = m.shape[0]
    active, done = [], []           # track: dict(y=[], x=[], xl=[], xr=[], last=y)
    for y in range(H - 1, -1, -1):
        row = np.concatenate([[0], m[y].astype(np.int8), [0]])
        d = np.diff(row)
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
        centres = (starts + ends) / 2
        free = list(range(len(centres)))
        # greedy assignment, closest pairs first
        cand = sorted((abs(t["x"][-1] - centres[c]), ti, c)
                      for ti, t in enumerate(active) for c in free
                      if abs(t["x"][-1] - centres[c]) <= max_jump)
        used_t, used_c = set(), set()
        for _, ti, c in cand:
            if ti in used_t or c in used_c:
                continue
            t = active[ti]
            t["y"].append(y); t["x"].append(centres[c]); t["xl"].append(starts[c]); t["xr"].append(ends[c]); t["last"] = y
            used_t.add(ti); used_c.add(c)
        for c in free:
            if c not in used_c:
                active.append(dict(y=[y], x=[centres[c]], xl=[starts[c]], xr=[ends[c]], last=y))
        still = []
        for t in active:
            (still if t["last"] - y <= max_gap else done).append(t)
        active = still
    done += active
    rows = []
    for t in done:
        if len(t["y"]) < min_len:
            continue
        o = np.argsort(t["y"])
        rows.append(Row(np.array(t["y"])[o], np.array(t["x"], float)[o],
                        np.array(t["xl"], float)[o], np.array(t["xr"], float)[o],
                        {"source": "semantic"}))
    return rows

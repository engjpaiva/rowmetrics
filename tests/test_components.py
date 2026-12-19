"""Unit tests of the protocol's components: CRDA, local spacing s(y), the scanline tracker for
semantic masks, and polyline input. Run with: python -m pytest tests"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import pytest

from rowmetrics import (local_spacing, row_level_eval, rows_from_polylines,
                        rows_from_semantic_mask)

H, W = 400, 600


def vertical_rows(xs, y0=0, y1=H - 1):
    return rows_from_polylines([[[x, y0], [x, y1]] for x in xs])


def perspective_rows(n=5, vx=300, vy=0, bottom_gap=100):
    """Rows converging to a vanishing point (vx, vy): spacing shrinks linearly to 0 at y = vy."""
    xb = [vx + (k - (n - 1) / 2) * bottom_gap for k in range(n)]
    return rows_from_polylines([[[vx, vy + 1], [x, H - 1]] for x in xb]), xb


# ---- CRDA -----------------------------------------------------------------------------------
def test_crda_perfect_is_one():
    ref = vertical_rows([100, 200, 300, 400])
    assert row_level_eval(ref, ref, s=100)["crda"] == pytest.approx(1.0)


def test_crda_quadratic_in_offset():
    """A uniform offset of d px scores 1 - (d / (tau * s))^2 on every image row."""
    ref = vertical_rows([100, 200, 300, 400])
    for d in [5, 10, 20]:
        pred = vertical_rows([x + d for x in [100, 200, 300, 400]])
        expect = 1 - (d / (0.25 * 100)) ** 2
        assert row_level_eval(pred, ref, s=100, tau=0.25)["crda"] == pytest.approx(expect, abs=1e-6)


def test_crda_missing_row_scores_zero_and_ignores_false_rows():
    ref = vertical_rows([100, 200, 300, 400])
    m = row_level_eval(vertical_rows([100, 200, 300]), ref, s=100)
    assert m["crda"] == pytest.approx(0.75)
    # a false row half-way between two reference rows does not change CRDA (Section 5.5)
    m2 = row_level_eval(vertical_rows([100, 150, 200, 300, 400]), ref, s=100)
    assert m2["crda"] == pytest.approx(1.0)
    assert m2["row_precision"] == pytest.approx(0.8)


# ---- local spacing s(y) -------------------------------------------------------------------------
def test_local_spacing_follows_perspective():
    ref, _ = perspective_rows()
    S = local_spacing(ref)
    for y in [100, 200, 300, H - 1]:
        expect = 100 * y / (H - 1)           # spacing grows linearly from the vanishing point
        assert S.at(np.array([y]))[0] == pytest.approx(expect, rel=0.05, abs=1.5)


def test_local_spacing_prevents_spurious_misses_near_vanishing_point():
    """An exact copy of converging rows matches everywhere when distances are scaled by s(y)."""
    ref, _ = perspective_rows()
    assert row_level_eval(ref, ref)["row_f1"] == pytest.approx(1.0)
    assert row_level_eval(ref, ref)["crda"] == pytest.approx(1.0)


# ---- scanline tracker (semantic masks) -----------------------------------------------------------
def test_tracker_separates_rows_that_touch_near_the_top():
    ref, xb = perspective_rows(n=3, vx=300, vy=0, bottom_gap=120)
    mask = np.zeros((H, W), bool)
    for r in ref:
        for y, x in zip(r.y, r.x):
            mask[y, max(0, int(x) - 6):int(x) + 7] = True     # 13-px bands that merge near y = 0
    rows = [r for r in rows_from_semantic_mask(mask) if len(r) > 10]
    m = row_level_eval(rows, ref)
    assert len(rows) == 3
    assert m["row_f1"] == pytest.approx(1.0)
    assert m["coverage"] > 0.8                   # some length is lost where the bands touch


def test_tracker_bridges_short_gaps():
    mask = np.zeros((H, W), bool)
    mask[:, 194:207] = True
    mask[150:165, :] = False                     # a 15-row gap in the row
    rows = [r for r in rows_from_semantic_mask(mask) if len(r) > 10]
    assert len(rows) == 1


# ---- polylines -----------------------------------------------------------------------------------
def test_polyline_sampled_at_every_image_row():
    r = rows_from_polylines([[[100, 0], [200, 100]]])[0]
    assert len(r) == 101
    assert r.x[50] == pytest.approx(150, abs=0.6)


def test_polyline_unordered_points_and_curves():
    pts = [[150 + 50 * np.sin(y / 80), y] for y in range(0, H, 20)]
    a = rows_from_polylines([pts])[0]
    b = rows_from_polylines([pts[::-1]])[0]
    assert np.allclose(a.x, b.x)
    m = row_level_eval([a], [a], s=100)
    assert m["row_f1"] == 1.0 and m["crda"] == pytest.approx(1.0)

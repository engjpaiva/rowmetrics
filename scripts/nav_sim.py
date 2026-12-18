"""Closed-loop row-following simulation driven by measured perception errors.

A unicycle robot follows a straight crop row with a pure-pursuit controller. At every
control step the controller sees the row through a detector: the perceived lateral
offset and heading of the row are the true ones plus an error drawn from that detector's
measured per-image errors on the CRDLD test set (results/nav_results.json), with a random
sign. Images where the detector selected no row are 'no detection' (the previous command
is kept); images where it selected a wrong row carry their measured lateral error
(> 0.5 s), which pulls the robot towards a neighbouring row.

Two perception models bracket the unknown temporal correlation of real errors:
  independent: a new image error at every 10 Hz step
  held:        each drawn error is held for 1 s (10 steps)

Outputs results/nav_sim.json and prints, per detector: RMS and 95th-percentile
cross-track error (cm), and row departures (|offset| > s/2) per 100 m.

Assumed constants (stated in the paper): row spacing s = 0.50 m, speed 1.0 m/s,
control rate 10 Hz, look-ahead 1.0 m, max yaw rate 1 rad/s, 200 runs of 100 m.
"""
import json, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
S, V, DT, LD, WMAX, LENGTH, RUNS = 0.50, 1.0, 0.1, 1.0, 1.0, 100.0, 200
METHODS = ["YOLO11s-seg w24", "YOLO11n-seg w24", "YOLO11s-seg w48", "YOLO11s-seg w12", "U-Net",
           "YOLO11s-seg w12 e100", "YOLO11s-seg w48 e100", "SAM-2 box", "SAM-2 pts", "SAM-2 neg",
           "ExG+Hough (tuned)", "YOLO11s-seg w24 boxes", "Ceiling instance 24 px", "Ceiling semantic 24 px",
           "Ceiling boxes"]

nav = json.load(open(os.path.join(RES, "nav_results.json")))
err = collections.defaultdict(list)
for r in nav:
    if r["method"] in METHODS:
        h = r["heading"]
        none = h is None or (isinstance(h, float) and np.isnan(h))
        err[r["method"]].append((np.nan if none else np.radians(h), np.nan if none else r["lateral"] * S))


def simulate(method, hold, seed=0):
    rng = np.random.default_rng(seed)
    E = np.array(err[method])
    steps = int(LENGTH / (V * DT))
    e = np.zeros(RUNS)            # lateral offset of robot from the true row (m)
    psi = np.zeros(RUNS)          # heading relative to the row (rad)
    w = np.zeros(RUNS)
    track, departures = [], np.zeros(RUNS)
    outside = np.zeros(RUNS, bool)
    for k in range(steps):
        if k % hold == 0:
            idx = rng.integers(0, len(E), RUNS)
            eh, el = E[idx, 0], E[idx, 1]
            sh, sl = rng.choice([-1, 1], RUNS), rng.choice([-1, 1], RUNS)
        seen = np.isfinite(eh)
        e_p = e + np.where(seen, sl * el, 0)
        psi_p = psi + np.where(seen, sh * eh, 0)
        # pure pursuit towards the point LD ahead on the perceived row (robot frame)
        xr = LD * np.cos(psi_p) + e_p * np.sin(psi_p)
        yr = -LD * np.sin(psi_p) - e_p * np.cos(psi_p)
        alpha = np.arctan2(yr, xr)
        w_new = np.clip(V * 2 * np.sin(alpha) / LD, -WMAX, WMAX)
        w = np.where(seen, w_new, w)          # no detection: keep the last command
        psi = psi + w * DT
        e = e + V * np.sin(psi) * DT
        track.append(e.copy())
        now_out = np.abs(e) > S / 2
        departures += now_out & ~outside
        outside = now_out
    T = np.abs(np.array(track))
    return {"rms_cm": float(100 * np.sqrt((T ** 2).mean())), "p95_cm": float(100 * np.percentile(T, 95)),
            "departures_per_100m": float(departures.mean() * 100 / LENGTH),
            "runs_with_departure_pct": float(100 * (departures > 0).mean())}


out = {}
for m in METHODS:
    if m not in err:
        continue
    out[m] = {"independent": simulate(m, 1), "held_1s": simulate(m, 10)}
if __name__ == "__main__":
    json.dump({"assumptions": dict(s_m=S, speed_mps=V, rate_hz=1 / DT, lookahead_m=LD, max_yaw_rate=WMAX,
                                   runs=RUNS, length_m=LENGTH), "results": out},
              open(os.path.join(RES, "nav_sim.json"), "w"), indent=1)
    print(f"{'method':24s} | independent: RMS cm  p95  dep/100m  runs% | held 1 s: RMS cm  p95  dep/100m  runs%")
    for m, r in out.items():
        a, b = r["independent"], r["held_1s"]
        print(f"{m:24s} | {a['rms_cm']:6.2f} {a['p95_cm']:6.2f} {a['departures_per_100m']:7.2f} {a['runs_with_departure_pct']:5.1f}"
              f" | {b['rms_cm']:6.2f} {b['p95_cm']:6.2f} {b['departures_per_100m']:7.2f} {b['runs_with_departure_pct']:5.1f}")

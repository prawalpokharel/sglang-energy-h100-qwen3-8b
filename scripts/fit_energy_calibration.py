"""Fit an EnergyPredictor calibration from one modal_energy_calibration.py run.

The model is the one the simulator applies. Each forward step draws its
phase's power, linear in named batch features. The first ``max_s`` seconds of
every gap between steps draw an active-gap power, and the rest of a gap draws
idle power. Over a window that gives

    E_window = sum_steps lat * (a + b . f(step)) + P_gap * active_s + P_idle * idle_s

which is linear in (a, b, P_gap) for a fixed max_s. Idle power comes from the
idle window. All windows are fitted jointly (per-phase step models, one shared
gap power). Gap-sweep windows (single requests separated by fixed pauses) are
prefill windows whose gaps are long enough to identify max_s, which is chosen
from a grid by window error. Writes the calibration JSON and a fit report that
also scores baselines, a leave-one-repeat-out check and the gap-power curve.

    python fit_energy_calibration.py RUN_DIR OUT_JSON [--active-gap-max-s S]
"""

import argparse
import bisect
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

# Load the feature module by path: it is stdlib-only, while importing the
# sglang_simulator package would pull in joblib and scikit-learn.
FEATURES_PY = Path(
    os.environ.get(
        "ML_FEATURES_PY",
        Path(__file__).resolve().parents[1]
        / "sglang/tools/sglang-simulator/src/sglang_simulator/time_predictor/ml_features.py",
    )
)
_spec = importlib.util.spec_from_file_location("ml_features", FEATURES_PY)
_ml_features = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ml_features)
ML_FEATURE_NAMES = _ml_features.ML_FEATURE_NAMES
extract_ml_features = _ml_features.extract_ml_features

DEFAULT_FEATURES = {
    # Linear in KV tokens: fits H100 decode better than log1p_sum_past (see the README).
    "decode": ["log1p_batch_size", "sum_past"],
    "prefill": ["log1p_sum_extend", "log1p_sum_attn_flops"],
}
INDEX = {name: i for i, name in enumerate(ML_FEATURE_NAMES)}
PHASES = ("decode", "prefill")
MAX_OFF_PHASE_SHARE = 0.05
MIN_STEPS = 5
# Candidate active-gap lengths in seconds; 0 charges every gap at idle.
MAX_S_GRID = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
# Used when the run has no gap sweep. Arbitrary: plateau gaps are milliseconds.
FALLBACK_MAX_S = 0.25


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class EnergyCounter:
    """Piecewise-linear interpolation of the cumulative NVML counter (joules)."""

    def __init__(self, rows):
        self.t = [r["t"] for r in rows]
        self.e = [r["energy_mj"] / 1000 for r in rows]

    def at(self, t):
        i = bisect.bisect_left(self.t, t)
        if i <= 0 or i >= len(self.t):
            raise ValueError(f"time {t} outside the energy series")
        t0, t1, e0, e1 = self.t[i - 1], self.t[i], self.e[i - 1], self.e[i]
        return e0 + (e1 - e0) * (t - t0) / (t1 - t0)


def is_decode(step):
    return all(r["extend_input_len"] <= 1 for r in step["request_infos"])


def step_features(step):
    return extract_ml_features(
        [r["extend_input_len"] for r in step["request_infos"]],
        [r["prefix_indices_len"] for r in step["request_infos"]],
    )


def feature_columns(row, names):
    """Per-step values of `names` as (steps, len(names)), resolved like the predictor."""
    key = tuple(names)
    if key not in row["_cache"]:
        cols = []
        for name in names:
            if name in INDEX:
                cols.append(row["_raw"][:, INDEX[name]])
            else:
                base = row["_raw"][:, INDEX[name.removeprefix("log1p_")]]
                cols.append(np.log1p(np.maximum(base, 0.0)))
        row["_cache"][key] = np.stack(cols, axis=1) if cols else np.zeros((len(row["_lat"]), 0))
    return row["_cache"][key]


def split_gaps(row, max_s):
    """(active-gap seconds, idle seconds) of a window for a given max_s."""
    active = float(np.minimum(row["_gaps"], max_s).sum())
    return active, float(row["_gaps"].sum()) - active


def idle_power(meta, counter, label="idle"):
    idle = next((p for p in meta["plateaus"] if p["label"] == label), None)
    if idle is None:
        return None
    t0, t1 = idle["t_begin"] + 1, idle["t_end"] - 1  # trim edges
    return (counter.at(t1) - counter.at(t0)) / (t1 - t0)


def repeat_of(label):
    match = re.search(r"-r(\d+)$", label)
    return int(match.group(1)) if match else 0


def window_rows(meta, steps, counter):
    """One row per usable window: energy, step latencies, raw features and gaps."""
    offset = meta["perf_counter_to_unix_offset_s"]
    starts = [s["start_timestamp"] + offset for s in steps]
    rows = []
    for plateau in meta["plateaus"]:
        kind = plateau["kind"]
        if kind not in ("decode", "prefill", "gap"):
            continue
        phase = "prefill" if kind == "gap" else kind
        lo = bisect.bisect_left(starts, plateau["t_begin"])
        hi = bisect.bisect_right(starts, plateau["t_end"])
        inside = [s for s in steps[lo:hi] if s["end_timestamp"] + offset <= plateau["t_end"]]
        phase_steps = [s for s in inside if is_decode(s) == (phase == "decode")]
        if len(phase_steps) < MIN_STEPS:
            print(f"skip {plateau['label']}: {len(phase_steps)} {phase} steps", file=sys.stderr)
            continue
        # The window runs from the first to the last step of the window's phase;
        # every step inside it draws power, including other-phase steps.
        t_first = phase_steps[0]["start_timestamp"]
        t_last = phase_steps[-1]["end_timestamp"]
        window = [s for s in inside if s["start_timestamp"] >= t_first and s["end_timestamp"] <= t_last]
        lat = np.array([s["iter_latency"] for s in window])
        busy_s = float(lat.sum())
        off_phase_share = 1 - sum(s["iter_latency"] for s in phase_steps) / busy_s
        if off_phase_share > MAX_OFF_PHASE_SHARE:
            print(f"skip {plateau['label']}: {off_phase_share:.1%} of busy time is "
                  f"another phase", file=sys.stderr)
            continue
        gaps = np.array([max(b["start_timestamp"] - a["end_timestamp"], 0.0)
                         for a, b in zip(window, window[1:], strict=False)])
        window_s = t_last - t_first
        energy_j = counter.at(t_last + offset) - counter.at(t_first + offset)
        rows.append({
            "label": plateau["label"], "kind": kind, "phase": phase,
            "repeat": repeat_of(plateau["label"]), "gap_s": plateau.get("gap_s"),
            "steps": len(window), "started": plateau.get("started"),
            "off_phase_share": off_phase_share,
            "window_s": window_s, "busy_s": busy_s, "gap_total_s": float(gaps.sum()),
            "median_gap_ms": 1000 * float(np.median(gaps)) if len(gaps) else 0.0,
            "energy_j": energy_j, "avg_window_w": energy_j / window_s,
            "mean_batch": sum(len(s["request_infos"]) * s["iter_latency"] for s in window) / busy_s,
            "_lat": lat, "_raw": np.array([step_features(s) for s in window]),
            "_gaps": gaps, "_cache": {},
        })
    return rows


def usable_names(rows, names):
    """Drop trailing features when a phase has too few windows to keep a residual."""
    names = dict(names)
    for phase in PHASES:
        count = sum(r["phase"] == phase for r in rows)
        if count == 0:
            raise SystemExit(f"no usable {phase} windows; check the plateau log")
        if count <= len(names[phase]):
            names[phase] = names[phase][: count - 1]
            print(f"only {count} {phase} windows: fitting {names[phase]}", file=sys.stderr)
    return names


def step_seconds(row, max_s, gap_mode):
    """Seconds each step's power is charged for."""
    if gap_mode == "previous-step":
        # The start of each gap draws the power of the step before it.
        return row["_lat"] + np.append(np.minimum(row["_gaps"], max_s), 0.0)
    return row["_lat"]


def models_from(coef, names, phase_offsets):
    return {
        phase: {
            "intercept_w": float(coef[phase_offsets[phase]]),
            "coefficients_w": {
                n: float(coef[phase_offsets[phase] + 1 + k]) for k, n in enumerate(names[phase])
            },
        }
        for phase in PHASES
    }


def fit(rows, names, idle_w, limit_w, max_s, opts):
    """Per-phase step models and the active-gap power for one max_s.

    opts["gap_mode"] is "fitted" (one shared gap power) or "previous-step".
    opts["clip_fit"] refines the linear solution with the simulator's clipping inside the loss.
    """
    from scipy.optimize import least_squares, lsq_linear

    gap_mode = opts["gap_mode"]
    phase_offsets, col = {}, 0
    for phase in PHASES:
        phase_offsets[phase] = col
        col += 1 + len(names[phase])
    n_cols = col + 1  # shared active-gap power (unused in previous-step mode)
    x = np.zeros((len(rows), n_cols))
    y = np.zeros(len(rows))
    for i, row in enumerate(rows):
        base = phase_offsets[row["phase"]]
        seconds = step_seconds(row, max_s, gap_mode)
        x[i, base] = seconds.sum()
        x[i, base + 1 : base + 1 + len(names[row["phase"]])] = (
            seconds @ feature_columns(row, names[row["phase"]])
        )
        active_s, idle_s = split_gaps(row, max_s)
        x[i, -1] = active_s if gap_mode == "fitted" else 0.0
        y[i] = row["energy_j"] - idle_w * idle_s
    scale = np.array([1 / r["window_s"] for r in rows])  # fit average power, not joules
    # The gap power is a physical power: bound it in the solve, not after it,
    # or clipping a free solution removes energy from every window.
    lower = np.full(n_cols, -np.inf)
    upper = np.full(n_cols, np.inf)
    lower[-1], upper[-1] = idle_w, limit_w
    a = x * scale[:, None]
    # Columns span many orders of magnitude (sum_past is ~1e5); solve in unit scale.
    col = np.abs(a).max(axis=0)
    col[col == 0] = 1.0
    coef = lsq_linear(a / col, y * scale, bounds=(lower * col, upper * col)).x / col
    if opts["clip_fit"]:
        # With clipping in the loss, a step-shaped model fits as well as a smooth one when
        # few windows sit below the limit. Keep power non-decreasing in every feature, and
        # let one e-fold of a log1p feature span at most idle to limit (an arbitrary cap).
        for phase in PHASES:
            for k, name in enumerate(names[phase]):
                j = phase_offsets[phase] + 1 + k
                lower[j] = 0.0
                if name.startswith("log1p_"):
                    upper[j] = limit_w - idle_w
        def residuals(c):
            models = models_from(c, names, phase_offsets)
            return np.array([
                (predict_window_j(r, models, c[-1], idle_w, limit_w, max_s, gap_mode) - r["energy_j"])
                / r["window_s"] for r in rows
            ])

        coef = least_squares(residuals, np.clip(coef, lower, upper), bounds=(lower, upper),
                             x_scale="jac").x
    gap_w = float(coef[-1]) if max_s > 0 and gap_mode == "fitted" else idle_w
    return models_from(coef, names, phase_offsets), gap_w


def step_energy_j(row, models, idle_w, limit_w, seconds=None):
    """Step energy as the simulator charges it, with its power clipping."""
    model = models[row["phase"]]
    names = list(model["coefficients_w"])
    weights = np.array([model["coefficients_w"][n] for n in names])
    power = model["intercept_w"] + feature_columns(row, names) @ weights
    seconds = row["_lat"] if seconds is None else seconds
    return float(seconds @ np.clip(power, idle_w, limit_w))


def predict_window_j(row, models, gap_w, idle_w, limit_w, max_s, gap_mode):
    active_s, idle_s = split_gaps(row, max_s)
    step_j = step_energy_j(row, models, idle_w, limit_w, step_seconds(row, max_s, gap_mode))
    gap_j = gap_w * active_s if gap_mode == "fitted" else 0.0
    return step_j + gap_j + idle_w * idle_s


def rel_errors(rows, predict):
    return np.array([(predict(r) - r["energy_j"]) / r["energy_j"] for r in rows])


def score(errors):
    errors = np.abs(errors)
    if not len(errors):
        return None
    return {"n": len(errors), "median_abs_rel_err": float(np.median(errors)),
            "max_abs_rel_err": float(errors.max())}


def score_by_kind(rows, errors):
    return {kind: score(np.array([e for r, e in zip(rows, errors, strict=True) if r["kind"] == kind]))
            for kind in ("decode", "prefill", "gap") if any(r["kind"] == kind for r in rows)}


def fit_errors(rows, models, gap_w, idle_w, limit_w, max_s, gap_mode):
    return np.array([
        (predict_window_j(r, models, gap_w, idle_w, limit_w, max_s, gap_mode) - r["energy_j"]) / r["energy_j"]
        for r in rows
    ])


def select_max_s(rows, names, idle_w, limit_w, grid, opts):
    """Fit at every candidate max_s and keep the one with the lowest RMS window error."""
    table = []
    for max_s in grid:
        models, gap_w = fit(rows, names, idle_w, limit_w, max_s, opts)
        errors = fit_errors(rows, models, gap_w, idle_w, limit_w, max_s, opts["gap_mode"])
        table.append({"max_s": max_s, "gap_power_w": gap_w,
                      "rms_rel_err": float(np.sqrt(np.mean(errors**2))),
                      "by_kind": score_by_kind(rows, errors)})
    return min(table, key=lambda t: t["rms_rel_err"])["max_s"], table


def leave_one_repeat_out(rows, names, idle_w, limit_w, grid, opts):
    """Choose max_s and fit on the other repeats, then score the held-out repeat."""
    repeats = sorted({r["repeat"] for r in rows})
    if len(repeats) < 2:
        return None
    errors, held = [], []
    for rep in repeats:
        train = [r for r in rows if r["repeat"] != rep]
        test = [r for r in rows if r["repeat"] == rep]
        max_s, _ = select_max_s(train, names, idle_w, limit_w, grid, opts)
        models, gap_w = fit(train, names, idle_w, limit_w, max_s, opts)
        errors.extend(fit_errors(test, models, gap_w, idle_w, limit_w, max_s, opts["gap_mode"]))
        held.extend(test)
    return {"note": "same grid points, held-out repeat", "all": score(np.array(errors)),
            "by_kind": score_by_kind(held, np.array(errors))}


def gap_curve(rows, models, idle_w, limit_w):
    """Measured gap energy above idle per gap, and the mean power above idle between lengths."""
    points = {}
    for row in rows:
        if row["kind"] != "gap" or not len(row["_gaps"]):
            continue
        excess = row["energy_j"] - step_energy_j(row, models, idle_w, limit_w) - idle_w * row["gap_total_s"]
        point = points.setdefault(row["gap_s"], {"gap_s": [], "excess_j": []})
        point["gap_s"].append(float(row["_gaps"].mean()))
        point["excess_j"].append(excess / len(row["_gaps"]))
    curve = [{"nominal_gap_s": k, "mean_gap_s": float(np.mean(v["gap_s"])),
              "excess_j_per_gap": float(np.mean(v["excess_j"])),
              "excess_j_spread": float(np.ptp(v["excess_j"])), "windows": len(v["gap_s"])}
             for k, v in sorted(points.items())]
    for prev, cur in zip(curve, curve[1:], strict=False):
        cur["power_above_idle_since_prev_w"] = (
            (cur["excess_j_per_gap"] - prev["excess_j_per_gap"]) / (cur["mean_gap_s"] - prev["mean_gap_s"])
        )
    return curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_json", type=Path)
    parser.add_argument("--decode-features", nargs="*", default=DEFAULT_FEATURES["decode"])
    parser.add_argument("--prefill-features", nargs="*", default=DEFAULT_FEATURES["prefill"])
    parser.add_argument("--active-gap-max-s", type=float, default=None,
                        help="fix max_s instead of choosing it from the gap sweep")
    parser.add_argument("--gap-power", choices=("fitted", "previous-step"), default="fitted",
                        help="charge the start of a gap at one fitted power or at the previous step's power")
    parser.add_argument("--clip-in-fit", action="store_true",
                        help="refine the fit with the simulator's power clipping inside the loss")
    args = parser.parse_args()
    opts = {"gap_mode": args.gap_power, "clip_fit": args.clip_in_fit}

    meta = json.loads((args.run_dir / "plateaus.json").read_text())
    device = json.loads((args.run_dir / "device_before.json").read_text())
    counter = EnergyCounter(load_jsonl(args.run_dir / "energy_series.jsonl"))
    # One file per exported segment (per repeat); timestamps share one clock.
    step_logs = sorted((args.run_dir / "collection").rglob("TP0*.schedule_batch.jsonl"))
    if not step_logs:
        raise SystemExit(f"no step log under {args.run_dir / 'collection'}")
    steps = [s for path in step_logs for s in load_jsonl(path)]
    steps.sort(key=lambda s: s["start_timestamp"])

    idle_w = idle_power(meta, counter)
    limit_w = device["power_limit_w"]
    rows = window_rows(meta, steps, counter)
    names = usable_names(rows, {"decode": args.decode_features, "prefill": args.prefill_features})
    has_gap_sweep = any(r["kind"] == "gap" for r in rows)
    if args.active_gap_max_s is not None:
        grid, source = (args.active_gap_max_s,), "fixed on the command line"
    elif has_gap_sweep:
        grid, source = MAX_S_GRID, "chosen from the gap sweep"
    else:
        grid, source = (FALLBACK_MAX_S,), "arbitrary (no gap sweep in this run)"
    max_s, selection = select_max_s(rows, names, idle_w, limit_w, grid, opts)
    models, gap_w = fit(rows, names, idle_w, limit_w, max_s, opts)

    def predict(r):
        return predict_window_j(r, models, gap_w, idle_w, limit_w, max_s, opts["gap_mode"])

    errors = rel_errors(rows, predict)

    # Baseline 1: one measured average power for steps and active gaps, idle otherwise.
    def busy_like(r):
        return r["busy_s"] + split_gaps(r, max_s)[0]

    const_w = sum(r["energy_j"] - idle_w * split_gaps(r, max_s)[1] for r in rows) / sum(map(busy_like, rows))
    const_err = rel_errors(rows, lambda r: const_w * busy_like(r) + idle_w * split_gaps(r, max_s)[1])
    # Baseline 2: the board power limit for steps (the usual "TDP times time").
    limit_err = rel_errors(rows, lambda r: limit_w * busy_like(r) + idle_w * split_gaps(r, max_s)[1])

    report = {
        "idle_power_w": idle_w,
        # Warm idle after the load; reported only, the calibration uses the cold idle.
        "idle_end_power_w": idle_power(meta, counter, label="idle-end"),
        "power_limit_w": limit_w,
        "active_gap_power_w": gap_w if opts["gap_mode"] == "fitted" else "previous step",
        "active_gap_max_s": max_s,
        "active_gap_max_s_source": source,
        "options": opts,
        "features": names,
        "fit": {"all": score(errors), "by_kind": score_by_kind(rows, errors)},
        "baseline_constant_power": {"power_w": const_w, "all": score(const_err),
                                    "by_kind": score_by_kind(rows, const_err)},
        "baseline_power_limit": {"all": score(limit_err), "by_kind": score_by_kind(rows, limit_err)},
        "max_s_selection": selection,
        "leave_one_repeat_out": leave_one_repeat_out(rows, names, idle_w, limit_w, grid, opts),
        "gap_curve": gap_curve(rows, models, idle_w, limit_w),
        "windows": [
            {k: v for k, v in r.items() if not k.startswith("_")}
            | {"predicted_j": predict(r),
               "zeus_j": meta["zeus_windows"].get(r["label"], {}).get("gpu_energy_j")}
            for r in rows
        ],
    }

    calibration = {
        "format_version": 1,
        "idle_power_w": round(idle_w, 3),
        "power_limit_w": limit_w,
        "prefill": models["prefill"],
        "decode": models["decode"],
        "provenance": {
            "model": meta["model"], "run_id": meta["run_id"], "image": meta["image"],
            "device": device["name"], "gpu_uuid": device["uuid"], "driver": device["driver"],
            "sm_clock_mhz": device["sm_clock_mhz"], "mem_clock_mhz": device["mem_clock_mhz"],
            "scheduler": "--disable-overlap-schedule",
            "active_gap_max_s": source,
        },
    }
    if max_s > 0 and opts["gap_mode"] == "fitted":
        calibration["active_gap"] = {"power_w": round(gap_w, 3), "max_s": max_s}
    elif max_s > 0:
        # No power_w: the predictor charges the gap's start at the previous step's power.
        calibration["active_gap"] = {"max_s": max_s}
    args.out_json.write_text(json.dumps(calibration, indent=2) + "\n")
    args.out_json.with_suffix(".report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("windows", "max_s_selection")}, indent=1))


if __name__ == "__main__":
    main()

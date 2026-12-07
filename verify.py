"""Recompute the published numbers from the raw files in this folder.

Checks that idle power, decode plateau power and the energy of every window in
calibration_report.json follow from run/energy_series.jsonl, run/plateaus.json
and the per-step logs. Standard library only:

    python3 verify.py
"""

import bisect
import csv
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_STEPS = 5


class EnergyCounter:
    """Piecewise-linear interpolation of the cumulative NVML energy counter, in joules."""

    def __init__(self, path):
        self.t, self.e = [], []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                self.t.append(row["t"])
                self.e.append(row["energy_mj"] / 1000)

    def at(self, t):
        i = bisect.bisect_left(self.t, t)
        t0, t1, e0, e1 = self.t[i - 1], self.t[i], self.e[i - 1], self.e[i]
        return e0 + (e1 - e0) * (t - t0) / (t1 - t0)

    def avg_power(self, t0, t1):
        return (self.at(t1) - self.at(t0)) / (t1 - t0)


def load_steps(path):
    """(start, end, all requests extend at most one token) per step, sorted by start."""
    steps = []
    with gzip.open(path, "rt") as f:
        for line in f:
            s = json.loads(line)
            decode = all(r["extend_input_len"] <= 1 for r in s["request_infos"])
            steps.append((s["start_timestamp"], s["end_timestamp"], decode))
    steps.sort()
    return steps


def window_energy(steps, plateau, offset, counter):
    """Energy from the first to the last step of the window's phase, as the fitter cuts it."""
    want_decode = plateau["kind"] == "decode"
    inside = [s for s in steps if s[0] + offset >= plateau["t_begin"] and s[1] + offset <= plateau["t_end"]]
    phase = [s for s in inside if s[2] == want_decode]
    if len(phase) < MIN_STEPS:
        return None
    return counter.at(phase[-1][1] + offset) - counter.at(phase[0][0] + offset)


def check(name, got, want, rel):
    ok = abs(got - want) <= rel * abs(want)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got:.6g} (published {want:.6g})")
    return ok


def main():
    meta = json.loads((HERE / "run" / "plateaus.json").read_text())
    cal = json.loads((HERE / "calibration.json").read_text())
    report = json.loads((HERE / "calibration_report.json").read_text())
    counter = EnergyCounter(HERE / "run" / "energy_series.jsonl")
    offset = meta["perf_counter_to_unix_offset_s"]
    plateaus = {p["label"]: p for p in meta["plateaus"]}
    ok = True

    idle = plateaus["idle"]
    ok &= check("idle power (W)", counter.avg_power(idle["t_begin"] + 1, idle["t_end"] - 1),
                cal["idle_power_w"], 1e-4)

    with open(HERE / "decode_summary.csv") as f:
        rows = list(csv.DictReader(f))
    worst = 0.0
    for row in rows:
        p = plateaus[row["label"]]
        got = counter.avg_power(p["t_begin"] + 1, p["t_end"] - 1)
        worst = max(worst, abs(got - float(row["avg_power_w"])) / float(row["avg_power_w"]))
    print(f"{'ok  ' if worst < 1e-9 else 'FAIL'} decode plateau power: {len(rows)} windows, "
          f"largest relative difference {worst:.1e}")
    ok &= worst < 1e-9

    published = {w["label"]: w["energy_j"] for w in report["windows"]}
    recomputed = {}
    for path in sorted((HERE / "run" / "collection").glob("r*/TP0.schedule_batch.jsonl.gz")):
        steps = load_steps(path)
        lo, hi = steps[0][0] + offset, steps[-1][1] + offset
        for label in published:
            p = plateaus[label]
            if lo <= p["t_begin"] <= hi:
                recomputed[label] = window_energy(steps, p, offset, counter)
    missing = sorted(set(published) - {k for k, v in recomputed.items() if v is not None})
    worst = max(abs(recomputed[k] - published[k]) / published[k] for k in published if k not in missing)
    print(f"{'ok  ' if not missing and worst < 1e-9 else 'FAIL'} window energy: "
          f"{len(published) - len(missing)} of {len(published)} windows recomputed, "
          f"largest relative difference {worst:.1e}")
    ok &= not missing and worst < 1e-9

    def mean_power(batch, ctx):
        values = [float(r["avg_power_w"]) for r in rows if int(r["batch"]) == batch and int(r["ctx"]) == ctx]
        return sum(values) / len(values)

    print(f"\nbatch-1 decode, 512 tokens of context: {mean_power(1, 512):.1f} W")
    print(f"batch-128 decode, 512 tokens of context: {mean_power(128, 512):.1f} W")
    limit = cal["power_limit_w"]
    ratios = [limit / mean_power(1, c) for c in (512, 2048, 8192)]
    print(f"power limit / batch-1 decode power: {min(ratios):.2f} to {max(ratios):.2f}")
    print(f"idle before the server started: {counter.avg_power(counter.t[0], counter.t[0] + 10):.1f} W")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

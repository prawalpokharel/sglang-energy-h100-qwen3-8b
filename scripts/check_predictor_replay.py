"""Replay a calibration run's step log through the simulator's EnergyPredictor.

For every window the fitter scored, feed the recorded steps (batch shape,
latency, start time) to EnergyPredictor and compare its energy with the
fitter's prediction and with the measured energy. The first comparison should
agree to rounding: it checks that the fitter and the predictor implement the
same model (features, clipping, gap split).

    python check_predictor_replay.py RUN_DIR CALIBRATION_JSON
"""

import json
import sys
from collections import deque
from pathlib import Path

SIMULATOR_SRC = Path(__file__).resolve().parents[1] / "sglang/tools/sglang-simulator/src"
sys.path.insert(0, str(SIMULATOR_SRC))

from sglang_simulator.time_predictor import (  # noqa: E402
    InferTimePredictor,
    ScheduleBatch,
    ScheduleRequest,
)
from sglang_simulator.time_predictor.energy import (  # noqa: E402
    EnergyCalibration,
    EnergyPredictor,
)

MAX_OFF_PHASE_SHARE = 0.05
MIN_STEPS = 5
# The predictor ends a step at start + latency; the fitter uses the logged end
# timestamp, which differs by microseconds. Over long idle gaps that is ~1e-6.
TOLERANCE = 1e-5


class RecordedLatency(InferTimePredictor):
    def __init__(self, latencies):
        super().__init__(None, None, None)
        self.latencies = deque(latencies)

    def predict_infer_time(self, batch):
        return self.latencies.popleft()


def load_steps(path):
    """(start, end, latency, extend lengths, past lengths) per step, sorted by start."""
    steps = []
    with open(path) as f:
        for line in f:
            s = json.loads(line)
            infos = s["request_infos"]
            steps.append((
                s["start_timestamp"], s["end_timestamp"], s["iter_latency"],
                tuple(r["extend_input_len"] for r in infos),
                tuple(r["prefix_indices_len"] for r in infos),
            ))
    steps.sort()
    return steps


def window_steps(steps, plateau, offset):
    """The steps the fitter uses for a window, or None if it skips the window."""
    decode = plateau["kind"] == "decode"
    inside = [s for s in steps if s[0] + offset >= plateau["t_begin"] and s[1] + offset <= plateau["t_end"]]
    phase = [s for s in inside if all(e <= 1 for e in s[3]) == decode]
    if len(phase) < MIN_STEPS:
        return None
    window = [s for s in inside if s[0] >= phase[0][0] and s[1] <= phase[-1][1]]
    busy = sum(s[2] for s in window)
    if 1 - sum(s[2] for s in phase) / busy > MAX_OFF_PHASE_SHARE:
        return None
    return window


def replay(window, calibration):
    clock = iter(s[0] for s in window)
    now = [0.0]

    def tick():
        return now[0]

    predictor = EnergyPredictor(inner=RecordedLatency([s[2] for s in window]),
                                calibration=calibration, clock=tick)
    for s, start in zip(window, clock, strict=True):
        now[0] = start
        batch = ScheduleBatch(reqs=[ScheduleRequest(extend_length=e, past_kv_length=p)
                                    for e, p in zip(s[3], s[4], strict=True)])
        predictor.predict_infer_time(batch)
    return predictor.get_metrics()["energy_total_j"]


def main():
    run_dir, calibration_path = Path(sys.argv[1]), sys.argv[2]
    calibration = EnergyCalibration.from_file(calibration_path)
    report = json.loads(Path(calibration_path).with_suffix(".report.json").read_text())
    fitted = {w["label"]: w for w in report["windows"]}
    meta = json.loads((run_dir / "plateaus.json").read_text())
    offset = meta["perf_counter_to_unix_offset_s"]

    worst_vs_fit, rows = 0.0, []
    for path in sorted((run_dir / "collection").rglob("TP0*.schedule_batch.jsonl")):
        steps = load_steps(path)
        if not steps:
            continue
        lo, hi = steps[0][0] + offset, steps[-1][1] + offset
        for plateau in meta["plateaus"]:
            if plateau["label"] not in fitted or not lo <= plateau["t_begin"] <= hi:
                continue
            window = window_steps(steps, plateau, offset)
            if window is None:
                continue
            simulated_j = replay(window, calibration)
            w = fitted[plateau["label"]]
            vs_fit = abs(simulated_j - w["predicted_j"]) / w["predicted_j"]
            worst_vs_fit = max(worst_vs_fit, vs_fit)
            rows.append((plateau["label"], w["energy_j"], w["predicted_j"], simulated_j, vs_fit))
        del steps

    print(f"{'window':24s} {'measured J':>11s} {'fitter J':>11s} {'predictor J':>12s} "
          f"{'pred/fit':>9s} {'vs measured':>12s}")
    for label, measured, fit, sim, vs_fit in rows:
        error = 100 * (sim - measured) / measured
        print(f"{label:24s} {measured:11.1f} {fit:11.1f} {sim:12.1f} {vs_fit:9.1e} {error:+11.1f}%")
    missing = sorted(set(fitted) - {r[0] for r in rows})
    print(f"\n{len(rows)} windows replayed, {len(missing)} fitted windows not replayed {missing[:5]}")
    print(f"largest predictor-vs-fitter difference: {worst_vs_fit:.2e}")
    if missing or worst_vs_fit > TOLERANCE:
        raise SystemExit("predictor and fitter disagree")


if __name__ == "__main__":
    main()

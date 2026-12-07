"""Write a calibration run with a known power model, in the layout the fitter reads."""

import json
import math
from pathlib import Path

import numpy as np

IDLE_W, LIMIT_W, OFFSET_S = 70.0, 700.0, 1.0e9
DECODE = {"intercept_w": 150.0, "log1p_batch_size": 40.0, "log1p_sum_past": 10.0}
PREFILL = {"intercept_w": 120.0, "log1p_sum_extend": 30.0, "log1p_sum_attn_flops": 5.0}
GAP_W, GAP_S = 200.0, 0.3
GAPS_S = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def _power(model, features, index, rng):
    p = model["intercept_w"] + sum(
        w * math.log1p(features[index[name.removeprefix("log1p_")]])
        for name, w in model.items() if name != "intercept_w"
    )
    return min(max(p * (1 + 0.01 * rng.standard_normal()), IDLE_W), LIMIT_W)


def write_run(out_dir: Path, ml_features, *, gap_sweep=True, repeats=3, seed=0):
    """Steps with 1% power noise, gaps drawing GAP_W for GAP_S then idle, a 10 Hz counter."""
    index = {name: i for i, name in enumerate(ml_features.ML_FEATURE_NAMES)}
    rng = np.random.default_rng(seed)
    steps, plateaus, t = [], [], 100.0

    def step(extend, past, latency):
        nonlocal t
        decode = all(e <= 1 for e in extend)
        features = ml_features.extract_ml_features(extend, past)
        steps.append({
            "request_infos": [{"extend_input_len": e, "prefix_indices_len": p}
                              for e, p in zip(extend, past, strict=True)],
            "start_timestamp": t, "end_timestamp": t + latency, "iter_latency": latency,
            "power_w": _power(DECODE if decode else PREFILL, features, index, rng),
        })
        t += latency

    def window(kind, label, begin, **extra):
        plateaus.append({"kind": kind, "label": label, "t_begin": begin + OFFSET_S,
                         "t_end": t + OFFSET_S, **extra})

    window("idle", "idle", t)
    plateaus[-1]["t_end"] += 30
    t += 33
    for r in range(repeats):
        for batch, ctx in [(1, 512), (8, 512), (32, 2048), (64, 512), (8, 2048), (32, 512)]:
            begin, past = t, [ctx] * batch
            while t - begin < 5:
                step([1] * batch, past, 0.006 + 1e-4 * batch + 1e-8 * sum(past))
                past = [p + 1 for p in past]
                t += rng.uniform(0.002, 0.008)
            window("decode", f"decode-b{batch}-c{ctx}-r{r}", begin)
            t += 3
        for prompt, clients in [(512, 1), (2048, 1), (4096, 1), (512, 4)]:
            begin = t
            while t - begin < 5:
                step([prompt] * clients, [0] * clients, 0.01 + 2e-5 * prompt * clients)
                t += rng.uniform(0.002, 0.012)
            window("prefill", f"prefill-l{prompt}-k{clients}-r{r}", begin)
            t += 3
        for gap in rng.permutation(GAPS_S) if gap_sweep else ():
            begin = t
            for _ in range(max(12, math.ceil(20 / (gap + 0.1)))):
                step([1024], [0], 0.03)
                t += gap + rng.uniform(0.003, 0.006)
            window("gap", f"gap-g{gap}-r{r}", begin, gap_s=float(gap))
            t += 3

    # Integrate power on a 1 ms grid. Outside a step, power depends on the time since it ended.
    grid = np.arange(90.0, t + 5, 0.001)
    starts = np.array([s["start_timestamp"] for s in steps])
    ends = np.array([s["end_timestamp"] for s in steps])
    powers = np.array([s.pop("power_w") for s in steps])
    i = np.searchsorted(starts, grid, side="right") - 1
    j = np.maximum(i, 0)
    since_end = np.where(i >= 0, grid - ends[j], np.inf)
    power = np.where((i >= 0) & (grid < ends[j]), powers[j],
                     np.where(since_end < GAP_S, GAP_W, IDLE_W))
    energy_j = np.cumsum(power) * 0.001

    (out_dir / "collection" / "r0").mkdir(parents=True)
    with open(out_dir / "collection" / "r0" / "TP0.schedule_batch.jsonl", "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in steps)
    with open(out_dir / "energy_series.jsonl", "w") as f:
        f.writelines(json.dumps({"t": grid[k] + OFFSET_S, "energy_mj": energy_j[k] * 1000}) + "\n"
                     for k in range(0, len(grid), 100))
    (out_dir / "plateaus.json").write_text(json.dumps({
        "model": "synthetic", "run_id": out_dir.name, "image": "none",
        "perf_counter_to_unix_offset_s": OFFSET_S, "plateaus": plateaus, "zeus_windows": {},
    }))
    (out_dir / "device_before.json").write_text(json.dumps({
        "name": "synthetic", "uuid": "none", "driver": "none", "power_limit_w": LIMIT_W,
        "sm_clock_mhz": 0, "mem_clock_mhz": 0,
    }))

"""Average power, throughput and J/token for each decode plateau of one run.

Power comes from the NVML energy counter over the plateau, throughput from the
server's decode log lines (one per 40 steps) inside it. Needs no step log.

    python summarize_decode_windows.py RUN_DIR OUT_JSON
"""

import bisect
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

DECODE_LINE = re.compile(
    r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) PID\d+\] Decode batch, #running-req: (\d+), "
    r"#token: (\d+), .*gen throughput \(token/s\): ([\d.]+)"
)


def main():
    run_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads((run_dir / "plateaus.json").read_text())
    device = json.loads((run_dir / "device_before.json").read_text())
    series = [json.loads(line) for line in (run_dir / "energy_series.jsonl").open()]
    times = [r["t"] for r in series]
    energy = [r["energy_mj"] / 1000 for r in series]

    def energy_at(t):
        i = bisect.bisect_left(times, t)
        return energy[i - 1] + (energy[i] - energy[i - 1]) * (t - times[i - 1]) / (times[i] - times[i - 1])

    def avg_power(t0, t1):
        return (energy_at(t1) - energy_at(t0)) / (t1 - t0)

    # Server log timestamps are UTC with one-second resolution.
    lines = []
    for line in (run_dir / "server.log").open(errors="replace"):
        match = DECODE_LINE.search(line)
        if match:
            t = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
            lines.append((t.timestamp(), int(match.group(2)), int(match.group(3)), float(match.group(4))))

    idle = {p["label"]: avg_power(p["t_begin"] + 1, p["t_end"] - 1)
            for p in meta["plateaus"] if p["kind"] == "idle"}
    windows = []
    for p in meta["plateaus"]:
        if p["kind"] != "decode":
            continue
        t0, t1 = p["t_begin"] + 1, p["t_end"] - 1
        inside = [x for x in lines if t0 + 1 <= x[0] <= t1 and x[1] == p["batch"]]
        if not inside:
            continue
        # Each log line covers the same number of steps, so the window rate is the harmonic mean.
        tok_s = len(inside) / sum(1 / x[3] for x in inside)
        power = avg_power(t0, t1)
        windows.append({
            "label": p["label"], "batch": p["batch"], "ctx": p["ctx"], "avg_power_w": power,
            "gen_tok_s": tok_s, "kv_tokens": sum(x[2] for x in inside) / len(inside),
            "j_per_tok": power / tok_s, "j_per_tok_at_limit": device["power_limit_w"] / tok_s,
            "log_lines": len(inside),
        })
    out_json.write_text(json.dumps({
        "run_id": meta["run_id"], "model": meta["model"], "device": device["name"],
        "power_limit_w": device["power_limit_w"], "idle_power_w": idle, "windows": windows,
    }, indent=1) + "\n")
    print(f"{len(windows)} decode windows -> {out_json}")


if __name__ == "__main__":
    main()

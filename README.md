# SGLang serving energy on one H100: Qwen3-8B calibration data

Measured GPU energy for SGLang serving Qwen3-8B on one NVIDIA H100, with the per-step batch logs needed to line energy up with individual forward steps. It was collected to calibrate the energy model proposed for SGLang's simulator in [sgl-project/sglang#50654](https://github.com/sgl-project/sglang/pull/50654), and is shared for the comparison discussed in [sgl-project/sglang#55632](https://github.com/sgl-project/sglang/discussions/55632).

Run `python3 verify.py` to recompute the published numbers from the raw files. It needs only the Python standard library.

## Setup

- **GPU:** one NVIDIA H100 80GB HBM3 in a Modal cloud container, at its default 700 W power limit (driver 610.57.04). Clocks and power limit could not be changed.
- **Server:** SGLang image `lmsysorg/sglang:nightly-dev-20261113-7e31007a`, Qwen/Qwen3-8B in BF16, TP 1, launched through the simulator's step collector `sglang-simulator-collect` with `--disable-overlap-schedule`. The KV cache held 363,049 tokens.
- **Energy:** the NVML cumulative energy counter, read about every 0.1 s for the whole run. Window energy is the difference of the counter between two times, linearly interpolated.
- **Step logs:** the collector records every forward step with its batch shape and synchronized latency.

## What was measured

All prompts are random token ids, so the prefix cache never hits. Every plateau lasted 20 s, and the whole grid was repeated three times (`-r0`, `-r1`, `-r2` in the labels).

- **Idle:** 10 minutes with the model loaded before the first plateau, and 2 minutes after the last one.
- **Decode plateaus:** a fixed number of concurrent requests (batch) with a given prompt length (context), generating until aborted. 15 shapes from batch 1 to 256 and context 128 to 8,192. Shapes whose requests could not each fit at least 1,024 new tokens in the KV cache were skipped. `grid_spec` in `run/plateaus.json` lists all planned shapes.
- **Prefill plateaus:** closed-loop clients sending `max_new_tokens=1` requests, so each request is one prefill. 7 shapes from 128 to 16,384 tokens per request, with 1 to 8 clients.
- **Gap sweep:** single 1,024-token prefills, each sent a fixed pause after the previous reply, with 12 pause lengths from 0.02 s to 5 s. This measures how fast the board falls back to idle after a step.

## Results

Idle was 127.0 W with the model loaded at the start, and 128.1 W after the run. Before the server started, the board drew about 70 W.

Decode power, as the mean of three repeats. Throughput comes from SGLang's decode log lines inside each plateau.

| Batch | Context (tokens) | Avg power (W) | Output tok/s | J per output token | Power limit / measured |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 422 | 134 | 3.16 | 1.66 |
| 1 | 2048 | 429 | 132 | 3.24 | 1.63 |
| 1 | 8192 | 442 | 127 | 3.47 | 1.58 |
| 4 | 512 | 438 | 506 | 0.865 | 1.60 |
| 4 | 2048 | 449 | 487 | 0.922 | 1.56 |
| 4 | 8192 | 467 | 427 | 1.09 | 1.50 |
| 16 | 512 | 478 | 1755 | 0.272 | 1.46 |
| 16 | 2048 | 493 | 1569 | 0.314 | 1.42 |
| 16 | 8192 | 572 | 1097 | 0.522 | 1.22 |
| 64 | 512 | 623 | 5011 | 0.124 | 1.12 |
| 64 | 2048 | 654 | 3822 | 0.171 | 1.07 |
| 64 | 3072 | 671 | 3273 | 0.205 | 1.04 |
| 128 | 512 | 691 | 7638 | 0.0904 | 1.01 |
| 128 | 1024 | 697 | 6603 | 0.105 | 1.00 |
| 256 | 128 | 689 | 12400 | 0.0555 | 1.02 |

The last column is how much "power limit times time" overstates decode energy. Each point's power varied by at most 13 W across the three repeats.

`calibration.json` is a fitted calibration in the format proposed in #50654:
- **Decode power** is linear in `log1p(batch size)` and the total KV tokens.
- **Prefill power** is linear in `log1p` of the extend tokens and of the attention work.
- **Active gap:** the first 0.05 s of each pause between steps is charged at 210 W, chosen from the gap sweep.

Window energy error with one repeat held out (median / max):

| Windows | Calibrated model | One measured average power (563 W) | Power limit times time |
|---|---:|---:|---:|
| Decode (45) | 3.7% / 8.7% | 18.4% / 33.6% | 41.6% / 66.2% |
| Prefill (21) | 7.3% / 24.8% | 18.7% / 39.2% | 2.0% / 73.2% |
| Gap sweep (36) | 1.4% / 8.4% | 10.8% / 51.7% | 20.7% / 87.8% |

The largest prefill error is at 128 tokens with one client, the only prefill shape well below the power limit.

## Files

| Path | Contents |
|---|---|
| `calibration.json` | The fitted calibration. |
| `calibration_report.json` | Fit details: errors, baselines, the held-out-repeat check, the gap-sweep curve, and one entry per window. |
| `decode_summary.csv` | One row per decode plateau: `avg_power_w`, `gen_tok_s`, `kv_tokens` (mean KV tokens in use), `j_per_tok` and `j_per_tok_at_limit`. |
| `decode_power.png` | Decode power by batch size against the power limit. |
| `run/plateaus.json` | Every window's kind, label, start and end time, and shape. |
| `run/energy_series.jsonl` | The NVML readings. |
| `run/collection/r{0,1,2}/TP0.schedule_batch.jsonl.gz` | Per-step batch logs, one file per repeat. |
| `run/device_before.json`, `run/device_after.json` | GPU name, driver, power limit, clocks, temperature and `nvidia-smi -q` output, before and after the run. |
| `scripts/` | Reference copies of the measurement driver, fitter and plotting code. |
| `verify.py` | Recomputes idle power, decode plateau power and all 102 window energies from the raw files. |

`calibration_report.json` has one entry per window, with these fields:

- `energy_j` (measured);
- `predicted_j`;
- `busy_s`, `gap_total_s`;
- `steps`, `mean_batch`;
- `zeus_j`.

Zeus windows span the whole plateau, including client start-up and a 3 s settle, so `zeus_j` is larger than `energy_j`.

In `run/plateaus.json`:

- **All windows:** `t_begin` and `t_end` are Unix seconds.
- **Decode windows** add `batch`, `ctx`, `max_new_tokens`, and `started`, the number of requests that were streaming.
- **Prefill windows** add `prompt_len`, `clients` and `requests`.
- **Gap windows** add `gap_s`, `prompt_len` and `requests`.

`run/energy_series.jsonl` has one JSON object per line:

- `t`: Unix seconds;
- `energy_mj`: cumulative NVML energy in millijoules;
- `power_mw`: NVML instantaneous power;
- `sm_mhz`: SM clock;
- `temp_c`: temperature.

Use `energy_mj` for energy. NVML power readings on A100 and H100 sample only part of each period ([Yang et al., 2023](https://arxiv.org/abs/2312.02741)).

Each line of a step log is one forward step:

- `forward_mode`: 1 is prefill, 2 is decode.
- `request_infos`: one entry per request, with `rid`, `extend_input_len`, `prefix_indices_len` and `output_ids_len`.
- `start_timestamp`, `end_timestamp`: on the server's `perf_counter` clock. Add `perf_counter_to_unix_offset_s` from `run/plateaus.json` to compare them with the energy series.
- `iter_latency`: in seconds.

## How windows are cut

A plateau's energy window runs from the start of its first step to the end of its last step of the plateau's phase, decode or prefill. Steps from the other phase inside that span are included. A window is dropped if it has fewer than 5 phase steps or if more than 5% of its busy time is the other phase. `verify.py` cuts windows the same way.

## Limits

- One model, one GPU type, TP 1, default power limit, and overlap scheduling off, which the collector requires.
- NVML reports board power. The numbers do not include the CPU or the rest of the host.
- The calibration has only been checked against held-out repeats of the same shapes. It has not yet been checked against real serving traces.
- The scripts in `scripts/` were written for Modal with an SGLang checkout next to them, and do not run from this folder as-is.

## License

The data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and the scripts under the Apache License 2.0.

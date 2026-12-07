"""Measure SGLang serving power on steady-state plateaus, on Modal.

The server is the simulator's collector (sglang-simulator-collect), so every
forward step is logged with its batch shape and synchronized latency. A thread
reads the NVML cumulative energy counter at 10 Hz for the whole run, and Zeus
windows around each plateau give a cross-check. fit_energy_calibration.py cuts
the windows from the step log afterwards and runs on Modal next to the data.

    MODAL_PROFILE=<workspace> modal run modal_energy_calibration.py \
        --gpu 'H100!' --model Qwen/Qwen3-8B --grid full --run-id e1-h100-002 --out-dir ../results/e1
"""

import json
import math
import pathlib
import random
import shlex
import subprocess
import threading
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent / "sglang"
IMAGE_TAG = "lmsysorg/sglang:nightly-dev-20261113-7e31007a"
VOLUME = modal.Volume.from_name("sglang-energy", create_if_missing=True)
VOL = pathlib.Path("/vol")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .pip_install("zeus", "huggingface_hub")
    .add_local_dir(
        REPO / "tools" / "sglang-simulator",
        "/opt/sglang-simulator",
        copy=True,
        ignore=["**/__pycache__", "**/.pytest_cache"],
    )
    .run_commands(
        "pip install -q /opt/sglang-simulator",
        # Fail at build time (CPU) if zeus or the simulator broke the SGLang install.
        "python -c 'import zeus.monitor, pynvml, sglang.srt.server_args, "
        "sglang_simulator.tools.collect_baseline.hooks'",
    )
)
app = modal.App("sglang-energy-calibration", image=image)

# Plateau grids: (batch size, prompt length) for decode, (prompt length, clients) for prefill.
GRIDS = {
    "pilot": {
        # Four points per phase, with batch and context varied apart, so a
        # three-parameter fit keeps a residual.
        "decode": [(1, 512), (16, 512), (8, 2048), (32, 512)],
        "prefill": [(128, 1), (512, 1), (512, 8), (4096, 1)],
        "idle_s": 30,
        "plateau_s": 15,
        "repeats": 1,
    },
    "full": {
        # The last three points keep high batches whose long-context points do not
        # fit the KV cache of an 8B model on one 80 GB GPU (those are skipped).
        "decode": [
            (n, ctx) for n in (1, 4, 16, 64, 128, 256) for ctx in (512, 2048, 8192)
        ] + [(256, 128), (128, 1024), (64, 3072)],
        # Vary clients so tokens per batch spans 128 to the chunk size; a grid that
        # always fills the chunk cannot separate token count from the intercept.
        "prefill": [(128, 1), (128, 8), (512, 2), (2048, 1), (2048, 4), (8192, 1), (16384, 1)],
        "idle_s": 600,
        # Idle again after the load, when the board is warm (leakage rises with temperature).
        "idle_end_s": 120,
        "plateau_s": 20,
        "repeats": 3,
        # Single requests separated by fixed pauses, once per repeat, to measure
        # how long the board stays above idle after a step (active_gap.max_s).
        "gaps": {"gaps_s": (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
                 "prompt_len": 1024, "window_s": 20, "min_requests": 12},
    },
    # Exercises every code path in a few minutes on a small GPU.
    "smoke": {
        "decode": [(1, 512), (8, 512), (4, 2048)],
        "prefill": [(512, 1), (2048, 1), (512, 4)],
        "idle_s": 10,
        "plateau_s": 8,
        "repeats": 2,
        "gaps": {"gaps_s": (0.05, 0.5, 2.0), "prompt_len": 1024, "window_s": 6, "min_requests": 6},
    },
}
PORT = 30000
BASE = f"http://127.0.0.1:{PORT}"
# Newer SGLang requires an admin key for /start_profile, /stop_profile and /abort_request.
# The server only listens on 127.0.0.1 inside the container, so a fixed key is enough.
ADMIN_API_KEY = "sglang-energy-calibration"
HEADERS = {"Authorization": f"Bearer {ADMIN_API_KEY}"}


@app.function(volumes={VOL: VOLUME}, cpu=4, memory=16384, timeout=3600)
def download(model: str) -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        model, local_dir=VOL / "hf" / model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]
    )
    VOLUME.commit()
    return path


def _nvidia_smi(query: str) -> str:
    return subprocess.run(
        ["nvidia-smi", "-q", "-d", query], capture_output=True, text=True, check=False
    ).stdout


def _device_record() -> dict:
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    record = {
        "name": pynvml.nvmlDeviceGetName(handle),
        "uuid": pynvml.nvmlDeviceGetUUID(handle),
        "driver": pynvml.nvmlSystemGetDriverVersion(),
        "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000,
        "default_power_limit_w": pynvml.nvmlDeviceGetPowerManagementDefaultLimit(handle) / 1000,
        "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
        "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
        "temperature_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
        "unix_time": time.time(),
    }
    record["nvidia_smi"] = _nvidia_smi("POWER,CLOCK,TEMPERATURE,PERFORMANCE")
    return record


class EnergySampler(threading.Thread):
    """Read the cumulative NVML energy counter (mJ) and instant power at 10 Hz."""

    def __init__(self, path: pathlib.Path, period_s: float = 0.1):
        super().__init__(daemon=True)
        self.path, self.period_s = path, period_s
        self.stop_event = threading.Event()

    def run(self):
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        with self.path.open("w") as out:
            while not self.stop_event.is_set():
                row = {
                    "t": time.time(),
                    "energy_mj": pynvml.nvmlDeviceGetTotalEnergyConsumption(handle),
                    "power_mw": pynvml.nvmlDeviceGetPowerUsage(handle),
                    "sm_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
                    "temp_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
                }
                out.write(json.dumps(row) + "\n")
                out.flush()  # so a volume commit mid-run includes the latest rows
                self.stop_event.wait(self.period_s)


def _post(path: str, payload: dict, timeout: float = 600):
    import requests

    response = requests.post(BASE + path, json=payload, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    return response


def _wait_ready(server: subprocess.Popen, timeout_s: float = 1800):
    import requests

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with {server.returncode}")
        try:
            if requests.get(BASE + "/health_generate", headers=HEADERS, timeout=30).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    raise TimeoutError("server did not become ready")


def _find_key(data, key):
    if isinstance(data, dict):
        if key in data:
            return data[key]
        values = data.values()
    elif isinstance(data, list):
        values = data
    else:
        return None
    for value in values:
        found = _find_key(value, key)
        if found is not None:
            return found
    return None


def _random_prompt(rng: random.Random, length: int) -> list[int]:
    # Token ids from a range every Qwen3 / Llama-3 vocabulary has; random, so no prefix hits.
    return [rng.randrange(1000, 30000) for _ in range(length)]


MIN_DECODE_NEW_TOKENS = 1024
FIRST_TOKEN_DEADLINE_S = 300
KV_HEADROOM = 0.9


def _decode_max_new_tokens(batch: int, ctx: int, context_len: int, max_tokens: int) -> int:
    """Longest generation for which the whole batch fits in the KV cache.

    Requests that never finish fill the cache, SGLang retracts them, and the
    plateau no longer has the batch it asked for.
    """
    return min(context_len - ctx - 64, int(KV_HEADROOM * max_tokens) // batch - ctx)


def _decode_plateau(
    rng, batch: int, ctx: int, plateau_s: float, label: str, max_new_tokens: int
) -> dict:
    """Hold `batch` concurrent decodes for plateau_s seconds, then abort them."""
    import requests

    first_token = [threading.Event() for _ in range(batch)]
    started = [False] * batch
    errors = []
    threads = []

    def client(i):
        payload = {
            "input_ids": _random_prompt(rng, ctx),
            "sampling_params": {
                "max_new_tokens": max_new_tokens, "ignore_eos": True, "temperature": 0,
            },
            "stream": True,
            "rid": f"{label}-{i}",
        }
        try:
            with requests.post(BASE + "/generate", json=payload, headers=HEADERS,
                               stream=True, timeout=3600) as r:
                if r.status_code != 200:
                    errors.append(f"{r.status_code}: {r.text[:300]}")
                    return
                for line in r.iter_lines():
                    if not line.startswith(b"data:") or line == b"data: [DONE]":
                        continue
                    # Parsing every chunk of a large batch takes CPU from the scheduler.
                    if started[i] and b'"error"' not in line:
                        continue
                    chunk = json.loads(line[5:])
                    if "error" in chunk:
                        errors.append(str(chunk["error"])[:300])
                        return
                    started[i] = True
                    first_token[i].set()
        except requests.RequestException as exc:
            errors.append(repr(exc)[:300])
        finally:
            first_token[i].set()

    t_submit = time.time()
    for i in range(batch):
        thread = threading.Thread(target=client, args=(i,), daemon=True)
        thread.start()
        threads.append(thread)
    deadline = time.time() + FIRST_TOKEN_DEADLINE_S
    for event in first_token:
        event.wait(timeout=max(deadline - time.time(), 0))
    t_begin = time.time()
    running = sum(started)
    if running:
        time.sleep(plateau_s)
    t_end = time.time()
    _post("/abort_request", {"rid": "", "abort_all": True})
    for thread in threads:
        thread.join(timeout=120)
    lingering = sum(thread.is_alive() for thread in threads)
    if lingering:
        print(f"{label}: {lingering} clients still streaming after abort", flush=True)
    time.sleep(3)  # let power settle before the next plateau
    if not running:
        raise RuntimeError(f"{label}: no decode request started: {errors[:3]}")
    if errors:
        print(f"{label}: {len(errors)} client errors, first: {errors[0]}", flush=True)
    return {"kind": "decode", "batch": batch, "ctx": ctx, "label": label,
            "started": running, "lingering": lingering, "errors": errors[:5],
            "max_new_tokens": max_new_tokens,
            "t_submit": t_submit, "t_begin": t_begin, "t_end": t_end}


def _prefill_plateau(rng, prompt_len: int, clients: int, plateau_s: float, label: str) -> dict:
    """Closed-loop clients sending max_new_tokens=1 requests, so every step is a prefill."""
    import requests

    stop = threading.Event()
    sent = [0]
    errors = []

    def client(i):
        while not stop.is_set():
            payload = {
                "input_ids": _random_prompt(rng, prompt_len),
                "sampling_params": {"max_new_tokens": 1, "ignore_eos": True},
            }
            try:
                r = requests.post(BASE + "/generate", json=payload, headers=HEADERS, timeout=600)
            except requests.RequestException as exc:
                errors.append(repr(exc)[:300])
                continue
            if r.status_code == 200:
                sent[0] += 1
            else:
                errors.append(f"{r.status_code}: {r.text[:300]}")

    threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(clients)]
    t_begin = time.time()
    for thread in threads:
        thread.start()
    time.sleep(plateau_s)
    stop.set()
    t_end = time.time()
    for thread in threads:
        thread.join(timeout=600)
    time.sleep(3)
    if not sent[0]:
        raise RuntimeError(f"{label}: no prefill request succeeded: {errors[:3]}")
    return {"kind": "prefill", "prompt_len": prompt_len, "clients": clients, "label": label,
            "t_begin": t_begin, "t_end": t_end, "requests": sent[0],
            "errors": len(errors), "first_errors": errors[:3]}


def _gap_window(rng, gap_s: float, prompt_len: int, n_requests: int, label: str) -> dict:
    """Single prefill requests, one at a time, each sent gap_s after the previous reply."""
    t_begin = time.time()
    for _ in range(n_requests):
        _post("/generate", {"input_ids": _random_prompt(rng, prompt_len),
                            "sampling_params": {"max_new_tokens": 1, "ignore_eos": True}})
        time.sleep(gap_s)
    t_end = time.time()
    time.sleep(3)
    return {"kind": "gap", "gap_s": gap_s, "prompt_len": prompt_len, "requests": n_requests,
            "label": label, "t_begin": t_begin, "t_end": t_end}


def _export_collection(out: pathlib.Path, segment: str) -> None:
    """Export the collector's records into collection/<segment>/ and persist them.

    The collector writes fixed file names once and keeps records in memory until
    stop_profile, so a run killed before its end would otherwise lose every step.
    """
    response = _post("/stop_profile", {})
    root = out / "collection"
    exported = list(root.glob("TP*.jsonl"))
    if not any(p.name.endswith(".schedule_batch.jsonl") for p in exported):
        raise RuntimeError(f"stop_profile exported no step log: {response.text[:300]}")
    (root / segment).mkdir()
    for path in exported:
        path.rename(root / segment / path.name)
    VOLUME.commit()


def _gap_sweep(rng, spec: dict, repeat: int, window) -> list[dict]:
    order = list(spec["gaps_s"])
    random.Random(1000 + repeat).shuffle(order)  # so drift does not line up with gap length
    windows = []
    for gap_s in order:
        label = f"gap-g{gap_s}-r{repeat}"
        n = max(spec["min_requests"], math.ceil(spec["window_s"] / (gap_s + 0.1)))
        windows.append(window(label, lambda g=gap_s, k=n, lb=label:
                              _gap_window(rng, g, spec["prompt_len"], k, lb)))
    return windows


@app.function(gpu="L4", volumes={VOL: VOLUME}, cpu=8, memory=32768, timeout=6 * 3600)
def calibrate(model: str, grid_name: str, run_id: str) -> dict:
    from zeus.monitor import ZeusMonitor

    grid = GRIDS[grid_name]
    out = VOL / "results" / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "device_before.json").write_text(json.dumps(_device_record(), indent=1))
    model_path = str(VOL / "hf" / model)
    config = json.loads((pathlib.Path(model_path) / "config.json").read_text())
    context_len = config["max_position_embeddings"]

    sampler = EnergySampler(out / "energy_series.jsonl")
    sampler.start()
    server_log = (out / "server.log").open("w")
    server = subprocess.Popen(
        ["sglang-simulator-collect", "--collection-output-dir", str(out / "collection"),
         "--model-path", model_path, "--disable-overlap-schedule", "--admin-api-key", ADMIN_API_KEY,
         "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=server_log, stderr=subprocess.STDOUT,
    )
    plateaus, zeus_windows = [], {}
    offset = max_tokens = None
    collecting = False

    def save_meta():
        meta = {
            "model": model, "grid": grid_name, "grid_spec": grid, "run_id": run_id,
            "perf_counter_to_unix_offset_s": offset,
            "max_total_num_tokens": max_tokens, "context_len": context_len,
            "plateaus": plateaus, "zeus_windows": zeus_windows,
            "image": IMAGE_TAG,
        }
        (out / "plateaus.json").write_text(json.dumps(meta, indent=1))

    try:
        _wait_ready(server)
        import requests

        info = requests.get(BASE + "/server_info", headers=HEADERS, timeout=60).json()
        max_tokens = _find_key(info, "max_total_num_tokens")
        if max_tokens is None:
            raise RuntimeError("server_info has no max_total_num_tokens")
        rng = random.Random(0)
        for _ in range(3):  # warm-up outside the profile
            _post("/generate", {"input_ids": _random_prompt(rng, 256),
                                "sampling_params": {"max_new_tokens": 32, "ignore_eos": True}})

        offset = time.time() - time.perf_counter()
        _post("/start_profile", {})
        collecting = True
        monitor = ZeusMonitor(gpu_indices=[0])

        def window(name, fn):
            monitor.begin_window(name)
            result = fn()
            measurement = monitor.end_window(name)
            zeus_windows[name] = {"time_s": measurement.time, "gpu_energy_j": measurement.gpu_energy[0]}
            return result

        t0 = time.time()
        window("idle", lambda: time.sleep(grid["idle_s"]))
        plateaus.append({"kind": "idle", "label": "idle", "t_begin": t0, "t_end": time.time()})

        for repeat in range(grid["repeats"]):
            for batch, ctx in grid["decode"]:
                label = f"decode-b{batch}-c{ctx}-r{repeat}"
                max_new = _decode_max_new_tokens(batch, ctx, context_len, max_tokens)
                if max_new < MIN_DECODE_NEW_TOKENS:
                    print(f"skip {label}: only {max_new} new tokens fit", flush=True)
                    continue
                plateaus.append(window(label, lambda b=batch, c=ctx, lb=label, n=max_new:
                                       _decode_plateau(rng, b, c, grid["plateau_s"], lb, n)))
            for prompt_len, clients in grid["prefill"]:
                label = f"prefill-l{prompt_len}-k{clients}-r{repeat}"
                plateaus.append(window(label, lambda p=prompt_len, k=clients, lb=label:
                                       _prefill_plateau(rng, p, k, grid["plateau_s"], lb)))
            if "gaps" in grid:
                plateaus.extend(_gap_sweep(rng, grid["gaps"], repeat, window))
            save_meta()
            _export_collection(out, f"r{repeat}")
            collecting = False
            _post("/start_profile", {})
            collecting = True
        if "idle_end_s" in grid:
            t0 = time.time()
            window("idle-end", lambda: time.sleep(grid["idle_end_s"]))
            plateaus.append({"kind": "idle", "label": "idle-end", "t_begin": t0, "t_end": time.time()})
        save_meta()
        _export_collection(out, "end")
        collecting = False
    finally:
        if collecting:
            # Keep the steps of an interrupted repeat.
            try:
                _export_collection(out, "interrupted")
            except Exception as exc:
                print(f"export of the interrupted repeat failed: {exc!r}", flush=True)
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
        sampler.stop_event.set()
        sampler.join(timeout=10)
        server_log.close()
        save_meta()
        (out / "device_after.json").write_text(json.dumps(_device_record(), indent=1))
        VOLUME.commit()
    return {"run_id": run_id, "plateaus": len(plateaus), "max_total_num_tokens": max_tokens}


FEATURES_PY = REPO / "tools/sglang-simulator/src/sglang_simulator/time_predictor/ml_features.py"
fit_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy")
    .env({"ML_FEATURES_PY": "/opt/fit/ml_features.py"})
    .add_local_file(HERE / "fit_energy_calibration.py", "/opt/fit/fit_energy_calibration.py")
    .add_local_file(FEATURES_PY, "/opt/fit/ml_features.py")
)


@app.function(image=fit_image, volumes={VOL: VOLUME}, cpu=4, memory=32768, timeout=3600)
def fit(run_id: str, extra_args: list[str], name: str = "calibration") -> dict:
    """Run the fitter next to the data, so the step logs never leave the volume."""
    run_dir = VOL / "results" / run_id
    out = run_dir / f"{name}.json"
    proc = subprocess.run(
        ["python", "/opt/fit/fit_energy_calibration.py", str(run_dir), str(out), *extra_args],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode:
        raise RuntimeError(f"fit failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
    VOLUME.commit()
    return {"log": proc.stderr[-6000:], "calibration": out.read_text(),
            "report": out.with_suffix(".report.json").read_text()}


@app.local_entrypoint()
def main(gpu: str = "L4", model: str = "Qwen/Qwen3-0.6B", grid: str = "pilot", run_id: str = "",
         fit_only: bool = False, out_dir: str = "", fit_args: str = "", fit_name: str = "calibration"):
    run_id = run_id or f"{gpu.lower().rstrip('!')}-{model.split('/')[-1].lower()}-{grid}-{int(time.time())}"
    if not fit_only:
        print("weights:", download.remote(model))
        print(calibrate.with_options(gpu=gpu).remote(model, grid, run_id))
    result = fit.remote(run_id, shlex.split(fit_args), fit_name)
    print(result["log"])
    if out_dir:
        dest = pathlib.Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{run_id}.{fit_name}.json").write_text(result["calibration"])
        (dest / f"{run_id}.{fit_name}.report.json").write_text(result["report"])
    print(f"results: modal volume get sglang-energy results/{run_id} <local dir>")

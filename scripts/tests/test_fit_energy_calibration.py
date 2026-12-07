import json
import subprocess
import sys
from pathlib import Path

import msgspec
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "sglang/tools/sglang-simulator/src"))

import fit_energy_calibration as fitter  # noqa: E402
import synthetic_run  # noqa: E402
from sglang_simulator.time_predictor.energy import EnergyCalibration  # noqa: E402

TRUE_FEATURES = ["--decode-features", "log1p_batch_size", "log1p_sum_past"]


def _fit(run_dir, out, *args):
    subprocess.run(
        [sys.executable, str(HERE.parent / "fit_energy_calibration.py"), str(run_dir), str(out), *args],
        check=True, capture_output=True, text=True,
    )
    return json.loads(out.read_text()), json.loads(out.with_suffix(".report.json").read_text())


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic")
    synthetic_run.write_run(path, fitter._ml_features)
    return path


def test_recovers_the_true_model(run_dir, tmp_path):
    calibration, report = _fit(run_dir, tmp_path / "cal.json", *TRUE_FEATURES)

    assert report["idle_power_w"] == pytest.approx(synthetic_run.IDLE_W, rel=1e-3)
    assert calibration["active_gap"]["max_s"] == synthetic_run.GAP_S
    assert calibration["active_gap"]["power_w"] == pytest.approx(synthetic_run.GAP_W, rel=0.01)
    decode = calibration["decode"]
    assert decode["intercept_w"] == pytest.approx(synthetic_run.DECODE["intercept_w"], rel=0.02)
    for name, weight in decode["coefficients_w"].items():
        assert weight == pytest.approx(synthetic_run.DECODE[name], rel=0.03)
    assert report["leave_one_repeat_out"]["all"]["max_abs_rel_err"] < 0.01
    EnergyCalibration.from_file(str(tmp_path / "cal.json"))


def test_selection_prefers_the_true_gap_length(run_dir, tmp_path):
    _, report = _fit(run_dir, tmp_path / "cal.json", *TRUE_FEATURES)
    by_max_s = {row["max_s"]: row["rms_rel_err"] for row in report["max_s_selection"]}
    assert min(by_max_s, key=by_max_s.get) == synthetic_run.GAP_S
    assert by_max_s[0.0] > 10 * by_max_s[synthetic_run.GAP_S]


def test_without_gap_sweep_max_s_is_fixed(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    synthetic_run.write_run(run, fitter._ml_features, gap_sweep=False, repeats=1)
    calibration, report = _fit(run, tmp_path / "cal.json")
    assert report["active_gap_max_s"] == fitter.FALLBACK_MAX_S
    assert "no gap sweep" in report["active_gap_max_s_source"]
    assert report["leave_one_repeat_out"] is None
    EnergyCalibration.from_file(str(tmp_path / "cal.json"))


def test_previous_step_mode_omits_gap_power(run_dir, tmp_path):
    calibration, report = _fit(run_dir, tmp_path / "cal.json", "--gap-power", "previous-step")
    assert set(calibration["active_gap"]) == {"max_s"}
    assert report["active_gap_power_w"] == "previous step"
    # The predictor does not support this mode yet, so the file must not load silently.
    with pytest.raises(msgspec.ValidationError):
        EnergyCalibration.from_file(str(tmp_path / "cal.json"))


def test_clip_in_fit_keeps_slopes_bounded(run_dir, tmp_path):
    calibration, report = _fit(run_dir, tmp_path / "cal.json", "--clip-in-fit")
    span = synthetic_run.LIMIT_W - synthetic_run.IDLE_W
    for phase in ("decode", "prefill"):
        for name, weight in calibration[phase]["coefficients_w"].items():
            assert weight >= 0
            if name.startswith("log1p_"):
                assert weight <= span
    assert report["options"] == {"gap_mode": "fitted", "clip_fit": True}

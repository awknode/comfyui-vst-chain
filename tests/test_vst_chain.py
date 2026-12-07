"""Behaviour tests for the engine: built-in chains only, so they run anywhere pedalboard installs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vst_chain  # noqa: E402

SR = 48000


def tone(seconds=3.0, amp=0.3, channels=2):
    t = np.arange(int(SR * seconds)) / SR
    x = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return np.tile(x, (channels, 1))


def run(*args, env=None):
    e = {**os.environ, "VST_CHAIN_NO_RELAY": "1", **(env or {})}
    p = subprocess.run([sys.executable, str(HERE / "vst_chain.py"), *args], capture_output=True, text=True, env=e)
    return p.returncode, json.loads(p.stdout.strip().splitlines()[-1])


def test_examples_are_listed_and_valid(tmp_path):
    code, res = run("chains", env={"VST_CHAIN_HOME": str(tmp_path)})
    assert code == 0
    names = {c["name"]: c for c in res["chains"]}
    assert {"warm-master", "radio-voice", "big-room", "plugin-example"} <= set(names)
    assert all("error" not in c for c in res["chains"])
    assert names["warm-master"]["example"] is True


def test_user_chain_overrides_example(tmp_path):
    (tmp_path / "chains").mkdir()
    (tmp_path / "chains" / "warm-master.json").write_text(json.dumps({"description": "mine", "chain": []}))
    code, res = run("chains", env={"VST_CHAIN_HOME": str(tmp_path)})
    row = next(c for c in res["chains"] if c["name"] == "warm-master")
    assert row["description"] == "mine" and row["example"] is False


@pytest.mark.parametrize("target", [-14.0, -16.0, -23.0])
def test_process_hits_target_loudness_and_ceiling(tmp_path, target):
    src, dst = tmp_path / "in.npy", tmp_path / "out.npy"
    np.save(src, tone())
    code, res = run("process", "--in", str(src), "--out", str(dst), "--sr", str(SR),
                    "--chain", "warm-master", "--lufs", str(target))
    assert code == 0, res
    assert abs(res["lufs_out"] - target) <= 0.3
    assert res["peak_out_db"] <= -1.0 + 1e-3
    assert np.load(dst).shape[0] == 2


def test_tail_from_chain_extends_audio(tmp_path):
    src, dst = tmp_path / "in.npy", tmp_path / "out.npy"
    np.save(src, tone(seconds=1.0))
    code, res = run("process", "--in", str(src), "--out", str(dst), "--sr", str(SR), "--chain", "big-room")
    assert code == 0, res
    assert res["seconds_out"] == pytest.approx(3.0, abs=0.01)  # 1 s + the chain's 2 s tail


def test_mono_comes_out_stereo(tmp_path):
    src, dst = tmp_path / "in.npy", tmp_path / "out.npy"
    np.save(src, tone(channels=1)[0])
    code, res = run("process", "--in", str(src), "--out", str(dst), "--sr", str(SR), "--chain", "radio-voice")
    assert code == 0, res
    assert res.get("upmixed_to_stereo") is True and np.load(dst).shape[0] == 2


def test_unknown_builtin_is_refused(tmp_path):
    src, dst = tmp_path / "in.npy", tmp_path / "out.npy"
    np.save(src, tone(seconds=0.5))
    code, res = run("process", "--in", str(src), "--out", str(dst), "--sr", str(SR),
                    "--chain", json.dumps([{"builtin": "load_plugin", "path_to_plugin_file": "/x"}]))
    assert code == 1 and "not allowed" in res["error"]
    assert not dst.exists()


def test_unknown_chain_names_the_saved_ones(tmp_path):
    code, res = run("process", "--in", "x.npy", "--out", "y.npy", "--sr", "1", "--chain", "nope")
    assert code == 1 and "warm-master" in res["error"]


def test_peak_limit_never_exceeds_ceiling():
    x = tone(amp=0.99)
    x[:, 1000] = 1.5  # a spike
    y = vst_chain.peak_limit(x, SR, -1.0)
    assert vst_chain.peak_db(y) <= -1.0 + 1e-3
    quiet = slice(SR, 2 * SR)  # far from the spike, a -0.09 dB tone only drops to the ceiling
    assert np.max(np.abs(y[:, quiet])) == pytest.approx(10 ** (-1 / 20), rel=1e-3)


def test_relay_job_carries_settings(tmp_path):
    """A desktop-relay job file restores VST_CHAIN_HOME, so the relayed run sees the caller's own chains."""
    home = tmp_path / "home"
    (home / "chains").mkdir(parents=True)
    (home / "chains" / "mine.json").write_text(json.dumps({"description": "own", "chain": []}))
    job = tmp_path / "job.args.json"
    job.write_text(json.dumps({"argv": ["chains"], "env": {"VST_CHAIN_HOME": str(home), "PATH": "ignored"}}))
    env = {k: v for k, v in os.environ.items() if k != "VST_CHAIN_HOME"}
    p = subprocess.run([sys.executable, str(HERE / "vst_chain.py"), "--args-file", str(job)],
                       capture_output=True, text=True, env=env)
    res = json.loads(p.stdout.strip().splitlines()[-1])
    assert "mine" in {c["name"] for c in res["chains"]}

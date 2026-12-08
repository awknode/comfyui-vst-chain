"""The audio contract and engine boundary agreed in realartsbro/continuo#14 (review of 2026-12-07)."""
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


def tone(seconds=3.0, amp=0.3, channels=2, hz=220.0, phase=0.0):
    t = np.arange(int(SR * seconds)) / SR
    x = (amp * np.sin(2 * np.pi * hz * t + phase)).astype(np.float32)
    return np.tile(x, (channels, 1))


def run(*args, home):
    e = {**os.environ, "VST_CHAIN_NO_RELAY": "1", "VST_CHAIN_HOME": str(home)}
    p = subprocess.run([sys.executable, str(HERE / "vst_chain.py"), *args], capture_output=True, text=True, env=e)
    return p.returncode, json.loads(p.stdout.strip().splitlines()[-1])


def process(tmp_path, audio, *extra):
    src, dst = tmp_path / "in.npy", tmp_path / "out.npy"
    np.save(src, audio)
    code, res = run("process", "--in", str(src), "--out", str(dst), "--sr", str(SR), *extra, home=tmp_path)
    return code, res, (np.load(dst) if code == 0 else None)


def save_chain(home, name, data):
    (home / "chains").mkdir(exist_ok=True)
    (home / "chains" / f"{name}.json").write_text(json.dumps(data))


def independent_true_peak_db(a):
    from scipy.signal import resample_poly
    up = resample_poly(a.astype(np.float64), 8, 1, axis=1)  # 8x: finer than the engine's 4x
    return 20 * np.log10(np.abs(up).max())


# ---- 1. the artist's settings win -----------------------------------------------------------------------------
def test_off_applies_no_loudness_gain(tmp_path):
    quiet = tone(amp=0.02)
    code, res, _ = process(tmp_path, quiet, "--strict", "--chain", "warm-master", "--loudness", "off")
    assert code == 0, res
    assert "gain_to_target_db" not in res and res["settings"]["target_lufs"] is None
    assert res["loudness_status"] == "off"
    assert abs(res["lufs_out"] - res["lufs_in"]) < 3  # effects only: nowhere near the +12 dB of a -14 target


def test_chain_default_uses_chain_target(tmp_path):
    code, res, _ = process(tmp_path, tone(amp=0.02), "--strict", "--chain", "warm-master")
    assert code == 0, res
    assert res["settings"]["loudness"] == "chain" and res["settings"]["target_lufs"] == -14.0
    assert abs(res["lufs_out"] + 14) <= 0.5


def test_explicit_target_wins_over_chain(tmp_path):
    code, res, _ = process(tmp_path, tone(), "--strict", "--chain", "warm-master", "--loudness", "target",
                           "--lufs", "-20")
    assert code == 0 and abs(res["lufs_out"] + 20) <= 0.5


def test_chain_cannot_raise_ceiling_above_zero(tmp_path):
    save_chain(tmp_path, "hot", {"ceiling_db": 3, "chain": [{"builtin": "Gain", "gain_db": 0}]})
    code, res = run("chains", "--strict", home=tmp_path)
    row = next(c for c in res["chains"] if c["name"] == "hot")
    assert row["runnable"] is False and "ceiling_db" in row["reason"]
    code, res, _ = process(tmp_path, tone(), "--strict", "--chain", "hot")
    assert code == 1 and "ceiling_db" in res["error"]


def test_caller_ceiling_wins_over_chain(tmp_path):
    save_chain(tmp_path, "low", {"ceiling_db": -6, "chain": [{"builtin": "Gain", "gain_db": 0}]})
    code, res, _ = process(tmp_path, tone(amp=0.9), "--strict", "--chain", "low", "--ceiling", "-1")
    assert code == 0 and res["settings"]["ceiling_dbtp"] == -1.0 and res["settings"]["ceiling_source"] == "caller"
    code, res, _ = process(tmp_path, tone(amp=0.9), "--strict", "--chain", "low")
    assert res["settings"]["ceiling_dbtp"] == -6.0 and res["settings"]["ceiling_source"] == "chain"


# ---- 2. the peak promise: true peak ---------------------------------------------------------------------------
def test_true_peak_held_on_high_frequency_signal(tmp_path):
    # fs/4 sine at 45 degrees: samples land at 0.707 of the waveform's real peak (+3 dB of inter-sample overs)
    hot = tone(amp=1.3, hz=SR / 4, phase=np.pi / 4)
    assert independent_true_peak_db(hot) > 2.0
    code, res, out = process(tmp_path, hot, "--strict", "--chain", "warm-master", "--loudness", "off",
                             "--ceiling", "-1")
    assert code == 0, res
    assert res["true_peak_out_dbtp"] <= -1.0
    assert independent_true_peak_db(out) <= -1.0 + 0.1  # an independent 8x measurement agrees


def test_short_or_silent_audio_is_not_measurable(tmp_path):
    code, res, _ = process(tmp_path, tone(seconds=0.1), "--strict", "--chain", "warm-master", "--lufs", "-14")
    assert code == 0 and res["loudness_status"] == "not_measurable"
    code, res, _ = process(tmp_path, np.zeros((2, SR), np.float32), "--strict", "--chain", "warm-master",
                           "--lufs", "-14")
    assert code == 0 and res["loudness_status"] == "not_measurable"


# ---- 3. source scope and output -------------------------------------------------------------------------------
def test_more_than_two_channels_is_refused(tmp_path):
    code, res, _ = process(tmp_path, tone(seconds=1, channels=6), "--strict", "--chain", "warm-master")
    assert code == 1 and "6 channels" in res["error"]
    with pytest.raises(ValueError):
        vst_chain.check_channels(6)


def test_output_shape_is_reported(tmp_path):
    code, res, out = process(tmp_path, tone(seconds=2, channels=1), "--strict", "--chain", "big-room")
    assert code == 0
    assert res["upmixed_to_stereo"] is True and res["channels_out"] == 2 == out.shape[0]
    assert res["seconds_out"] == pytest.approx(4.0, abs=0.01)  # 2 s source + the chain's 2 s tail


# ---- 4. chain revision ----------------------------------------------------------------------------------------
def test_revision_changes_when_chain_is_edited(tmp_path):
    save_chain(tmp_path, "mine", {"chain": [{"builtin": "Gain", "gain_db": -3}]})
    r1 = next(c for c in run("chains", "--strict", home=tmp_path)[1]["chains"] if c["name"] == "mine")["revision"]
    assert r1 == next(c for c in run("chains", "--strict", home=tmp_path)[1]["chains"]
                      if c["name"] == "mine")["revision"]  # stable when nothing changed
    save_chain(tmp_path, "mine", {"chain": [{"builtin": "Gain", "gain_db": -6}]})
    r2 = next(c for c in run("chains", "--strict", home=tmp_path)[1]["chains"] if c["name"] == "mine")["revision"]
    assert r1 != r2
    code, res, _ = process(tmp_path, tone(), "--strict", "--chain", "mine", "--expect-revision", r1)
    assert code == 1 and "changed" in res["error"]
    code, res, _ = process(tmp_path, tone(), "--strict", "--chain", "mine", "--expect-revision", r2)
    assert code == 0 and res["revision"] == r2


def test_revision_follows_referenced_state_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("VST_CHAIN_HOME", str(tmp_path))
    vst_chain.set_home()
    fake = tmp_path / "Fake.vst3"
    fake.write_bytes(b"x")
    plugins = {"Fake": str(fake)}
    save_chain(tmp_path, "st", {"chain": [{"plugin": "Fake", "state": "p1"}]})
    assert vst_chain.inspect_chain("st", plugins)["runnable"] is False  # state missing
    (tmp_path / "states").mkdir()
    (tmp_path / "states" / "p1.bin").write_bytes(b"one")
    a = vst_chain.inspect_chain("st", plugins)
    (tmp_path / "states" / "p1.bin").write_bytes(b"two")
    b = vst_chain.inspect_chain("st", plugins)
    assert a["runnable"] and b["runnable"] and a["revision"] != b["revision"]


# ---- 5/6. chain list and engine boundary ----------------------------------------------------------------------
def test_chain_list_has_defaults_revision_and_runnable(tmp_path):
    code, res = run("chains", "--strict", home=tmp_path)
    rows = {c["name"]: c for c in res["chains"]}
    assert rows["warm-master"]["runnable"] is True and rows["warm-master"]["defaults"]["target_lufs"] == -14.0
    assert rows["warm-master"]["revision"].startswith("r1-")
    assert rows["plugin-example"]["runnable"] is False and "not installed" in rows["plugin-example"]["reason"]
    assert "/" not in json.dumps(res["chains"]) and "\\\\" not in json.dumps(res["chains"])  # no paths


@pytest.mark.parametrize("spec", ['[{"builtin": "Gain"}]', '{"chain": []}', "/etc/x.json", "../chains/x"])
def test_strict_refuses_inline_json_and_paths(tmp_path, spec):
    code, res, _ = process(tmp_path, tone(), "--strict", "--chain", spec)
    assert code == 1 and "no chain named" in res["error"]


@pytest.fixture
def fake_plugin(tmp_path, monkeypatch):
    """An installed 'plugin' (a file in a VST3 folder): enough for chain validation, which never loads plugins."""
    folder = tmp_path / "vst3"
    folder.mkdir()
    (folder / "Fake.vst3").write_bytes(b"x")
    monkeypatch.setenv("VST_CHAIN_PLUGIN_PATHS", str(folder))
    return folder / "Fake.vst3"


def test_installed_plugin_by_name_is_runnable(tmp_path, fake_plugin):
    (tmp_path / "states").mkdir()
    (tmp_path / "states" / "mine.bin").write_bytes(b"s")
    save_chain(tmp_path, "ok", {"chain": [{"plugin": "fake", "state": "mine"}]})
    row = next(c for c in run("chains", "--strict", home=tmp_path)[1]["chains"] if c["name"] == "ok")
    assert row["runnable"] is True, row


@pytest.mark.parametrize("stage", [
    "ABS_PLUGIN",                                   # the very same installed plugin, but by path
    {"plugin": "Fake", "state": "/etc/passwd"},
    {"plugin": "Fake", "state": "../../x"},
    {"plugin": "Fake", "preset": "C:\\presets\\x.vstpreset"},
    {"plugin": "Fake", "preset": "/tmp/x.vstpreset"},
    {"plugin": "Fak"},                              # no fuzzy matching in strict mode
])
def test_strict_chain_with_paths_is_not_runnable(tmp_path, fake_plugin, stage):
    if stage == "ABS_PLUGIN":
        stage = {"plugin": str(fake_plugin)}
    save_chain(tmp_path, "bad", {"chain": [stage]})
    row = next(c for c in run("chains", "--strict", home=tmp_path)[1]["chains"] if c["name"] == "bad")
    assert row["runnable"] is False, row
    assert str(tmp_path) not in json.dumps(row) and "/etc" not in json.dumps(row) and "presets\\\\" not in json.dumps(row)
    code, res, _ = process(tmp_path, tone(), "--strict", "--chain", "bad")
    assert code == 1 and "cannot run" in res["error"]


def test_report_is_path_free_in_strict_mode(tmp_path):
    code, res, _ = process(tmp_path, tone(), "--strict", "--chain", "warm-master")
    assert code == 0 and "in" not in res and "out" not in res and str(tmp_path) not in json.dumps(res)


# ---- 7. readiness ---------------------------------------------------------------------------------------------
def test_doctor_reports_this_interpreter(tmp_path):
    code, res = run("doctor", home=tmp_path)
    assert code == 0 and res["ok"] is True and res["engine"]["pack"] == vst_chain.VERSION


# ---- the node itself (no ComfyUI or torch needed for these parts) ---------------------------------------------
def _load_node_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("vst_chain_node", HERE / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_node_cache_key_follows_chain_edits(tmp_path, monkeypatch):
    monkeypatch.setenv("VST_CHAIN_HOME", str(tmp_path))
    node = _load_node_module()
    node.engine.set_home()
    save_chain(tmp_path, "mine", {"chain": [{"builtin": "Gain", "gain_db": -3}]})
    k1 = node.VSTChain.IS_CHANGED(chain="mine")
    assert k1 == node.VSTChain.IS_CHANGED(chain="mine")
    save_chain(tmp_path, "mine", {"chain": [{"builtin": "Gain", "gain_db": -4}]})
    assert node.VSTChain.IS_CHANGED(chain="mine") != k1


def test_node_refuses_more_than_two_channels_before_running():
    node = _load_node_module()

    class Wave:  # just enough of a tensor for the channel check, which runs before torch is touched
        shape = (1, 6, 48000)
    with pytest.raises(ValueError, match="6 channels"):
        node.VSTChain().run({"waveform": Wave(), "sample_rate": SR}, "warm-master", "off", -14.0, -1.0, -1.0)


def test_revision_is_the_same_from_node_and_worker(tmp_path, monkeypatch):
    """IS_CHANGED (ComfyUI's Python) and the chain list (the worker's Python) must agree on a chain's revision."""
    monkeypatch.setenv("VST_CHAIN_HOME", str(tmp_path))
    node = _load_node_module()
    node.engine.set_home()
    listed = next(c for c in run("chains", "--strict", home=tmp_path)[1]["chains"] if c["name"] == "warm-master")
    monkeypatch.setattr(node.engine, "_engine_versions", lambda: {"pack": node.engine.VERSION, "pedalboard": "other"})
    assert node.VSTChain.IS_CHANGED(chain="warm-master") == listed["revision"]


# ---- 6b. Info node modes are strict too (review of f3d8c1b) ----------------------------------------------------
@pytest.mark.parametrize("plugin", ["ABS_PLUGIN", "C:\\Program Files\\Common Files\\VST3\\Fake.vst3", "../vst3/Fake.vst3", "Fak"])
def test_strict_params_takes_installed_names_only(tmp_path, fake_plugin, plugin):
    if plugin == "ABS_PLUGIN":
        plugin = str(fake_plugin)  # the very same installed plugin, but by path: never loaded
    code, res = run("params", "--strict", "--plugin", plugin, home=tmp_path)
    assert code == 1 and ("not a path" in res["error"] or "not installed" in res["error"]), res
    assert str(tmp_path) not in res["error"] and "Program Files" not in res["error"]


def test_strict_list_returns_names_and_refuses_path_filters(tmp_path, fake_plugin):
    code, res = run("list", "--strict", home=tmp_path)
    assert code == 0 and res["plugins"] == ["Fake"] and str(tmp_path) not in json.dumps(res)
    code, res = run("list", "--strict", "--filter", str(fake_plugin.parent), home=tmp_path)
    assert code == 1 and "not a path" in res["error"]


def test_strip_paths_keeps_only_the_last_part():
    msg = vst_chain.strip_paths("ValueError: Fake: could not open C:\\Program Files\\VST3\\Fake.vst3 or /home/u/x.vst3")
    assert msg == "ValueError: Fake: could not open Fake.vst3 or x.vst3"


@pytest.mark.parametrize("mode,query", [("list", "eq"), ("params", "Fake"), ("chains", "")])
def test_info_node_runs_every_mode_strict(monkeypatch, mode, query):
    node = _load_node_module()
    seen = []
    monkeypatch.setattr(node, "_run", lambda args, *a, **k: seen.append(args) or {"ok": True})
    node.VSTChainInfo().run(mode, query)
    assert seen and "--strict" in seen[0], seen


@pytest.mark.parametrize("text,want", [
    ("open D:\\My Plugins\\VST3\\Fake.vst3 failed", "open Fake.vst3 failed"),
    ("state \\\\nas\\share\\states\\a.bin missing", "state a.bin missing"),
    ("no paths here: just words", "no paths here: just words"),
    ("mono and/or stereo, 1/2 speed", "mono and/or stereo, 1/2 speed"),
])
def test_strip_paths_cases(text, want):
    assert vst_chain.strip_paths(text) == want

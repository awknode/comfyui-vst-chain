"""Automation lanes: knobs that move over time, and the per-stage mix knob (0.3.0)."""
import importlib.util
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
CHAIN = [{"builtin": "Distortion", "drive_db": 20}, {"builtin": "Delay", "delay_seconds": 0.25, "feedback": 0.4, "mix": 0.4},
         {"builtin": "Reverb", "room_size": 0.7, "wet_level": 0.4}, {"builtin": "LowpassFilter", "cutoff_frequency_hz": 3000}]


def tone(seconds=3.0, amp=0.3, hz=220.0):
    t = np.arange(int(SR * seconds)) / SR
    return np.tile((amp * np.sin(2 * np.pi * hz * t) * (t < seconds / 2)).astype(np.float32), (2, 1))


def rms(x, a, b):
    seg = x[:, int(a * SR):int(b * SR)]
    return float(np.sqrt(np.mean(seg ** 2)))


def one_pass(chain, x):
    from pedalboard import Pedalboard
    built = vst_chain.build_chain(chain, {}, False)
    return Pedalboard([built[i][0] for i in sorted(built)])(x, SR, reset=True)


def staged(chain, x, lanes):
    built = vst_chain.build_chain(chain, {}, False)
    bound = vst_chain.bind_lanes(vst_chain.parse_automation({"lanes": lanes}), chain, built)
    return vst_chain.run_staged(chain, built, x, SR, bound)


def run(*args, home):
    e = {**os.environ, "VST_CHAIN_NO_RELAY": "1", "VST_CHAIN_HOME": str(home)}
    p = subprocess.run([sys.executable, str(HERE / "vst_chain.py"), *args], capture_output=True, text=True, env=e)
    return p.returncode, json.loads(p.stdout.strip().splitlines()[-1])


def test_lanes_that_do_not_move_match_the_one_pass_render():
    x = tone()
    lanes = [{"stage": 2, "param": "wet_level", "points": [[0, 0.4]]}, {"stage": 0, "param": "stage_mix", "points": [[0, 1]]}]
    assert np.array_equal(staged(CHAIN, x, lanes), one_pass(CHAIN, x))


def test_stage_mix_zero_is_the_chain_without_that_stage():
    x = tone()
    assert np.array_equal(staged(CHAIN, x, [{"stage": 0, "param": "stage_mix", "points": [[0, 0]]}]), one_pass(CHAIN[1:], x))


def test_a_moving_knob_changes_the_sound_where_it_moves():
    x = tone(4.0, hz=2000.0)
    chain = [{"builtin": "LowpassFilter", "cutoff_frequency_hz": 20000}]
    y = staged(chain, x, [{"stage": 0, "param": "cutoff_frequency_hz", "points": [[0, 1.0], [0.5, 1.0], [1.0, 0.1, "smooth"]]}])
    assert rms(y, 0.1, 0.4) > 4 * rms(y, 1.2, 1.8)   # open, then closed well below 2 kHz


def test_shapes_linear_smooth_hold():
    lane = vst_chain.parse_automation({"lanes": [{"stage": 0, "param": "p", "points": [[1, 0.0], [2, 1.0], [3, 0.0, "smooth"], [4, 1.0, "hold"]]}]})[0]
    pos = vst_chain.lane_positions(lane, np.array([0.0, 1.5, 2.5, 2.25, 3.5, 3.999, 4.0, 9.0]))
    assert pos[0] == 0.0 and pos[1] == pytest.approx(0.5)          # before the first point; linear midway
    assert pos[2] == pytest.approx(0.5) and pos[3] > 0.75          # smooth: same midpoint, eases out of 1
    assert pos[4] == 0.0 and pos[5] == 0.0 and pos[6] == 1.0        # hold jumps at the point
    assert pos[7] == 1.0                                            # stays at the last point


def test_two_points_at_one_time_jump():
    lane = vst_chain.parse_automation({"lanes": [{"stage": 0, "param": "p", "points": [[0, 0.2], [1, 0.2], [1, 0.9]]}]})[0]
    assert list(vst_chain.lane_positions(lane, np.array([0.99, 1.0, 1.5]))) == pytest.approx([0.2, 0.9, 0.9])


@pytest.mark.parametrize("doc, msg", [
    ({"lanes": "x"}, "expected"),
    ({"lanes": [{"stage": -1, "param": "mix", "points": [[0, 0]]}]}, "stage"),
    ({"lanes": [{"stage": 0, "param": "../x", "points": [[0, 0]]}]}, "param"),
    ({"lanes": [{"stage": 0, "param": "mix", "points": []}]}, "points"),
    ({"lanes": [{"stage": 0, "param": "mix", "points": [[1, 0], [0.5, 0]]}]}, "in order"),
    ({"lanes": [{"stage": 0, "param": "mix", "points": [[0, 1.5]]}]}, "0 to 1"),
    ({"lanes": [{"stage": 0, "param": "mix", "points": [[0, float("nan")]]}]}, "numbers"),
    ({"lanes": [{"stage": 0, "param": "mix", "points": [[0, 0, "bounce"]]}]}, "shape"),
    ({"lanes": [{"stage": 0, "param": "mix", "points": [[0, 0]]}, {"stage": 0, "param": "mix", "points": [[0, 1]]}]}, "two lanes"),
])
def test_bad_automation_is_refused(doc, msg):
    with pytest.raises(ValueError, match=msg):
        vst_chain.parse_automation(doc)


@pytest.mark.parametrize("lane, msg", [
    ({"stage": 9, "param": "mix", "points": [[0, 0]]}, "past the end"),
    ({"stage": 0, "param": "room_size", "points": [[0, 0]]}, "no movable knob"),
    ({"stage": 1, "param": "mix", "points": [[0, 0]]}, "bypassed"),
])
def test_lanes_must_fit_the_chain(lane, msg):
    chain = [{"builtin": "Distortion"}, {"builtin": "Delay", "bypass": True}]
    built = vst_chain.build_chain(chain, {}, False)
    with pytest.raises(ValueError, match=msg):
        vst_chain.bind_lanes(vst_chain.parse_automation({"lanes": [lane]}), chain, built)


def test_stage_mix_needs_a_stage_without_latency(monkeypatch):
    chain = [{"builtin": "Gain"}]
    built = vst_chain.build_chain(chain, {}, False)
    monkeypatch.setattr(vst_chain, "_latency", lambda fx: 64)
    with pytest.raises(ValueError, match="latency"):
        vst_chain.bind_lanes(vst_chain.parse_automation({"lanes": [{"stage": 0, "param": "stage_mix", "points": [[0, 0.5]]}]}), chain, built)
    with pytest.raises(ValueError, match="latency"):
        vst_chain.needs_staged([{"builtin": "Gain", "stage_mix": 0.5}], built, [])


def test_bad_stage_mix_makes_the_chain_not_runnable(tmp_path, monkeypatch):
    (tmp_path / "chains").mkdir()
    (tmp_path / "chains" / "m.json").write_text(json.dumps({"chain": [{"builtin": "Gain", "stage_mix": 2}]}))
    code, res = run("chains", "--strict", home=tmp_path)
    row = next(r for r in res["chains"] if r["name"] == "m")
    assert row["runnable"] is False and "stage_mix" in row["reason"]


def test_example_rack_is_transparent_at_rest():
    # Off stages pass the sound bit for bit; the open low-pass (20 kHz) leaves a 220 Hz tone within 0.01 dB.
    chain, _ = vst_chain.load_chain("automation-rack", strict=True)
    x = tone(2.0)
    built = vst_chain.build_chain(chain, {}, False)
    y = vst_chain.run_staged(chain, built, x, SR, [])
    rms = lambda a: float(np.sqrt(np.mean(a[:, SR // 10:SR] ** 2)))
    assert abs(20 * np.log10(rms(y) / rms(x))) < 0.01


def test_example_rack_lanes_are_heard():
    # The low-pass is played with its cutoff (swept down from open); drive, delay and reverb come in through their Mix.
    chain, _ = vst_chain.load_chain("automation-rack", strict=True)
    x = tone(2.0, hz=4000.0)
    for stage, param, pos in ((0, "stage_mix", 1), (1, "cutoff_frequency_hz", 0.3), (2, "stage_mix", 1), (3, "stage_mix", 1)):
        built = vst_chain.build_chain(chain, {}, False)
        lanes = vst_chain.parse_automation({"lanes": [{"stage": stage, "param": param, "points": [[0, pos]]}]})
        y = vst_chain.run_staged(chain, built, x, SR, vst_chain.bind_lanes(lanes, chain, built))
        assert np.max(np.abs(y[:, :x.shape[1]] - x)) > 0.01, stage


def test_strict_process_with_automation_reports_lanes_and_digest(tmp_path):
    src, dst, lanes = tmp_path / "in.npy", tmp_path / "out.npy", tmp_path / "lanes.json"
    np.save(src, tone(3.0))
    doc = {"lanes": [{"stage": 3, "param": "wet_level", "points": [[0, 0], [1, 0.6, "smooth"], [2, 0]]},
                     {"stage": 0, "param": "stage_mix", "points": [[0, 0], [1.5, 1]]}]}
    lanes.write_text(json.dumps(doc))
    code, res = run("process", "--strict", "--in", str(src), "--out", str(dst), "--sr", str(SR), "--chain", "automation-rack",
                    "--loudness", "off", "--automation", str(lanes), home=tmp_path)
    assert code == 0, res
    assert res["automation"]["lanes"] == 2 and len(res["automation"]["digest"]) == 64
    assert np.load(dst).shape[1] == int(SR * 5.0)            # 3 s plus the rack's 2 s tail
    lanes.write_text(json.dumps({"lanes": [{"stage": 3, "param": "wet_level", "points": [[0, 0.1]]}]}))
    code, res2 = run("process", "--strict", "--in", str(src), "--out", str(dst), "--sr", str(SR), "--chain", "automation-rack",
                     "--loudness", "off", "--automation", str(lanes), home=tmp_path)
    assert res2["automation"]["digest"] != res["automation"]["digest"]


def test_no_automation_keeps_the_report_unchanged(tmp_path):
    src, dst = tmp_path / "in.npy", tmp_path / "out.npy"
    np.save(src, tone(1.0))
    code, res = run("process", "--strict", "--in", str(src), "--out", str(dst), "--sr", str(SR), "--chain", "big-room",
                    "--loudness", "off", home=tmp_path)
    assert code == 0 and "automation" not in res


def test_knobs_lists_every_stage_with_mix_and_start_positions(tmp_path):
    code, res = run("knobs", "--strict", "--chain", "automation-rack", home=tmp_path)
    assert code == 0, res
    stages = res["stages"]
    assert [s["label"] for s in stages] == ["Distortion", "LowpassFilter", "Delay", "Reverb"]
    mix = {s["label"]: next(k for k in s["knobs"] if k["param"] == "stage_mix")["position"] for s in stages}
    assert mix == {"Distortion": 0.0, "LowpassFilter": 1.0, "Delay": 0.0, "Reverb": 0.0}
    cutoff = next(k for k in stages[1]["knobs"] if k["param"] == "cutoff_frequency_hz")
    assert cutoff["position"] == pytest.approx(1.0)
    wet = next(k for k in stages[3]["knobs"] if k["param"] == "wet_level")
    assert wet["position"] == pytest.approx(0.35) and res["shapes"] == ["linear", "smooth", "hold"]


def test_strict_knobs_refuses_paths(tmp_path):
    code, res = run("knobs", "--strict", "--chain", str(HERE / "examples" / "chains" / "big-room.json"), home=tmp_path)
    assert code == 1 and "/" not in res["error"]


def test_knob_scales_round_trip():
    for spec in (vst_chain.BUILTIN_KNOBS["Delay"]["delay_seconds"], vst_chain.BUILTIN_KNOBS["Reverb"]["wet_level"]):
        for pos in (0.0, 0.3, 1.0):
            assert vst_chain.value_to_knob(spec, vst_chain.knob_to_value(spec, pos)) == pytest.approx(pos)
    assert vst_chain.knob_to_value(vst_chain.BUILTIN_KNOBS["Bitcrush"]["bit_depth"], 0.5) == 8.0


def test_every_builtin_knob_is_a_real_attribute():
    import pedalboard
    for name, knobs in vst_chain.BUILTIN_KNOBS.items():
        fx = getattr(pedalboard, name)()
        for key in knobs:
            assert hasattr(fx, key), f"{name}.{key}"


def _load_node_module():
    spec = importlib.util.spec_from_file_location("vst_chain_node_auto", HERE / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_node_refuses_bad_automation_before_running(monkeypatch):
    node = _load_node_module()
    monkeypatch.setattr(node, "_run", lambda *a, **k: pytest.fail("must not run"))

    class Wave:
        shape = (1, 2, 48000)
    with pytest.raises(ValueError, match="0 to 1"):
        node.VSTChain().run({"waveform": Wave(), "sample_rate": SR}, "automation-rack", "off", -14.0, -1.0, -1.0,
                            automation=json.dumps({"lanes": [{"stage": 0, "param": "stage_mix", "points": [[0, 7]]}]}))


def test_node_offers_an_optional_automation_input():
    node = _load_node_module()
    assert "automation" in node.VSTChain.INPUT_TYPES()["optional"]

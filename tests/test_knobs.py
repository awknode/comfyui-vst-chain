"""Knobs per stage (0.4.0): one stage's knobs with the plugin's own value text, kept in a cache, and saving knob
positions with a chain (a plugin's on top of its state, a built-in's as its settings)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vst_chain  # noqa: E402
from tests.test_browser import bundle  # noqa: E402


class Param:
    def __init__(self, name, raw, steps=0x7fffffff, fmt=None):
        self.name, self.raw_value, self.num_steps = name, raw, steps
        self.fmt = fmt or (lambda x: f"{x * 20000:.0f} Hz")

    @property
    def string_value(self):
        return self.fmt(self.raw_value)

    def get_text_for_raw_value(self, x):
        return self.fmt(x)


class FakePlugin:
    reported_latency_samples = 0

    def __init__(self):
        self.parameters = {"cutoff": Param("Cutoff", 0.25),
                           "mode": Param("Mode", 0.0, steps=3, fmt=lambda x: ["Clean", "Warm", "Hot"][round(x * 2)]),
                           "flat": Param("Flat", 0.5, fmt=lambda x: "--")}


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "vst3"
    folder.mkdir()
    bundle(folder, "Verbmaster", '"Fx", "Reverb"')
    monkeypatch.setenv("VST_CHAIN_PLUGIN_PATHS", str(folder))
    monkeypatch.setenv("VST_CHAIN_HOME", str(tmp_path / "home"))
    vst_chain.set_home()
    monkeypatch.setattr(vst_chain, "_SCAN_RECENT", [0.0, None])
    loads = []
    real = vst_chain.build_stage

    def build(stage, plugins, strict=False):
        if "plugin" in stage:
            loads.append(dict(stage))
            fx = FakePlugin()
            for k, v in (stage.get("raw_params") or {}).items():
                fx.parameters[k].raw_value = v
            return fx, stage["plugin"]
        return real(stage, plugins, strict)
    monkeypatch.setattr(vst_chain, "build_stage", build)
    yield type("H", (), {"home": tmp_path / "home", "loads": loads, "folder": folder})
    monkeypatch.delenv("VST_CHAIN_HOME")
    vst_chain.set_home()


def test_plugin_knobs_carry_the_plugins_own_text_and_are_kept(home):
    res = vst_chain.stage_knobs({"plugin": "verbmaster"})
    knobs = {k["param"]: k for k in res["knobs"]}
    assert res["label"] == "verbmaster" and res["kind"] == "plugin" and res["count"] == 4
    assert knobs["stage_mix"]["position"] == 1.0
    assert knobs["cutoff"]["label"] == "Cutoff" and knobs["cutoff"]["text"] == "5000 Hz"
    assert len(knobs["cutoff"]["table"]) == 101 and knobs["cutoff"]["table"][50] == "10000 Hz"
    assert knobs["mode"]["steps"] == 3 and knobs["mode"]["table"] == ["Clean", "Warm", "Hot"]
    assert "table" not in knobs["flat"]                       # the same text everywhere says nothing
    assert len(home.loads) == 1
    assert vst_chain.stage_knobs({"plugin": "verbmaster"}, cached_only=True) == res and len(home.loads) == 1
    assert len(list((home.home / "cache" / "knobs").glob("*.json"))) == 1


def test_a_changed_plugin_file_reads_again(home, monkeypatch):
    monkeypatch.setattr(vst_chain, "_scan_recent", vst_chain.scan)
    vst_chain.stage_knobs({"plugin": "Verbmaster"})
    assert vst_chain.stage_knobs({"plugin": "Verbmaster"}, cached_only=True) is not None
    import os
    target = home.folder / "Verbmaster.vst3"
    os.utime(target, ns=(1, 1))
    assert vst_chain.stage_knobs({"plugin": "Verbmaster"}, cached_only=True) is None


def test_builtin_knobs_are_kept_too(home):
    assert vst_chain.stage_knobs({"builtin": "Reverb"}, cached_only=True) is None
    res = vst_chain.stage_knobs({"builtin": "Reverb"})
    keys = [k["param"] for k in res["knobs"]]
    assert keys[0] == "stage_mix" and "wet_level" in keys and "room_size" in keys
    assert vst_chain.stage_knobs({"builtin": "Reverb"}, cached_only=True) == res


def test_a_saved_stage_shows_its_own_settings(home):
    vst_chain.save_chain({"name": "mine", "stages": [{"plugin": "Verbmaster", "stage_mix": 0.5,
                                                      "knobs": {"cutoff": 0.75}},
                                                     {"builtin": "Delay", "knobs": {"mix": 0.2}}]})
    knobs = {k["param"]: k for k in vst_chain.stage_knobs({"chain": "mine", "stage": 0})["knobs"]}
    assert knobs["cutoff"]["position"] == 0.75 and knobs["stage_mix"]["position"] == 0.5
    delay = {k["param"]: k for k in vst_chain.stage_knobs({"chain": "mine", "stage": 1})["knobs"]}
    assert abs(delay["mix"]["position"] - 0.2) < 1e-6


def test_knob_edits_save_on_top_of_a_kept_state(home):
    (home.home / "states").mkdir(parents=True)
    (home.home / "states" / "warm.bin").write_bytes(b"s")
    (home.home / "chains").mkdir()
    (home.home / "chains" / "film.json").write_text(json.dumps({"chain": [
        {"plugin": "Verbmaster", "state": "warm", "raw_params": {"mode": 0.5}}]}))
    rev = vst_chain.inspect_chain("film")["revision"]
    vst_chain.save_chain({"name": "film", "replace": True, "base": {"name": "film", "revision": rev},
                          "stages": [{"keep": 0, "knobs": {"cutoff": 0.1, "stage_mix": 0.4}}, {"builtin": "Distortion", "knobs": {"drive_db": 0.5}}]})
    saved = json.loads((home.home / "chains" / "film.json").read_text())["chain"]
    assert saved[0] == {"plugin": "Verbmaster", "state": "warm", "raw_params": {"mode": 0.5, "cutoff": 0.1}, "stage_mix": 0.4}
    assert saved[1] == {"builtin": "Distortion", "drive_db": 30.0}


@pytest.mark.parametrize("knobs", [{"cutoff": 1.5}, {"cutoff": True}, {"../x": 0.5}, {"a b": 0.1}, [0.5],
                                   {f"k{i}": 0.1 for i in range(513)}])
def test_bad_knob_edits_are_refused(home, knobs):
    with pytest.raises(ValueError):
        vst_chain.save_chain({"name": "x", "stages": [{"plugin": "Verbmaster", "knobs": knobs}]})
    assert not (home.home / "chains" / "x.json").exists()


def test_a_builtin_knob_must_be_one_it_has(home):
    with pytest.raises(ValueError, match="no knob"):
        vst_chain.save_chain({"name": "x", "stages": [{"builtin": "Delay", "knobs": {"drive_db": 0.5}}]})


@pytest.mark.parametrize("spec", [{"plugin": "C:\\x\\y.vst3"}, {"plugin": "../y"}, {"chain": "../x", "stage": 0},
                                  {"chain": "mine", "stage": True}, {"builtin": "os.system"}, {}, {"plugin": "a", "builtin": "Gain"}])
def test_bad_specs_are_refused_before_any_load(home, spec):
    with pytest.raises(ValueError):
        vst_chain.stage_knobs(spec)
    assert home.loads == []

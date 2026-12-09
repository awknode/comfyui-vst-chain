"""The plugin browser and chain editor: plugin list, one chain's stages, saving a chain by plugin names (0.3.0)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import vst_chain  # noqa: E402

MODULEINFO = """{
  // JSON5, as the VST3 SDK writes it
  "Name": "%s",
  "Factory Info": { "Vendor": "%s", "URL": "https://example.com", },
  "Classes": [ { "Category": "Audio Module Class", "Name": "%s", "Sub Categories": [ %s ], }, ],
}"""


def bundle(folder, name, subs=None, vendor="Acme"):
    b = folder / f"{name}.vst3"
    (b / "Contents" / "Resources").mkdir(parents=True)
    if subs is not None:
        (b / "Contents" / "Resources" / "moduleinfo.json").write_text(MODULEINFO % (name, vendor, name, subs))
    return b


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "vst3"
    folder.mkdir()
    bundle(folder, "Verbmaster", '"Fx", "Reverb"')
    bundle(folder, "Bigsynth", '"Instrument", "Synth"', vendor="Synthco")
    bundle(folder, "Oldtape")                          # no moduleinfo.json: kind unknown
    monkeypatch.setenv("VST_CHAIN_PLUGIN_PATHS", str(folder))
    monkeypatch.setenv("VST_CHAIN_HOME", str(tmp_path / "home"))
    vst_chain.set_home()
    yield tmp_path / "home"
    monkeypatch.delenv("VST_CHAIN_HOME")
    vst_chain.set_home()


def test_plugin_list_has_kind_vendor_and_no_paths(home):
    res = vst_chain.plugin_rows()
    rows = {r["name"]: r for r in res["plugins"]}
    assert rows["Verbmaster"] == {"name": "Verbmaster", "kind": "effect", "vendor": "Acme"}
    assert rows["Bigsynth"]["kind"] == "instrument" and rows["Bigsynth"]["vendor"] == "Synthco"
    assert rows["Oldtape"]["kind"] == "unknown"
    assert "Reverb" in res["builtins"] and "wet_level" in res["movable"]["Reverb"]
    assert "/" not in json.dumps(res["plugins"])


def test_save_a_new_chain_by_names_and_read_it_back(home):
    res = vst_chain.save_chain({"name": "my-verb", "description": "Room then tape", "tail_seconds": 2,
                                "stages": [{"plugin": "verbmaster"}, {"builtin": "Delay", "bypass": True}, {"plugin": "Oldtape", "stage_mix": 0.5}]})
    assert res["saved"] == "my-verb" and res["replaced"] is False and res["chain"]["runnable"] is True
    saved = json.loads((home / "chains" / "my-verb.json").read_text())
    assert saved["chain"] == [{"plugin": "Verbmaster"}, {"builtin": "Delay", "bypass": True}, {"plugin": "Oldtape", "stage_mix": 0.5}]
    assert saved["description"] == "Room then tape" and saved["tail_seconds"] == 2
    detail = vst_chain.chain_detail("my-verb")
    assert [s["name"] for s in detail["stages"]] == ["Verbmaster", "Delay", "Oldtape"]
    assert detail["stages"][1]["bypass"] is True and detail["editable"] is True and detail["example"] is False


def test_edit_keeps_every_setting_of_kept_stages(home):
    (home / "chains").mkdir(parents=True)
    (home / "states").mkdir()
    (home / "states" / "warm.bin").write_bytes(b"s")
    (home / "chains" / "film.json").write_text(json.dumps({"description": "d", "target_lufs": -16, "chain": [
        {"plugin": "Verbmaster", "state": "warm", "params": {"mix": 40}}, {"builtin": "Reverb", "room_size": 0.9}]}))
    rev = vst_chain.inspect_chain("film")["revision"]
    vst_chain.save_chain({"name": "film", "replace": True, "base": {"name": "film", "revision": rev},
                          "stages": [{"keep": 1}, {"plugin": "Oldtape"}, {"keep": 0, "bypass": True}]})
    saved = json.loads((home / "chains" / "film.json").read_text())
    assert saved["chain"] == [{"builtin": "Reverb", "room_size": 0.9}, {"plugin": "Oldtape"},
                              {"plugin": "Verbmaster", "state": "warm", "params": {"mix": 40}, "bypass": True}]
    assert saved["target_lufs"] == -16 and saved["description"] == "d"
    kept = list((home / "chains" / ".history").glob("film.*.json"))
    assert len(kept) == 1 and json.loads(kept[0].read_text())["chain"][0]["state"] == "warm"   # the old one is kept


def test_edit_is_refused_when_the_chain_changed_since_it_was_opened(home):
    vst_chain.save_chain({"name": "c", "stages": [{"builtin": "Gain"}]})
    rev = vst_chain.inspect_chain("c")["revision"]
    vst_chain.save_chain({"name": "c", "replace": True, "stages": [{"builtin": "Reverb"}]})
    with pytest.raises(ValueError, match="changed since it was opened"):
        vst_chain.save_chain({"name": "c", "replace": True, "base": {"name": "c", "revision": rev}, "stages": [{"keep": 0}]})


@pytest.mark.parametrize("doc, msg", [
    ({"name": "../x", "stages": [{"builtin": "Gain"}]}, "not a path"),
    ({"name": "x.json", "stages": [{"builtin": "Gain"}]}, "not a path"),
    ({"name": "x", "stages": []}, "1 to"),
    ({"name": "x", "stages": [{"plugin": "C:\\\\Plugins\\\\Evil.vst3"}]}, "not a path"),
    ({"name": "x", "stages": [{"plugin": "NotInstalled"}]}, "not installed"),
    ({"name": "x", "stages": [{"plugin": "Bigsynth"}]}, "instrument"),
    ({"name": "x", "stages": [{"builtin": "os.system"}]}, "builtin is one of"),
    ({"name": "x", "stages": [{"builtin": "Gain", "plugin": "Verbmaster"}]}, "one of plugin"),
    ({"name": "x", "stages": [{"builtin": "Gain", "state": "../../secret"}]}, "unknown keys"),
    ({"name": "x", "stages": [{"keep": 0}]}, "keep is a stage index"),
    ({"name": "x", "stages": [{"builtin": "Gain", "stage_mix": 3}]}, "stage_mix"),
    ({"name": "x", "description": "see C:\\\\Users\\\\me\\\\notes.txt", "stages": [{"builtin": "Gain"}]}, "without paths"),
    ({"name": "x", "target_lufs": -99, "stages": [{"builtin": "Gain"}]}, "target_lufs"),
])
def test_bad_saves_are_refused(home, doc, msg):
    with pytest.raises(ValueError, match=msg):
        vst_chain.save_chain(doc)
    assert not (home / "chains" / "x.json").exists()


def test_a_name_in_use_needs_replace(home):
    vst_chain.save_chain({"name": "c", "stages": [{"builtin": "Gain"}]})
    with pytest.raises(ValueError, match="already exists"):
        vst_chain.save_chain({"name": "c", "stages": [{"builtin": "Reverb"}]})
    with pytest.raises(ValueError, match="already exists"):          # an example's name too
        vst_chain.save_chain({"name": "big-room", "stages": [{"builtin": "Reverb"}]})


def test_a_chain_written_with_paths_is_not_editable(home):
    (home / "chains").mkdir(parents=True)
    (home / "chains" / "hand.json").write_text(json.dumps({"chain": [{"plugin": "/opt/x/Verbmaster.vst3"}]}))
    detail = vst_chain.chain_detail("hand")
    assert detail["editable"] is False and "/" not in json.dumps(detail["stages"])
    rev = detail["revision"]
    with pytest.raises(ValueError, match="by path"):
        vst_chain.save_chain({"name": "hand2", "base": {"name": "hand", "revision": rev}, "stages": [{"keep": 0}]})


def test_examples_are_marked(home):
    assert vst_chain.chain_detail("big-room")["example"] is True


def test_cli_plugins_chain_and_save(home, tmp_path):
    import os
    import subprocess
    env = {**os.environ, "VST_CHAIN_NO_RELAY": "1"}

    def run(*args):
        p = subprocess.run([sys.executable, str(HERE / "vst_chain.py"), *args], capture_output=True, text=True, env=env)
        return p.returncode, json.loads(p.stdout.strip().splitlines()[-1])
    doc = tmp_path / "doc.json"
    doc.write_text(json.dumps({"name": "cli", "stages": [{"plugin": "Verbmaster"}]}))
    assert run("save", "--file", str(doc))[1]["saved"] == "cli"
    assert run("chain", "--name", "cli")[1]["stages"][0]["name"] == "Verbmaster"
    assert run("plugins")[1]["count"] == 3


def test_node_registers_the_browser_routes_only_inside_comfyui():
    spec = importlib.util.spec_from_file_location("vst_chain_node_browser", HERE / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # outside ComfyUI: no server, so no routes, and no error
    src = (HERE / "__init__.py").read_text()
    for route in ('"/vst_chain/plugins"', '"/vst_chain/chain"'):
        assert route in src


def test_kind_from_fl_studio_database_and_vendor_from_folder(home, tmp_path, monkeypatch):
    folder = Path(vst_chain.os.environ["VST_CHAIN_PLUGIN_PATHS"])
    bundle(folder / "Tapeco", "Tapeline")                     # vendor folder, no moduleinfo
    bundle(folder, "Padking")
    db = tmp_path / "fl"
    (db / "Effects" / "VST3").mkdir(parents=True)
    (db / "Generators" / "VST3").mkdir(parents=True)
    (db / "Effects" / "VST3" / "Tape Line.nfo").write_text("ps_name=Tape Line\nps_file_filename_0=C:\\\\VST3\\\\Tapeco\\\\Tapeline.vst3\\\\Contents\\\\x86_64-win\\\\Tapeline.vst3\n")
    (db / "Generators" / "VST3" / "Padking.nfo").write_text("ps_file_filename_0=C:\\\\VST3\\\\Padking.vst3\n")
    monkeypatch.setenv("VST_CHAIN_FL_PLUGIN_DB", str(db))
    rows = {r["name"]: r for r in vst_chain.plugin_rows()["plugins"]}
    assert rows["Tapeline"] == {"name": "Tapeline", "kind": "effect", "vendor": "Tapeco"}
    assert rows["Padking"]["kind"] == "instrument" and rows["Padking"]["vendor"] is None
    assert rows["Verbmaster"]["vendor"] == "Acme"                # moduleinfo wins over the folder
    with pytest.raises(ValueError, match="instrument"):
        vst_chain.save_chain({"name": "x", "stages": [{"plugin": "Padking"}]})

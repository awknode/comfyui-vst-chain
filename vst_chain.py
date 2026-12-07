"""vst_chain: run audio through your installed VST3 plugins, headless, with Spotify's pedalboard.

The ComfyUI nodes call this file in a separate process, so a crashing or hanging plugin can never take
ComfyUI down. It also works on its own from a terminal. Plugins are loaded in place, read-only: nothing
here moves, copies or writes plugin files.

  python vst_chain.py list [--filter TEXT]
  python vst_chain.py params --plugin NAME
  python vst_chain.py chains
  python vst_chain.py capture --plugin NAME --name STATE   (opens the plugin's window: pick a preset, close it)
  python vst_chain.py state --plugin NAME --out STATE [--params JSON] [--raw-params JSON] [--state-in STATE]
  python vst_chain.py process --in IN --out OUT --chain CHAIN [--sr N] [--lufs L] [--ceiling DB] [--tail S]

IN/OUT: .wav/.flac/.aiff/.mp3 (read) or .npy (float32, shape [channels, samples]; pass --sr).
CHAIN: a saved chain name (see `chains`), JSON text, or a .json path. A saved chain is
  {"description": "...", "target_lufs": -16, "tail_seconds": 1.0, "chain": [stages...]}; command-line values win.
Stages, in order:
  {"plugin": "MyCompressor", "params": {"mix": 50}, "preset": "/path/x.vstpreset", "state": "my-preset", "bypass": false}
  {"builtin": "Reverb", "room_size": 0.4}
Every command prints one JSON object on stdout. Errors: {"error": ...} and exit code 1.

Folders (VST_CHAIN_HOME, default: the "user" folder next to this file): chains/ for your chains and states/
for captured plugin states. The example chains in examples/chains are listed too. Extra plugin folders:
VST_CHAIN_PLUGIN_PATHS (separated like PATH).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples" / "chains"
SETTINGS_ENV = ("VST_CHAIN_HOME", "VST_CHAIN_PLUGIN_PATHS")  # carried across the Windows desktop relay


def set_home() -> None:
    global HOME, CHAINS, STATES, JOBS
    HOME = Path(os.environ.get("VST_CHAIN_HOME") or HERE / "user")
    CHAINS, STATES, JOBS = HOME / "chains", HOME / "states", HOME / "jobs"


set_home()


def vst3_roots() -> list[Path]:
    """The standard VST3 folders of this OS, plus VST_CHAIN_PLUGIN_PATHS."""
    extra = [Path(p) for p in os.environ.get("VST_CHAIN_PLUGIN_PATHS", "").split(os.pathsep) if p]
    if os.name == "nt":
        std = [r"%CommonProgramFiles%\VST3", r"%CommonProgramFiles(x86)%\VST3", r"%LOCALAPPDATA%\Programs\Common\VST3"]
        return extra + [Path(os.path.expandvars(p)) for p in std]
    if sys.platform == "darwin":
        return extra + [Path("/Library/Audio/Plug-Ins/VST3"), Path.home() / "Library/Audio/Plug-Ins/VST3"]
    return extra + [Path.home() / ".vst3", Path("/usr/lib/vst3"), Path("/usr/local/lib/vst3")]


# pedalboard's own effects that are safe to build from JSON (no file or network access).
BUILTINS = {
    "Bitcrush", "Chorus", "Clipping", "Compressor", "Delay", "Distortion", "Gain", "GSMFullRateCompressor",
    "HighShelfFilter", "HighpassFilter", "Invert", "LadderFilter", "Limiter", "LowShelfFilter", "LowpassFilter",
    "MP3Compressor", "NoiseGate", "PeakFilter", "Phaser", "PitchShift", "Resample", "Reverb",
}


def out(obj: dict, code: int = 0) -> None:
    sys.stdout.write(json.dumps(obj, default=str) + "\n")
    sys.stdout.flush()
    sys.exit(code)


def scan() -> dict[str, str]:
    """Plugin name (bundle stem) -> path. Bundles nested inside another bundle are skipped."""
    found: dict[str, str] = {}
    for root in vst3_roots():
        if not root.is_dir():
            continue
        for p in root.rglob("*.vst3"):
            rel = p.relative_to(root).parts[:-1]
            if any(part.lower().endswith(".vst3") for part in rel):
                continue
            if p.is_dir() and os.name == "nt":  # bundle: pedalboard on Windows only opens the binary inside it
                inner = p / "Contents" / "x86_64-win" / p.name
                if not inner.is_file():
                    continue
                p_load = inner
            else:
                p_load = p  # macOS and Linux open the bundle folder itself
            found.setdefault(p.stem, str(p_load))
    return dict(sorted(found.items(), key=lambda kv: kv[0].lower()))


def resolve(name: str, plugins: dict[str, str]) -> str:
    if Path(name).suffix.lower() == ".vst3" and Path(name).exists():
        return name
    if name in plugins:
        return plugins[name]
    low = {k.lower(): v for k, v in plugins.items()}
    if name.lower() in low:
        return low[name.lower()]
    close = [k for k in plugins if name.lower() in k.lower()]
    if len(close) == 1:
        return plugins[close[0]]
    raise ValueError(f"plugin {name!r} not found" + (f"; did you mean one of {close[:12]}" if close else ""))


def load(name: str, plugins: dict[str, str], plugin_name: str | None = None):
    import pedalboard
    path = resolve(name, plugins)
    try:
        return pedalboard.load_plugin(path, plugin_name=plugin_name) if plugin_name else pedalboard.load_plugin(path)
    except ValueError as e:  # shell bundles (e.g. WaveShell) hold several plugins: the message lists them
        raise ValueError(f"{Path(path).stem}: {e}") from None


def describe(plugin) -> list[dict]:
    rows = []
    for key, p in plugin.parameters.items():
        row = {"name": key, "label": getattr(p, "name", key)}
        try:
            row["value"] = getattr(plugin, key)
        except Exception:
            pass
        vv = getattr(p, "valid_values", None)
        if vv and len(vv) <= 64:
            row["valid_values"] = list(vv)
        for attr in ("min_value", "max_value", "units", "label"):
            v = getattr(p, attr, None)
            if v not in (None, ""):
                row["range_" + attr if attr in ("min_value", "max_value") else attr] = v
        rows.append(row)
    return rows


def read_audio(path: str, sr: int | None) -> tuple[np.ndarray, int]:
    if path.lower().endswith(".npy"):
        if not sr:
            raise ValueError("--sr is required with .npy input")
        a = np.load(path).astype(np.float32)
        return (a[None, :] if a.ndim == 1 else a), int(sr)
    from pedalboard.io import AudioFile
    with AudioFile(path) as f:
        return f.read(f.frames).astype(np.float32), int(f.samplerate)


def write_audio(path: str, audio: np.ndarray, sr: int) -> None:
    if path.lower().endswith(".npy"):
        np.save(path, audio.astype(np.float32))
        return
    from pedalboard.io import AudioFile
    with AudioFile(path, "w", sr, audio.shape[0]) as f:
        f.write(audio)


def lufs(audio: np.ndarray, sr: int) -> float | None:
    try:
        import pyloudnorm
        v = pyloudnorm.Meter(sr).integrated_loudness(audio.T.astype(np.float64))
        return None if not np.isfinite(v) else round(float(v), 2)
    except Exception:
        return None


def peak_db(audio: np.ndarray) -> float:
    p = float(np.max(np.abs(audio))) if audio.size else 0.0
    return round(20 * np.log10(p), 2) if p > 0 else -120.0


def peak_limit(audio: np.ndarray, sr: int, ceiling_db: float, lookahead_ms: float = 5.0) -> np.ndarray:
    """Transparent look-ahead limiter: gain dips only around peaks, never above the ceiling (sample peak)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    ceil = 10 ** (ceiling_db / 20)
    env = np.max(np.abs(audio), axis=0)
    need = np.minimum(1.0, ceil / np.maximum(env, 1e-12))
    n = max(1, int(sr * lookahead_ms / 1000))
    gain = uniform_filter1d(minimum_filter1d(need, size=2 * n + 1, mode="nearest"), size=n, mode="nearest")
    gain = np.minimum(gain, need)  # guarantee: never above the ceiling
    return (audio * gain[None, :]).astype(np.float32)


def state_path(name: str) -> Path:
    """A bare name ("my-preset") lives in <home>/states/<name>.bin; a full path is used as given."""
    p = Path(name)
    return p if p.is_absolute() else STATES / (name if name.endswith(".bin") else name + ".bin")


def _own_windows() -> int:
    """How many visible top-level windows this process has (Windows only; -1 elsewhere)."""
    if os.name != "nt":
        return -1
    import ctypes
    from ctypes import wintypes
    user32, me, count = ctypes.windll.user32, os.getpid(), [0]

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(h, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value == me and user32.IsWindowVisible(h):
            count[0] += 1
        return True
    user32.EnumWindows(cb, 0)
    return count[0]


def cmd_capture(a) -> None:
    """Open the plugin's own window; save its full state every 2 s while open and once more at the end.

    Ends when the window is closed, when it disappears (some plugins close without telling the host),
    when states/<name>.done appears, or after --minutes. A hang or kill can no longer lose the preset.
    """
    import threading
    import time
    plugin = load(a.plugin, scan(), a.plugin_name)
    before = {k: getattr(plugin, k, None) for k in plugin.parameters}
    if a.state_in:
        plugin.raw_state = state_path(a.state_in).read_bytes()
    dst = state_path(a.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    done_flag = dst.with_suffix(".done")
    done_flag.unlink(missing_ok=True)
    close, why = threading.Event(), ["window closed"]

    def watch():
        seen, gone_since, deadline = False, None, time.monotonic() + a.minutes * 60
        while not close.is_set():
            time.sleep(2)
            try:
                dst.write_bytes(plugin.raw_state)  # rolling save
            except Exception:
                pass
            n = _own_windows()
            seen = seen or n > 0
            gone_since = (gone_since or time.monotonic()) if (seen and n == 0) else None
            if done_flag.exists():
                why[0] = "done flag"
            elif gone_since and time.monotonic() - gone_since > 3:
                why[0] = "window disappeared"
            elif time.monotonic() > deadline:
                why[0] = f"timeout {a.minutes} min"
            else:
                continue
            close.set()
    threading.Thread(target=watch, daemon=True).start()
    plugin.show_editor(close)  # returns on window close or when `close` is set
    close.set()
    dst.write_bytes(plugin.raw_state)
    done_flag.unlink(missing_ok=True)
    changed = {k: getattr(plugin, k, None) for k in plugin.parameters if getattr(plugin, k, None) != before.get(k)}
    out({"saved": str(dst), "bytes": dst.stat().st_size, "ended_by": why[0], "changed_params": changed})


# ---- Desktop-session relay -------------------------------------------------------------------------------------
# Some plugins (several GUI frameworks, license checks) only initialise inside a logged-in desktop
# session. ComfyUI already runs there. Anything started elsewhere (SSH = session 0) re-runs itself through a one-shot
# interactive scheduled task and returns that run's output, so every caller gets the same, working environment.
def _session_id() -> int:
    if os.name != "nt":
        return 1
    import ctypes
    sid = ctypes.c_ulong()
    ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid))
    return sid.value


def _relay(argv: list[str], timeout_s: int) -> None:
    import subprocess
    import time
    import uuid
    JOBS.mkdir(parents=True, exist_ok=True)
    jid = uuid.uuid4().hex[:12]
    args_f, out_f, cmd_f = JOBS / f"{jid}.args.json", JOBS / f"{jid}.out", JOBS / f"{jid}.cmd"
    env = {k: os.environ[k] for k in SETTINGS_ENV if os.environ.get(k)}
    args_f.write_text(json.dumps({"argv": argv, "env": env}), "utf-8")
    cmd_f.write_text(f'@"{sys.executable}" "{Path(__file__).resolve()}" --args-file "{args_f}" > "{out_f}.part" 2>nul\r\n'
                     f'@move /y "{out_f}.part" "{out_f}" >nul\r\n', "utf-8")
    task = f"VSTChain-{jid}"
    try:
        subprocess.run(["schtasks", "/Create", "/F", "/TN", task, "/TR", f'"{cmd_f}"', "/SC", "ONCE", "/ST", "23:59",
                        "/IT"], capture_output=True, check=True)
        subprocess.run(["schtasks", "/Run", "/TN", task], capture_output=True, check=True)
        end = time.monotonic() + timeout_s
        while not out_f.exists():
            if time.monotonic() > end:
                out({"error": f"desktop-session run gave no result in {timeout_s}s (is someone signed in on "
                              "this PC's desktop? a plugin may be showing a license dialog there)"}, 1)
            time.sleep(0.5)
        text = out_f.read_text("utf-8", "replace").strip().splitlines()
        sys.stdout.write((text[-1] if text else json.dumps({"error": "desktop-session run printed nothing"})) + "\n")
        sys.exit(1 if not text or '"error"' in text[-1][:12] else 0)
    finally:
        subprocess.run(["schtasks", "/Delete", "/F", "/TN", task], capture_output=True)
        for f in (args_f, cmd_f, out_f):
            try:
                f.unlink()
            except OSError:
                pass


def build_stage(stage: dict, plugins: dict[str, str]):
    import pedalboard
    if "builtin" in stage:
        name = stage["builtin"]
        if name not in BUILTINS:
            raise ValueError(f"builtin {name!r} not allowed; use one of {sorted(BUILTINS)}")
        kwargs = {k: v for k, v in stage.items() if k not in ("builtin", "bypass")}
        return getattr(pedalboard, name)(**kwargs), name
    if "plugin" not in stage:
        raise ValueError(f"stage needs 'plugin' or 'builtin': {stage}")
    plugin = load(stage["plugin"], plugins, stage.get("plugin_name"))
    if getattr(plugin, "is_instrument", False):
        raise ValueError(f"{stage['plugin']} is an instrument, not an effect; this tool processes audio only")
    if stage.get("state"):  # a state captured with `capture` (e.g. a factory preset picked in the plugin's own UI)
        plugin.raw_state = state_path(stage["state"]).read_bytes()
    if stage.get("preset"):
        plugin.load_preset(stage["preset"])
    for key, value in (stage.get("params") or {}).items():
        if key not in plugin.parameters:
            raise ValueError(f"{stage['plugin']}: no parameter {key!r}; run params to list them")
        setattr(plugin, key, value)
    for key, value in (stage.get("raw_params") or {}).items():  # exact normalised 0..1 values
        if key not in plugin.parameters:
            raise ValueError(f"{stage['plugin']}: no parameter {key!r}; run params to list them")
        plugin.parameters[key].raw_value = float(value)
    return plugin, stage["plugin"]


def chain_files() -> dict[str, Path]:
    """Saved chains by name: yours (<home>/chains) override the examples of the same name."""
    found = {}
    for d in (EXAMPLES, CHAINS):
        if d.is_dir():
            found.update({f.stem: f for f in sorted(d.glob("*.json"))})
    return dict(sorted(found.items()))


def load_chain(spec: str) -> tuple[list, dict]:
    """A named chain, a .json path, or inline JSON. Returns (stages, defaults)."""
    import re
    spec = spec.strip()
    named = chain_files()
    if re.fullmatch(r"[\w.-]+", spec) and spec in named:
        data = json.loads(named[spec].read_text("utf-8"))
    elif spec.endswith(".json") and Path(spec).is_file():
        data = json.loads(Path(spec).read_text("utf-8"))
    elif spec[:1] in "[{":
        data = json.loads(spec)
    else:
        raise ValueError(f"no chain named {spec!r}; saved chains: {sorted(named)}")
    if isinstance(data, list):
        return data, {}
    stages = data.get("chain") or [data]
    return stages, {k: v for k, v in data.items() if k != "chain"}


def cmd_chains() -> None:
    rows = []
    for name, f in chain_files().items():
        try:
            stages, d = load_chain(name)
            rows.append({"name": name, "example": f.parent == EXAMPLES, "description": d.get("description", ""),
                         "stages": [st.get("plugin") or st.get("builtin") for st in stages],
                         "target_lufs": d.get("target_lufs"), "tail_seconds": d.get("tail_seconds")})
        except Exception as e:
            rows.append({"name": name, "error": str(e)})
    out({"count": len(rows), "chains": rows})


def cmd_process(a) -> None:
    plugins = scan()
    chain, defaults = load_chain(a.chain)
    if a.lufs is None and defaults.get("target_lufs") is not None:
        a.lufs = float(defaults["target_lufs"])
    if a.tail <= 0 and defaults.get("tail_seconds"):
        a.tail = float(defaults["tail_seconds"])
    if a.ceiling == -1.0 and defaults.get("ceiling_db") is not None:
        a.ceiling = float(defaults["ceiling_db"])
    audio, sr = read_audio(a.inp, a.sr)
    report = {"in": a.inp, "sr": sr, "channels": int(audio.shape[0]), "seconds": round(audio.shape[1] / sr, 3),
              "lufs_in": lufs(audio, sr), "peak_in_db": peak_db(audio), "stages": []}
    if a.tail > 0:
        audio = np.concatenate([audio, np.zeros((audio.shape[0], int(a.tail * sr)), np.float32)], axis=1)
    from pedalboard import Pedalboard
    stages = []
    for st in chain:
        if st.get("bypass"):
            report["stages"].append({"stage": st.get("plugin") or st.get("builtin"), "bypassed": True})
            continue
        fx, label = build_stage(st, plugins)
        stages.append(fx)
        report["stages"].append({"stage": label})
    if audio.shape[0] == 1 and stages:
        audio = np.repeat(audio, 2, axis=0)  # most effects expect stereo; a mono source comes out stereo
        report["upmixed_to_stereo"] = True
    result = Pedalboard(stages)(audio, sr, reset=True) if stages else audio
    # Loudness to target, then a transparent look-ahead peak limiter (pedalboard's Limiter is a compressor plus a
    # limiter with make-up gain, so it raises loudness). Two passes: limiting lowers loudness a little.
    for _ in range(2 if a.lufs is not None else 1):
        if a.lufs is not None:
            now = lufs(result, sr)
            if now is not None:
                g = a.lufs - now
                result = result * (10 ** (g / 20))
                report["gain_to_target_db"] = round(report.get("gain_to_target_db", 0) + g, 2)
        if peak_db(result) > a.ceiling:
            result = peak_limit(result, sr, a.ceiling)
            report["ceiling_limited"] = True
    write_audio(a.out, result.astype(np.float32), sr)
    report.update(out=a.out, lufs_out=lufs(result, sr), peak_out_db=peak_db(result),
                  seconds_out=round(result.shape[1] / sr, 3))
    out(report)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("--filter", default="")
    p = sub.add_parser("params"); p.add_argument("--plugin", required=True); p.add_argument("--plugin-name")
    p = sub.add_parser("capture"); p.add_argument("--plugin", required=True); p.add_argument("--name", required=True)
    p.add_argument("--plugin-name"); p.add_argument("--state-in"); p.add_argument("--minutes", type=float, default=20)
    sub.add_parser("chains")
    p = sub.add_parser("state"); p.add_argument("--plugin", required=True); p.add_argument("--out", required=True)
    p.add_argument("--plugin-name"); p.add_argument("--state-in"); p.add_argument("--params", default="{}")
    p.add_argument("--raw-params", default="{}", help="normalised 0..1 values, exact (what presets store)")
    p = sub.add_parser("process")
    p.add_argument("--in", dest="inp", required=True); p.add_argument("--out", required=True)
    p.add_argument("--chain", required=True); p.add_argument("--sr", type=int)
    p.add_argument("--lufs", type=float); p.add_argument("--ceiling", type=float, default=-1.0)
    p.add_argument("--tail", type=float, default=0.0)
    argv = sys.argv[1:]
    if argv[:1] == ["--args-file"]:  # the desktop-session side of a relay
        job = json.loads(Path(argv[1]).read_text("utf-8"))
        argv = job["argv"]
        os.environ.update({k: v for k, v in job.get("env", {}).items() if k in SETTINGS_ENV})
        set_home()
    elif os.name == "nt" and _session_id() == 0 and os.environ.get("VST_CHAIN_NO_RELAY") != "1":
        a = ap.parse_args(argv)  # validate here, run there
        _relay(argv, int((a.minutes * 60 + 120) if a.cmd == "capture" else 900))
    a = ap.parse_args(argv)
    try:
        if a.cmd == "list":
            pl = scan()
            names = [n for n in pl if a.filter.lower() in n.lower()]
            out({"count": len(names), "plugins": names})
        elif a.cmd == "params":
            plugin = load(a.plugin, scan(), a.plugin_name)
            out({"plugin": a.plugin, "is_instrument": bool(getattr(plugin, "is_instrument", False)),
                 "parameters": describe(plugin)})
        elif a.cmd == "chains":
            cmd_chains()
        elif a.cmd == "state":
            plugin = load(a.plugin, scan(), a.plugin_name)
            if a.state_in:
                plugin.raw_state = state_path(a.state_in).read_bytes()
            for k, v in json.loads(a.params).items():
                setattr(plugin, k, v)
            for k, v in json.loads(a.raw_params).items():
                plugin.parameters[k].raw_value = float(v)
            raw = plugin.raw_state
            dst = state_path(a.out)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            a.out = str(dst)
            out({"saved": a.out, "bytes": len(raw), "head": raw[:200].decode("latin-1")})
        elif a.cmd == "capture":
            cmd_capture(a)
        else:
            cmd_process(a)
    except SystemExit:
        raise
    except BaseException as e:
        out({"error": f"{type(e).__name__}: {e}"}, 1)


if __name__ == "__main__":
    main()

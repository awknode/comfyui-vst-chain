"""vst_chain: run audio through your installed VST3 plugins, headless, with Spotify's pedalboard.

The ComfyUI nodes call this file in a separate process, so a crashing or hanging plugin can never take
ComfyUI down. It also works on its own from a terminal. Plugins are loaded in place, read-only: nothing
here moves, copies or writes plugin files.

  python vst_chain.py list [--filter TEXT]
  python vst_chain.py params --plugin NAME
  python vst_chain.py list [--filter TEXT] [--strict]   (installed plugin names)
  python vst_chain.py params --plugin NAME [--strict]   (one plugin's parameters)
  python vst_chain.py chains [--strict]        (names, defaults, revision, runnable + reason)
  python vst_chain.py doctor                   (can this Python run the engine?)
  python vst_chain.py capture --plugin NAME --name STATE   (opens the plugin's window: pick a preset, close it)
  python vst_chain.py state --plugin NAME --out STATE [--params JSON] [--raw-params JSON] [--state-in STATE]
  python vst_chain.py process --in IN --out OUT --chain CHAIN [--sr N] [--loudness chain|off|target] [--lufs L]
                     [--ceiling DBTP] [--tail S] [--expect-revision R] [--strict]

IN/OUT: .wav/.flac/.aiff/.mp3 (read) or .npy (float32, shape [channels, samples]; pass --sr).
CHAIN: a saved chain name (see `chains`), JSON text, or a .json path. A saved chain is
  {"description": "...", "target_lufs": -16, "tail_seconds": 1.0, "chain": [stages...]}; command-line values win.
Stages, in order:
  {"plugin": "MyCompressor", "params": {"mix": 50}, "preset": "/path/x.vstpreset", "state": "my-preset", "bypass": false}
  {"builtin": "Reverb", "room_size": 0.4}
Every command prints one JSON object on stdout. Errors: {"error": ...} and exit code 1.

Audio contract (process): mono or stereo only (more channels are refused). Effects make mono stereo, and a
tail makes the result longer. Loudness has three cases: chain (the chain's target_lufs, if any), off (effects
and ceiling only) and target (--lufs). The ceiling is a TRUE-PEAK ceiling (4x oversampled), held by a look-ahead
limiter plus a final check; the caller's ceiling always wins over the chain's, and no chain can set it above
0 dBTP. Loudness is a target: very short or silent audio reports loudness_status "not_measurable".

Folders (VST_CHAIN_HOME, default: the "user" folder next to this file): chains/ for your chains and states/
for captured plugin states. The example chains in examples/chains are listed too. Extra plugin folders:
VST_CHAIN_PLUGIN_PATHS (separated like PATH).
"""
from __future__ import annotations

import argparse
import json
import re
import os
import sys
from pathlib import Path

import numpy as np

VERSION = "0.2.1"
HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples" / "chains"
SETTINGS_ENV = ("VST_CHAIN_HOME", "VST_CHAIN_PLUGIN_PATHS")  # carried across the Windows desktop relay
MAX_CHANNELS = 2          # mono or stereo in; more channels are refused, never folded down silently
TRUE_PEAK_OVERSAMPLE = 4  # ITU-R BS.1770 true-peak estimate
NAME_RE = r"[A-Za-z0-9][\w.-]{0,79}"  # a bare chain/state/preset name: no folders, no paths


def set_home() -> None:
    global HOME, CHAINS, STATES, PRESETS, JOBS
    HOME = Path(os.environ.get("VST_CHAIN_HOME") or HERE / "user")
    CHAINS, STATES, PRESETS, JOBS = HOME / "chains", HOME / "states", HOME / "presets", HOME / "jobs"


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


def resolve(name: str, plugins: dict[str, str], strict: bool = False) -> str:
    """Strict (the ComfyUI node and route): only an installed plugin's exact name, case ignored."""
    if strict:
        if any(c in str(name) for c in "/\\:"):
            raise ValueError("a plugin is given by its installed name, not a path")
        hit = plugins.get(name) or {k.lower(): v for k, v in plugins.items()}.get(str(name).lower())
        if not hit:
            raise ValueError(f"plugin {name!r} is not installed in a VST3 folder")
        return hit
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


_PATH_RE = re.compile(
    r"(?:[A-Za-z]:|\\\\[^\\\s]+)\\(?:[^\\\n\"'<>|:*?]+\\)*[^\\\s\"'<>|:*?]*"  # Windows: folders may hold spaces
    r"|(?<![\w.])/(?:[^/\s\"'<>|]+/)*[^/\s\"'<>|]*")  # POSIX: only where a path can start


def strip_paths(text: str) -> str:
    """Strict-mode errors: keep only the last part of anything that looks like a path."""
    return _PATH_RE.sub(lambda m: re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1] or "<path>", text)


def load(name: str, plugins: dict[str, str], plugin_name: str | None = None, strict: bool = False):
    import pedalboard
    path = resolve(name, plugins, strict)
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


def check_channels(n: int) -> None:
    if not 1 <= n <= MAX_CHANNELS:
        raise ValueError(f"audio has {n} channels; only mono or stereo is supported (mix it down first)")


def read_audio(path: str, sr: int | None) -> tuple[np.ndarray, int]:
    if path.lower().endswith(".npy"):
        if not sr:
            raise ValueError("--sr is required with .npy input")
        a = np.load(path).astype(np.float32)
        a = a[None, :] if a.ndim == 1 else a
        sr = int(sr)
    else:
        from pedalboard.io import AudioFile
        with AudioFile(path) as f:
            a, sr = f.read(f.frames).astype(np.float32), int(f.samplerate)
    if a.ndim != 2:
        raise ValueError(f"audio must be [channels, samples], got shape {list(a.shape)}")
    check_channels(a.shape[0])
    return a, sr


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


def true_peak_envelope(audio: np.ndarray) -> np.ndarray:
    """Per-sample true-peak magnitude (max over channels) from a 4x oversampled signal (ITU-R BS.1770-4)."""
    from scipy.signal import resample_poly
    n = audio.shape[1]
    if n == 0:
        return np.zeros(0)
    up = np.abs(resample_poly(audio.astype(np.float64), TRUE_PEAK_OVERSAMPLE, 1, axis=1)).max(axis=0)
    up = up[: n * TRUE_PEAK_OVERSAMPLE].reshape(n, TRUE_PEAK_OVERSAMPLE).max(axis=1)
    # an inter-sample peak sits between two samples: let both see it
    env = np.maximum(up, np.abs(audio).max(axis=0))
    env[1:] = np.maximum(env[1:], up[:-1])
    return env


def true_peak_db(audio: np.ndarray) -> float:
    env = true_peak_envelope(audio) if audio.size else np.zeros(0)
    p = float(env.max()) if env.size else 0.0
    return round(20 * np.log10(p), 2) if p > 0 else -120.0


def peak_limit(audio: np.ndarray, sr: int, ceiling_db: float, lookahead_ms: float = 5.0) -> np.ndarray:
    """Transparent look-ahead TRUE-PEAK limiter: gain dips only around peaks.

    The gain curve is built from the 4x oversampled envelope, then the result is measured again the same way
    and any remainder (smoothing, filter ringing) is removed with a final static trim, so the returned audio's
    true peak is at or below the ceiling.
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    ceil = 10 ** (ceiling_db / 20)
    need = np.minimum(1.0, ceil / np.maximum(true_peak_envelope(audio), 1e-12))
    n = max(1, int(sr * lookahead_ms / 1000))
    gain = uniform_filter1d(minimum_filter1d(need, size=2 * n + 1, mode="nearest"), size=n, mode="nearest")
    gain = np.minimum(gain, need)
    out_ = (audio * gain[None, :]).astype(np.float32)
    for _ in range(4):
        over = true_peak_db(out_) - ceiling_db
        if over <= 0:
            break
        out_ = (out_ * 10 ** (-(over + 0.02) / 20)).astype(np.float32)
    return out_


def _bare(name: str, what: str) -> str:
    import re
    if not isinstance(name, str) or not re.fullmatch(NAME_RE, name) or ".." in name:
        raise ValueError(f"{what} must be a bare name (letters, digits, . _ -), not a path")
    return name


def state_path(name: str, strict: bool = False) -> Path:
    """A bare name ("my-preset") lives in <home>/states/<name>.bin; a full path is used as given (CLI only)."""
    if strict:
        _bare(name, "state")
    p = Path(name)
    return p if p.is_absolute() else STATES / (name if name.endswith(".bin") else name + ".bin")


def preset_path(name: str, strict: bool = False) -> Path:
    """Strict: a bare name in <home>/presets/<name>.vstpreset. CLI: any .vstpreset path too."""
    if strict:
        _bare(name, "preset")
        return PRESETS / (name if name.endswith(".vstpreset") else name + ".vstpreset")
    return Path(name)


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


def build_stage(stage: dict, plugins: dict[str, str], strict: bool = False):
    import pedalboard
    if "builtin" in stage:
        name = stage["builtin"]
        if name not in BUILTINS:
            raise ValueError(f"builtin {name!r} not allowed; use one of {sorted(BUILTINS)}")
        kwargs = {k: v for k, v in stage.items() if k not in ("builtin", "bypass")}
        return getattr(pedalboard, name)(**kwargs), name
    if "plugin" not in stage:
        raise ValueError(f"stage needs 'plugin' or 'builtin': {stage}")
    plugin = load(stage["plugin"], plugins, stage.get("plugin_name"), strict)
    if getattr(plugin, "is_instrument", False):
        raise ValueError(f"{stage['plugin']} is an instrument, not an effect; this tool processes audio only")
    if stage.get("state"):  # a state captured with `capture` (e.g. a factory preset picked in the plugin's own UI)
        plugin.raw_state = state_path(stage["state"], strict).read_bytes()
    if stage.get("preset"):
        plugin.load_preset(str(preset_path(stage["preset"], strict)))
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
    import re
    found = {}
    for d in (EXAMPLES, CHAINS):
        if d.is_dir():
            found.update({f.stem: f for f in sorted(d.glob("*.json")) if re.fullmatch(NAME_RE, f.stem)})
    return dict(sorted(found.items()))


def _parse_chain(data) -> tuple[list, dict]:
    if isinstance(data, list):
        return data, {}
    if not isinstance(data, dict):
        raise ValueError("a chain is a JSON object or a list of stages")
    stages = data.get("chain") if "chain" in data else [data]
    if not isinstance(stages, list) or not all(isinstance(st, dict) for st in stages):
        raise ValueError("'chain' must be a list of stage objects")
    return stages, {k: v for k, v in data.items() if k != "chain"}


def load_chain(spec: str, strict: bool = False) -> tuple[list, dict]:
    """A named chain; on the CLI also a .json path or inline JSON. Returns (stages, defaults).

    Strict (the ComfyUI node and route): ONLY a name from the approved chain folders.
    """
    import re
    spec = spec.strip()
    named = chain_files()
    if re.fullmatch(NAME_RE, spec) and spec in named:
        return _parse_chain(json.loads(named[spec].read_text("utf-8")))
    if strict:
        raise ValueError(f"no chain named {spec!r}; saved chains: {sorted(named)}")
    if spec.endswith(".json") and Path(spec).is_file():
        return _parse_chain(json.loads(Path(spec).read_text("utf-8")))
    if spec[:1] in "[{":
        return _parse_chain(json.loads(spec))
    raise ValueError(f"no chain named {spec!r}; saved chains: {sorted(named)}")


def chain_defaults(defaults: dict) -> dict:
    """The chain's own target/ceiling/tail, validated. A chain may lower the ceiling, never raise it above 0 dBTP."""
    res = {}
    for key, lo, hi in (("target_lufs", -40.0, -5.0), ("ceiling_db", -12.0, 0.0), ("tail_seconds", 0.0, 30.0)):
        v = defaults.get(key)
        if v is None:
            res[key] = None
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
            raise ValueError(f"chain {key} must be a number from {lo:g} to {hi:g}, got {v!r}")
        res[key] = float(v)
    return res


def _plugin_fingerprint(path: str) -> dict:
    """What identifies an installed plugin's version without loading it: its binary and moduleinfo.json."""
    import hashlib
    p = Path(path)
    st = p.stat()
    fp = {"name": p.stem, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    bundle = next((a for a in [p, *p.parents] if a.suffix.lower() == ".vst3" and a.is_dir()), None)
    info = bundle / "Contents" / "Resources" / "moduleinfo.json" if bundle else None
    if info and info.is_file():
        fp["moduleinfo"] = hashlib.sha256(info.read_bytes()).hexdigest()[:16]
    return fp


def _engine_versions() -> dict:
    from importlib import metadata
    vers = {"pack": VERSION}
    for dist in ("pedalboard", "pyloudnorm", "scipy"):
        try:
            vers[dist] = metadata.version(dist)
        except Exception:
            vers[dist] = None
    return vers


def _stage_label(st: dict) -> str:
    """A stage's display name, never a folder path (a chain author may have typed one)."""
    v = st.get("builtin") or st.get("plugin")
    return Path(v.replace("\\", "/")).name if isinstance(v, str) and v else "?"


def inspect_chain(name: str, plugins: dict[str, str] | None = None) -> dict:
    """Validate a named chain without loading any plugin and compute its revision.

    The revision is an opaque hash of: the resolved chain JSON, the bytes of every state/preset it references,
    each plugin's installed binary fingerprint, and the pack version. It changes when any of them does, and is
    the same whichever Python computes it.
    """
    import hashlib
    plugins = scan() if plugins is None else plugins
    stages, raw_defaults = load_chain(name, strict=True)
    defaults = chain_defaults(raw_defaults)
    problems, refs = [], []
    for i, st in enumerate(stages):
        label = _stage_label(st) if _stage_label(st) != "?" else f"stage {i + 1}"
        try:
            if "builtin" in st:
                if st["builtin"] not in BUILTINS:
                    raise ValueError(f"builtin {st['builtin']!r} is not allowed")
                continue
            if "plugin" not in st:
                raise ValueError("stage needs 'plugin' or 'builtin'")
            if st.get("bypass"):
                continue
            refs.append({"plugin": _plugin_fingerprint(resolve(st["plugin"], plugins, strict=True))})
            for key, fn in (("state", state_path), ("preset", preset_path)):
                if st.get(key):
                    f = fn(st[key], strict=True)
                    if not f.is_file():
                        raise ValueError(f"{key} {st[key]!r} is missing")
                    refs.append({key: hashlib.sha256(f.read_bytes()).hexdigest()})
        except (ValueError, OSError) as e:
            problems.append(f"{label}: {e}")
    # Only what is the same from every interpreter: the pack version, not the libraries of whichever Python
    # computes it (ComfyUI's and the worker's may differ). Library versions are reported by `doctor`/`chains`.
    blob = json.dumps({"chain": stages, "defaults": raw_defaults, "refs": refs, "pack": VERSION},
                      sort_keys=True, default=str)
    return {"name": name, "description": str(raw_defaults.get("description", "")),
            "stages": [_stage_label(st) for st in stages], "defaults": defaults,
            "revision": "r1-" + hashlib.sha256(blob.encode()).hexdigest()[:32],
            "runnable": not problems, "reason": "; ".join(problems) or None}


def cmd_chains(strict: bool = False) -> None:
    rows, plugins = [], scan()
    for name, f in chain_files().items():
        try:
            row = inspect_chain(name, plugins)
        except Exception as e:
            row = {"name": name, "runnable": False, "reason": f"invalid chain file: {e}"}
        row["example"] = f.parent == EXAMPLES
        rows.append(row)
    out({"count": len(rows), "chains": rows, "engine": _engine_versions()})


def cmd_doctor() -> None:
    """Can THIS interpreter run the engine? (Run it with the same Python the node uses: VST_CHAIN_PYTHON.)"""
    missing = []
    for mod in ("numpy", "scipy", "pyloudnorm", "pedalboard"):
        try:
            __import__(mod)
        except Exception as e:
            missing.append(f"{mod}: {type(e).__name__}")
    out({"ok": not missing, "missing": missing, "python": sys.version.split()[0], "engine": _engine_versions(),
         "plugin_folders": sum(1 for r in vst3_roots() if r.is_dir()), "max_channels": MAX_CHANNELS})


def resolve_settings(a, defaults: dict) -> dict:
    """Keep three loudness cases apart: chain default, off (effects + ceiling, no loudness gain), explicit target.

    The ceiling given by the caller always wins; a chain's ceiling only applies when the caller gives none.
    """
    d = chain_defaults(defaults)
    mode = a.loudness or ("target" if a.lufs is not None else "chain")
    if mode == "target":
        if a.lufs is None or not -40.0 <= a.lufs <= -5.0:
            raise ValueError("--loudness target needs --lufs from -40 to -5")
        target = a.lufs
    elif mode == "off":
        target = None
    else:
        target = d["target_lufs"]
    ceiling = a.ceiling if a.ceiling is not None else (d["ceiling_db"] if d["ceiling_db"] is not None else -1.0)
    if not -12.0 <= ceiling <= 0.0:
        raise ValueError("ceiling must be from -12 to 0 dBTP")
    tail = a.tail if a.tail is not None and a.tail >= 0 else (d["tail_seconds"] or 0.0)
    if not 0.0 <= tail <= 30.0:
        raise ValueError("tail must be from 0 to 30 s")
    return {"loudness": mode, "target_lufs": target, "ceiling_dbtp": ceiling, "tail_seconds": tail,
            "ceiling_source": "caller" if a.ceiling is not None else ("chain" if d["ceiling_db"] is not None
                                                                       else "default")}


def cmd_process(a) -> None:
    plugins = scan()
    chain, defaults = load_chain(a.chain, a.strict)
    if a.strict or a.expect_revision:
        info = inspect_chain(a.chain, plugins)
        if a.expect_revision and info["revision"] != a.expect_revision:
            raise ValueError(f"chain {a.chain!r} changed since it was listed (revision {info['revision']}); "
                             "list the chains again")
        if not info["runnable"]:
            raise ValueError(f"chain {a.chain!r} cannot run: {info['reason']}")
    eff = resolve_settings(a, defaults)
    audio, sr = read_audio(a.inp, a.sr)
    report = {"sr": sr, "channels_in": int(audio.shape[0]), "seconds_in": round(audio.shape[1] / sr, 3),
              "lufs_in": lufs(audio, sr), "true_peak_in_dbtp": true_peak_db(audio), "settings": eff, "stages": []}
    if not a.strict:
        report["in"] = a.inp
    if a.strict or a.expect_revision:
        report["revision"] = info["revision"]
    if eff["tail_seconds"] > 0:
        audio = np.concatenate([audio, np.zeros((audio.shape[0], int(eff["tail_seconds"] * sr)), np.float32)],
                               axis=1)
    from pedalboard import Pedalboard
    stages = []
    for st in chain:
        if st.get("bypass"):
            report["stages"].append({"stage": st.get("plugin") or st.get("builtin"), "bypassed": True})
            continue
        fx, label = build_stage(st, plugins, a.strict)
        stages.append(fx)
        report["stages"].append({"stage": label})
    if audio.shape[0] == 1 and stages:
        audio = np.repeat(audio, 2, axis=0)  # most effects expect stereo; a mono source comes out stereo
        report["upmixed_to_stereo"] = True
    result = Pedalboard(stages)(audio, sr, reset=True) if stages else audio
    if result.ndim != 2 or result.shape[0] > MAX_CHANNELS:
        raise ValueError(f"the chain returned {result.shape[0]} channels; only mono or stereo is supported")
    # Loudness to target (only in chain/target mode), then the true-peak limiter, which always runs.
    # Two passes: limiting lowers loudness a little. pedalboard's own Limiter adds make-up gain, so it is not used.
    target = eff["target_lufs"]
    for _ in range(2 if target is not None else 1):
        if target is not None:
            now = lufs(result, sr)
            if now is not None:
                g = target - now
                result = result * (10 ** (g / 20))
                report["gain_to_target_db"] = round(report.get("gain_to_target_db", 0) + g, 2)
        if true_peak_db(result) > eff["ceiling_dbtp"]:
            result = peak_limit(result, sr, eff["ceiling_dbtp"])
            report["ceiling_limited"] = True
    result = result.astype(np.float32)
    write_audio(a.out, result, sr)
    lufs_out = lufs(result, sr)
    report.update(lufs_out=lufs_out, true_peak_out_dbtp=true_peak_db(result), peak_out_db=peak_db(result),
                  channels_out=int(result.shape[0]), seconds_out=round(result.shape[1] / sr, 3))
    if target is None:
        report["loudness_status"] = "off" if lufs_out is not None else "not_measurable"
    elif lufs_out is None:
        report["loudness_status"] = "not_measurable"  # too short or silent: integrated loudness has no value
    else:
        report["loudness_status"] = "target_met" if abs(lufs_out - target) <= 0.5 else "target_missed"
    if not a.strict:
        report["out"] = a.out
    out(report)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    strict_help = "what the ComfyUI node uses: installed plugins by name only, no paths in output or errors"
    p = sub.add_parser("list"); p.add_argument("--filter", default="")
    p.add_argument("--strict", action="store_true", help=strict_help)
    p = sub.add_parser("params"); p.add_argument("--plugin", required=True); p.add_argument("--plugin-name")
    p.add_argument("--strict", action="store_true", help=strict_help)
    p = sub.add_parser("capture"); p.add_argument("--plugin", required=True); p.add_argument("--name", required=True)
    p.add_argument("--plugin-name"); p.add_argument("--state-in"); p.add_argument("--minutes", type=float, default=20)
    p = sub.add_parser("chains"); p.add_argument("--strict", action="store_true")
    sub.add_parser("doctor")
    p = sub.add_parser("state"); p.add_argument("--plugin", required=True); p.add_argument("--out", required=True)
    p.add_argument("--plugin-name"); p.add_argument("--state-in"); p.add_argument("--params", default="{}")
    p.add_argument("--raw-params", default="{}", help="normalised 0..1 values, exact (what presets store)")
    p = sub.add_parser("process")
    p.add_argument("--in", dest="inp", required=True); p.add_argument("--out", required=True)
    p.add_argument("--chain", required=True); p.add_argument("--sr", type=int)
    p.add_argument("--loudness", choices=["chain", "off", "target"],
                   help="chain: the chain's own target (default); off: no loudness gain; target: --lufs")
    p.add_argument("--lufs", type=float, help="loudness target, -40 to -5 (implies --loudness target)")
    p.add_argument("--ceiling", type=float, help="true-peak ceiling in dBTP, -12 to 0 (default: chain's, else -1)")
    p.add_argument("--tail", type=float, help="seconds of silence added for tails (default: the chain's)")
    p.add_argument("--expect-revision", help="refuse unless the chain still has this revision (from `chains`)")
    p.add_argument("--strict", action="store_true",
                   help="what the ComfyUI node uses: named chains only, installed plugins by name, bare "
                        "state/preset names, no paths in the report")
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
            if getattr(a, "strict", False) and any(c in a.filter for c in "/\\:"):
                raise ValueError("the filter is part of a plugin name, not a path")
            pl = scan()
            names = [n for n in pl if a.filter.lower() in n.lower()]
            out({"count": len(names), "plugins": names})
        elif a.cmd == "params":
            plugin = load(a.plugin, scan(), a.plugin_name, strict=a.strict)
            out({"plugin": a.plugin, "is_instrument": bool(getattr(plugin, "is_instrument", False)),
                 "parameters": describe(plugin)})
        elif a.cmd == "chains":
            cmd_chains(a.strict)
        elif a.cmd == "doctor":
            cmd_doctor()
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
        msg = f"{type(e).__name__}: {e}"
        out({"error": strip_paths(msg) if getattr(a, "strict", False) else msg}, 1)


if __name__ == "__main__":
    main()

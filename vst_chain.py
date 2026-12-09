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
                     [--ceiling DBTP] [--tail S] [--expect-revision R] [--automation FILE] [--strict]
  python vst_chain.py knobs --chain CHAIN [--strict]   (every stage's knobs that lanes can move, with positions)
  python vst_chain.py plugins                  (installed plugins: name, effect/instrument, vendor)
  python vst_chain.py chain --name CHAIN       (one chain's stages, for an editor)
  python vst_chain.py save --file DOC.json     (save a chain by plugin names; see save_chain)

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

VERSION = "0.4.0"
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
        kwargs = {k: v for k, v in stage.items() if k not in ("builtin", "bypass", "stage_mix")}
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
            stage_mix_of(st)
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


# ---- Automation: knobs that move over time ------------------------------------------------------------------------
# A lane moves ONE parameter of ONE stage. Points are [seconds, position] or [seconds, position, shape], where the
# position is the knob's travel from 0 to 1 (a VST3 parameter's normalised raw value; for a built-in effect the
# range below) and the shape says how the knob travels INTO that point from the one before:
#   linear  straight line (default)    smooth  ease in and out    hold  stay, then jump at the point
# Before the first point the knob sits at the first point; after the last it stays at the last. A lane with one point
# is a plain knob setting. Without lanes the chain runs in one pass, exactly as before; with lanes it runs in blocks
# of AUTOMATION_BLOCK samples and every lane's knob is set at the start of each block (about 5 ms at 48 kHz).
AUTOMATION_BLOCK = 256
# Every stage also has a "stage_mix" knob: dry (0) to fully through the effect (1, the default), like the mix knob
# on a mixer slot. A chain may set it per stage ({"builtin": "Distortion", "drive_db": 30, "stage_mix": 0}). It needs a
# stage that reports no latency: mixing a delayed signal with the dry one would comb-filter.
STAGE_MIX = "stage_mix"
AUTOMATION_SHAPES = ("linear", "smooth", "hold")
MAX_LANES = 64
MAX_POINTS = 20000          # per lane: drawn curves are dense
MAX_AUTOMATION_SECONDS = 3 * 3600.0
# Built-in knobs that may move: (low, high, scale). "log" sweeps evenly in pitch/time, "int" rounds.
# PitchShift is left out: it buffers internally, so moving it block by block is not sample-exact.
BUILTIN_KNOBS = {
    "Reverb": {"room_size": (0.0, 1.0, "lin"), "damping": (0.0, 1.0, "lin"), "wet_level": (0.0, 1.0, "lin"),
               "dry_level": (0.0, 1.0, "lin"), "width": (0.0, 1.0, "lin")},
    "Delay": {"delay_seconds": (0.01, 2.0, "log"), "feedback": (0.0, 0.95, "lin"), "mix": (0.0, 1.0, "lin")},
    "Distortion": {"drive_db": (0.0, 60.0, "lin")},
    "Gain": {"gain_db": (-60.0, 24.0, "lin")},
    "Chorus": {"rate_hz": (0.05, 20.0, "log"), "depth": (0.0, 1.0, "lin"), "centre_delay_ms": (1.0, 50.0, "lin"),
               "feedback": (-0.95, 0.95, "lin"), "mix": (0.0, 1.0, "lin")},
    "Phaser": {"rate_hz": (0.05, 20.0, "log"), "depth": (0.0, 1.0, "lin"),
               "centre_frequency_hz": (50.0, 10000.0, "log"), "feedback": (-0.95, 0.95, "lin"),
               "mix": (0.0, 1.0, "lin")},
    "LadderFilter": {"cutoff_hz": (20.0, 20000.0, "log"), "resonance": (0.0, 1.0, "lin"), "drive": (1.0, 10.0, "lin")},
    "LowpassFilter": {"cutoff_frequency_hz": (20.0, 20000.0, "log")},
    "HighpassFilter": {"cutoff_frequency_hz": (20.0, 20000.0, "log")},
    "PeakFilter": {"cutoff_frequency_hz": (20.0, 20000.0, "log"), "gain_db": (-24.0, 24.0, "lin"),
                   "q": (0.1, 10.0, "log")},
    "HighShelfFilter": {"cutoff_frequency_hz": (20.0, 20000.0, "log"), "gain_db": (-24.0, 24.0, "lin")},
    "LowShelfFilter": {"cutoff_frequency_hz": (20.0, 20000.0, "log"), "gain_db": (-24.0, 24.0, "lin")},
    "Compressor": {"threshold_db": (-60.0, 0.0, "lin"), "ratio": (1.0, 20.0, "log"),
                   "attack_ms": (0.1, 200.0, "log"), "release_ms": (5.0, 2000.0, "log")},
    "Clipping": {"threshold_db": (-40.0, 0.0, "lin")},
    "NoiseGate": {"threshold_db": (-100.0, 0.0, "lin")},
    "Bitcrush": {"bit_depth": (1.0, 16.0, "int")},
}


def knob_to_value(spec: tuple, pos: float) -> float:
    lo, hi, scale = spec
    if scale == "log":
        return float(lo * (hi / lo) ** pos)
    v = lo + (hi - lo) * pos
    return float(round(v)) if scale == "int" else float(v)


def value_to_knob(spec: tuple, value: float) -> float:
    lo, hi, scale = spec
    value = min(max(float(value), min(lo, hi)), max(lo, hi))
    if scale == "log":
        return float(np.log(value / lo) / np.log(hi / lo))
    return float((value - lo) / (hi - lo))


def _fail(msg: str):
    raise ValueError("automation: " + msg)


def parse_automation(data) -> list[dict]:
    """Check an automation document and return its lanes. Only numbers, shapes, a stage index and a parameter
    key: no names of files or plugins (the stage index picks the plugin the chain already chose)."""
    lanes = data.get("lanes") if isinstance(data, dict) else data
    if not isinstance(lanes, list):
        _fail('expected {"lanes": [...]}')
    if len(lanes) > MAX_LANES:
        _fail(f"at most {MAX_LANES} lanes")
    seen, res = set(), []
    for n, lane in enumerate(lanes, 1):
        if not isinstance(lane, dict):
            _fail(f"lane {n} is not an object")
        stage, param, pts = lane.get("stage"), lane.get("param"), lane.get("points")
        if isinstance(stage, bool) or not isinstance(stage, int) or stage < 0:
            _fail(f"lane {n}: stage is the stage's position in the chain, from 0")
        if not isinstance(param, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,99}", param):
            _fail(f"lane {n}: param is a parameter key from the stage's knob list")
        if (stage, param) in seen:
            _fail(f"lane {n}: stage {stage} {param} has two lanes")
        seen.add((stage, param))
        if not isinstance(pts, list) or not 1 <= len(pts) <= MAX_POINTS:
            _fail(f"lane {n}: 1 to {MAX_POINTS} points")
        t, v, shapes, last = [], [], [], -1.0
        for p in pts:
            if not isinstance(p, list) or len(p) not in (2, 3):
                _fail(f"lane {n}: a point is [seconds, position] or [seconds, position, shape]")
            s, x = p[0], p[1]
            shape = p[2] if len(p) == 3 else "linear"
            for val in (s, x):
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
                    _fail(f"lane {n}: point values must be numbers")
            if not 0.0 <= s <= MAX_AUTOMATION_SECONDS or s < last:
                _fail(f"lane {n}: point times must be in order, from 0 s")
            if not 0.0 <= x <= 1.0:
                _fail(f"lane {n}: a knob position is from 0 to 1")
            if shape not in AUTOMATION_SHAPES:
                _fail(f"lane {n}: shape is one of {', '.join(AUTOMATION_SHAPES)}")
            t.append(float(s)); v.append(float(x)); shapes.append(AUTOMATION_SHAPES.index(shape)); last = s
        res.append({"stage": stage, "param": param, "t": np.array(t), "v": np.array(v), "shape": np.array(shapes)})
    return res


def automation_digest(lanes: list[dict]) -> str:
    import hashlib
    blob = json.dumps([[ln["stage"], ln["param"], ln["t"].tolist(), ln["v"].tolist(), ln["shape"].tolist()]
                       for ln in sorted(lanes, key=lambda ln: (ln["stage"], ln["param"]))])
    return hashlib.sha256(blob.encode()).hexdigest()


def lane_positions(lane: dict, times: np.ndarray) -> np.ndarray:
    """The knob position at each time: per segment linear, smooth (raised cosine) or hold."""
    t, v, shape = lane["t"], lane["v"], lane["shape"]
    if len(t) == 1:
        return np.full(len(times), v[0])
    j = np.clip(np.searchsorted(t, times, side="right"), 1, len(t) - 1)  # segment (j-1 -> j)
    t0, t1, v0, v1 = t[j - 1], t[j], v[j - 1], v[j]
    span = np.where(t1 > t0, t1 - t0, 1.0)
    f = np.clip((times - t0) / span, 0.0, 1.0)
    f = np.where(t1 > t0, f, (times >= t1).astype(float))  # two points at one time: a jump
    seg = shape[j]
    f = np.where(seg == 1, (1 - np.cos(np.pi * f)) / 2, f)
    f = np.where(seg == 2, (f >= 1.0).astype(float), f)
    out = v0 + (v1 - v0) * f
    out = np.where(times < t[0], v[0], out)
    return np.where(times >= t[-1], v[-1], out)


def stage_mix_of(st: dict) -> float:
    v = st.get(STAGE_MIX, 1.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
        raise ValueError(f"{_stage_label(st)}: stage_mix is from 0 to 1, got {v!r}")
    return float(v)


def _latency(fx) -> int:
    try:
        return int(getattr(fx, "reported_latency_samples", 0) or 0)
    except Exception:
        return 0


def bind_lanes(lanes: list[dict], chain: list, built: dict) -> list:
    """(stage index, param, setter or None, lane) per lane; setter None = the stage_mix knob.
    built maps chain index -> (effect, label); a bypassed stage cannot be automated."""
    bound = []
    for ln in lanes:
        i, key = ln["stage"], ln["param"]
        if i >= len(chain):
            _fail(f"stage {i} is past the end of the chain ({len(chain)} stages)")
        if i not in built:
            _fail(f"stage {i} ({_stage_label(chain[i])}) is bypassed; turn it on to automate it")
        fx, _label = built[i]
        name = chain[i].get("builtin")
        if key == STAGE_MIX:
            if _latency(fx):
                _fail(f"stage {i} ({_stage_label(chain[i])}) reports latency, so its mix cannot move")
            bound.append((i, key, None, ln))
        elif name:
            spec = BUILTIN_KNOBS.get(name, {}).get(key)
            if spec is None:
                _fail(f"{name} has no movable knob {key!r}; movable: {sorted([*BUILTIN_KNOBS.get(name, {}), STAGE_MIX])}")
            bound.append((i, key, lambda pos, fx=fx, key=key, spec=spec: setattr(fx, key, knob_to_value(spec, pos)), ln))
        else:
            if key not in fx.parameters:
                _fail(f"stage {i} ({_stage_label(chain[i])}) has no parameter {key!r}")
            param = fx.parameters[key]
            bound.append((i, key, lambda pos, param=param: setattr(param, "raw_value", float(pos)), ln))
    return bound


def needs_staged(chain: list, built: dict, bound: list) -> bool:
    """One plain pass (the 0.2 path, bit for bit) unless a knob moves or a stage is mixed."""
    mixed = [i for i in built if stage_mix_of(chain[i]) < 1.0]
    for i in mixed:
        if _latency(built[i][0]):
            raise ValueError(f"{_stage_label(chain[i])} reports latency, so its stage_mix must stay 1")
    return bool(bound or mixed)


def run_staged(chain: list, built: dict, audio: np.ndarray, sr: int, bound: list) -> np.ndarray:
    """Stage by stage, in blocks when knobs move (the whole sound at once when only static mixes apply)."""
    order = sorted(built)
    n = audio.shape[1]
    block = AUTOMATION_BLOCK if bound else max(n, 1)
    starts = np.arange(0, n, block)
    curves = [(i, setter, lane_positions(ln, starts / sr)) for i, _key, setter, ln in bound]
    mix = {i: np.full(len(starts), stage_mix_of(chain[i])) for i in order}
    for i, setter, pos in curves:
        if setter is None:
            mix[i] = pos
    setters = [(setter, pos) for _i, setter, pos in curves if setter is not None]
    last = [None] * len(setters)
    out = []
    for b, start in enumerate(starts):
        for k, (setter, pos) in enumerate(setters):
            if pos[b] != last[k]:
                setter(pos[b])
                last[k] = pos[b]
        cur = audio[:, start:start + block]
        for i in order:
            wet = built[i][0](cur, sr, reset=(b == 0))
            m = mix[i][b]
            if m >= 1.0:
                cur = wet
            elif m <= 0.0:
                cur = cur if wet.shape == cur.shape else np.broadcast_to(cur, wet.shape).astype(np.float32)
            else:
                dry = cur if wet.shape == cur.shape else np.broadcast_to(cur, wet.shape)
                cur = (dry * (1.0 - m) + wet * m).astype(np.float32)
        out.append(cur)
    return np.concatenate(out, axis=1) if out else audio


def knob_rows(chain: list, built: dict) -> list[dict]:
    """Every stage's movable knobs with the position they start at (what the chain sets)."""
    rows = []
    for i, st in enumerate(chain):
        row = {"stage": i, "label": _stage_label(st), "kind": "builtin" if "builtin" in st else "plugin",
               "bypassed": i not in built, "knobs": []}
        if i in built:
            fx = built[i][0]
            mixable = not _latency(fx)
            row["knobs"].append({"param": STAGE_MIX, "label": "mix", "position": stage_mix_of(st),
                                 "text": f"{round(stage_mix_of(st) * 100)}%", "range": [0.0, 1.0], "scale": "lin",
                                 **({} if mixable else {"locked": "reports latency"})})
            if "builtin" in st:
                for key, spec in BUILTIN_KNOBS.get(st["builtin"], {}).items():
                    val = float(getattr(fx, key))
                    row["knobs"].append({"param": key, "label": key.replace("_", " "),
                                         "position": round(value_to_knob(spec, val), 6),
                                         "text": f"{val:.3g}", "range": [spec[0], spec[1]], "scale": spec[2]})
            else:
                for key, p in fx.parameters.items():
                    k = {"param": key, "label": str(getattr(p, "name", key))[:80],
                         "position": round(float(p.raw_value), 6)}
                    try:
                        k["text"] = str(p.string_value)[:40]
                        k["steps"] = int(p.num_steps) if 1 < int(p.num_steps) <= 64 else None
                        k["marks"] = [str(p.get_text_for_raw_value(x))[:24] for x in (0.0, 0.5, 1.0)]
                    except Exception:
                        pass
                    row["knobs"].append(k)
        rows.append(row)
    return rows


def build_chain(chain: list, plugins: dict[str, str], strict: bool) -> dict:
    """chain index -> (effect, label) for every stage that is not bypassed."""
    return {i: build_stage(st, plugins, strict) for i, st in enumerate(chain) if not st.get("bypass")}


def cmd_knobs(a) -> None:
    chain, _defaults = load_chain(a.chain, a.strict)
    out({"chain": a.chain, "stages": knob_rows(chain, build_chain(chain, scan(), a.strict)),
         "shapes": list(AUTOMATION_SHAPES), "block": AUTOMATION_BLOCK})


# ---- Browser: installed plugins, one chain's stages, saving a chain -----------------------------------------------
# What an app needs to build chains from the plugins installed here: the plugin list (names only, never a path), what
# each plugin is (effect or instrument, from the bundle's own moduleinfo.json, without loading it), one chain's stages
# for editing, and saving a chain by plugin NAMES. Nothing here loads a plugin, so it is quick enough for a route.
MAX_STAGES = 32
_HISTORY = ".history"   # replaced chains are kept here (<home>/chains/.history/<name>.<time>.json), never deleted


def _bundle_of(path: str) -> Path | None:
    p = Path(path)
    return next((a for a in [p, *p.parents] if a.suffix.lower() == ".vst3" and a.is_dir()), None)


def plugin_facts(path: str) -> dict:
    """kind (effect / instrument / unknown) and vendor, read from the bundle's moduleinfo.json when it has one."""
    bundle = _bundle_of(path)
    info = bundle / "Contents" / "Resources" / "moduleinfo.json" if bundle else None
    facts = {"kind": "unknown", "vendor": None}
    if not info or not info.is_file():
        return facts
    try:
        text = info.read_text("utf-8", errors="replace")[:1 << 20]
    except OSError:
        return facts
    # moduleinfo.json is JSON5 (comments, trailing commas), so read the two facts with patterns, not a JSON parser.
    subs = " ".join(re.findall(r'"Sub Categories"\s*:\s*\[([^\]]*)\]', text))
    if re.search(r'"Fx\b', subs):
        facts["kind"] = "effect"
    elif "Instrument" in subs:
        facts["kind"] = "instrument"
    vendor = re.search(r'"Vendor"\s*:\s*"([^"\\]{1,80})"', text)
    if vendor:
        facts["vendor"] = strip_paths(vendor.group(1)).strip() or None
    return facts


def fl_plugin_db() -> list[Path]:
    """FL Studio's plugin database (Effects and Generators, per format), when FL Studio is installed here. Set
    VST_CHAIN_FL_PLUGIN_DB to its "Installed" folder if it lives elsewhere."""
    given = os.environ.get("VST_CHAIN_FL_PLUGIN_DB")
    if given:
        return [Path(given)]
    rel = Path("Image-Line") / "FL Studio" / "Presets" / "Plugin database" / "Installed"
    docs = [Path.home() / "Documents", Path.home() / "OneDrive" / "Documents"]
    return [d / rel for d in docs if (d / rel).is_dir()]


def fl_kinds() -> dict[str, str]:
    """Bundle name (lower case) -> effect / instrument, from FL Studio's sorted plugin database (FL scanned them)."""
    kinds: dict[str, str] = {}
    for db in fl_plugin_db():
        for folder, kind in (("Effects", "effect"), ("Generators", "instrument")):
            for nfo in sorted((db / folder).glob("*/*.nfo")):
                try:
                    text = nfo.read_text("utf-8", errors="replace")[:20000]
                except OSError:
                    continue
                for path in re.findall(r"^ps_file_filename_\d+=(.+)$", text, re.M):
                    bundle = next((part for part in re.split(r"[\\/]", path.strip()) if part.lower().endswith(".vst3")), None)
                    if bundle:
                        kinds.setdefault(bundle[:-5].lower(), kind)
    return kinds


def _vendor_folder(path: str) -> str | None:
    """Most installers put a plugin in a vendor folder (VST3/<Vendor>/<Plugin>.vst3): that folder's name."""
    bundle = _bundle_of(path) or Path(path)
    for root in vst3_roots():
        try:
            rel = bundle.relative_to(root).parts
        except ValueError:
            continue
        return rel[0][:80] if len(rel) > 1 else None
    return None


def plugin_rows(plugins: dict[str, str] | None = None) -> dict:
    """Every installed plugin: name, kind (effect / instrument / unknown) and vendor, never a path. Kind comes from
    the bundle's moduleinfo.json, else FL Studio's plugin database; vendor from moduleinfo.json, else the folder."""
    plugins = scan() if plugins is None else plugins
    fl = fl_kinds()
    rows = []
    for name, path in plugins.items():
        facts = plugin_facts(path)
        if facts["kind"] == "unknown" and name.lower() in fl:
            facts["kind"] = fl[name.lower()]
        if not facts["vendor"]:
            facts["vendor"] = _vendor_folder(path)
        rows.append({"name": name, **facts})
    return {"count": len(rows), "plugins": rows, "builtins": sorted(BUILTINS),
            "movable": {name: sorted(knobs) for name, knobs in BUILTIN_KNOBS.items()}}


def _has_path(value) -> bool:
    return isinstance(value, str) and any(c in value for c in "/\\:")


def chain_detail(name: str) -> dict:
    """One saved chain's stages as an editor shows them. editable is false when a stage names a plugin, state or preset
    by path (a chain written by hand for the command line): an app may run it but not rewrite it."""
    stages, defaults = load_chain(name, strict=True)
    info = inspect_chain(name)
    rows, editable = [], True
    for i, st in enumerate(stages):
        kind = "builtin" if "builtin" in st else "plugin"
        refs = [st.get("plugin"), st.get("state"), st.get("preset")]
        if any(_has_path(v) for v in refs):
            editable = False
        settings = []
        if st.get("state"):
            settings.append("state " + _stage_label({"plugin": st["state"]}))
        if st.get("preset"):
            settings.append("preset " + _stage_label({"plugin": st["preset"]}))
        n = len(st.get("params") or {}) + len(st.get("raw_params") or {})
        n += sum(1 for k in st if kind == "builtin" and k not in ("builtin", "bypass", "stage_mix"))
        if n:
            settings.append(f"{n} setting{'s' if n != 1 else ''}")
        rows.append({"index": i, "kind": kind, "name": _stage_label(st), "bypass": bool(st.get("bypass")),
                     "stage_mix": st.get("stage_mix", 1.0), "settings": " · ".join(settings)})
    return {"name": name, "revision": info["revision"], "runnable": info["runnable"], "reason": info["reason"],
            "description": info["description"], "defaults": info["defaults"], "editable": editable,
            "example": chain_files().get(name, CHAINS).parent == EXAMPLES, "stages": rows}


def save_chain(doc) -> dict:
    """Save a chain from an editor. doc: {"name", "stages": [{"plugin": NAME} | {"builtin": NAME} | {"keep": i}, each
    with optional "bypass" and "stage_mix"], optional "base": {"name", "revision"} (the chain being edited: "keep"
    copies its stage i with every setting, and the save is refused if it changed since it was read), "description",
    optional "knobs" per stage ({key: position 0..1}, see _stage_knob_edits),
    "target_lufs", "tail_seconds", "ceiling_db", "replace" (needed to overwrite a chain of that name)."""
    import shutil
    import time
    if not isinstance(doc, dict):
        raise ValueError("a chain to save is a JSON object")
    name = doc.get("name")
    if not isinstance(name, str) or not re.fullmatch(NAME_RE, name) or name.lower().endswith(".json"):
        raise ValueError("a chain name is letters, digits, . _ - (up to 80), not a path")
    plugins = scan()
    base_stages, base_defaults = [], {}
    base = doc.get("base")
    if base is not None:
        if not isinstance(base, dict) or not isinstance(base.get("name"), str) or not isinstance(base.get("revision"), str):
            raise ValueError('base is {"name", "revision"} of the chain being edited')
        current = inspect_chain(base["name"], plugins)
        if current["revision"] != base["revision"]:
            raise ValueError(f"chain {base['name']!r} changed since it was opened; open it again")
        base_stages, base_defaults = load_chain(base["name"], strict=True)
    given = doc.get("stages")
    if not isinstance(given, list) or not 1 <= len(given) <= MAX_STAGES:
        raise ValueError(f"a chain has 1 to {MAX_STAGES} stages")
    stages = []
    for n, st in enumerate(given, 1):
        if not isinstance(st, dict) or len([k for k in ("plugin", "builtin", "keep") if k in st]) != 1:
            raise ValueError(f"stage {n} is one of plugin, builtin or keep")
        extra = set(st) - {"plugin", "builtin", "keep", "bypass", "stage_mix", "knobs"}
        if extra:
            raise ValueError(f"stage {n}: unknown keys {sorted(extra)}")
        if "keep" in st:
            i = st["keep"]
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(base_stages):
                raise ValueError(f"stage {n}: keep is a stage index of the chain being edited")
            out_st = json.loads(json.dumps(base_stages[i]))
            if any(_has_path(out_st.get(k)) for k in ("plugin", "state", "preset")):
                raise ValueError(f"stage {n} names a file by path; edit that chain by hand")
        elif "plugin" in st:
            if not isinstance(st["plugin"], str):
                raise ValueError(f"stage {n}: plugin is an installed plugin's name")
            hit = resolve(st["plugin"], plugins, strict=True)
            exact = next(k for k, v in plugins.items() if v == hit)
            if plugin_facts(hit)["kind"] == "instrument" or fl_kinds().get(exact.lower()) == "instrument":
                raise ValueError(f"{exact} is an instrument, not an effect")
            out_st = {"plugin": exact}
        else:
            if st["builtin"] not in BUILTINS:
                raise ValueError(f"stage {n}: builtin is one of {sorted(BUILTINS)}")
            out_st = {"builtin": st["builtin"]}
        if "bypass" in st:
            if not isinstance(st["bypass"], bool):
                raise ValueError(f"stage {n}: bypass is true or false")
            out_st.pop("bypass", None)
            if st["bypass"]:
                out_st["bypass"] = True
        if "stage_mix" in st:
            out_st["stage_mix"] = stage_mix_of({"stage_mix": st["stage_mix"]})
            if out_st["stage_mix"] == 1.0:
                out_st.pop("stage_mix")
        if "knobs" in st:
            _stage_knob_edits(st, out_st, n)
        stages.append(out_st)
    meta = {k: v for k, v in base_defaults.items() if k in ("description", "target_lufs", "tail_seconds", "ceiling_db")}
    for key in ("description", "target_lufs", "tail_seconds", "ceiling_db"):
        if key in doc:
            meta[key] = doc[key]
            if doc[key] is None:
                meta.pop(key)
    desc = meta.get("description")
    if desc is not None and (not isinstance(desc, str) or len(desc) > 300 or strip_paths(desc) != desc):
        raise ValueError("a description is up to 300 characters of text, without paths")
    chain_defaults(meta)  # target, tail and ceiling in range
    exists = name in chain_files()
    if exists and doc.get("replace") is not True:
        raise ValueError(f"a chain named {name!r} already exists; save with replace to overwrite it")
    CHAINS.mkdir(parents=True, exist_ok=True)
    dest = CHAINS / f"{name}.json"
    kept = None
    if dest.is_file():
        hist = CHAINS / _HISTORY
        hist.mkdir(exist_ok=True)
        kept = hist / f"{name}.{time.strftime('%Y%m%d-%H%M%S')}.json"
        shutil.copy2(dest, kept)
    tmp = dest.with_name(f".{name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({**meta, "chain": stages}, indent=2) + "\n", "utf-8")
    os.replace(tmp, dest)
    return {"saved": name, "replaced": exists, "kept_previous": kept is not None, "chain": inspect_chain(name, plugins)}


# ---- Knobs per stage: what an editor shows for one stage ----------------------------------------------------------
# One stage on its own (an installed plugin by name, a built-in effect, or stage i of a saved chain with its state,
# preset and settings applied) and every knob it has: key, the plugin's own label, its position (0..1) and the
# plugin's own text for it. A plugin knob also carries a table: the plugin's text at each step of a switch, else at
# 0, 1, ... 100 % of its travel, so an editor can show "2.4 kHz" while a slider moves without asking the plugin again.
# Loading a plugin takes seconds, so the answer is kept in <home>/cache/knobs, keyed on the stage, the plugin's file
# and its state/preset files; a changed plugin or state reads again.
KNOB_TABLE = 101
MAX_KNOBS = 2048        # knobs listed per stage
MAX_TABLED = 512        # knobs given a text table (the rest show their position)
MAX_KNOB_EDITS = 512    # knobs a saved stage may set
KNOB_KEY = r"[A-Za-z_][A-Za-z0-9_]{0,99}"


def _stage_for_knobs(spec) -> dict:
    if not isinstance(spec, dict) or len([k for k in ("plugin", "builtin", "chain") if k in spec]) != 1:
        raise ValueError('knobs are read for {"plugin": NAME}, {"builtin": NAME} or {"chain": NAME, "stage": i}')
    if "chain" in spec:
        name, i = spec.get("chain"), spec.get("stage")
        if not isinstance(name, str) or not re.fullmatch(NAME_RE, name):
            raise ValueError("a chain is chosen by its name")
        if isinstance(i, bool) or not isinstance(i, int):
            raise ValueError("stage is the stage's position in the chain, from 0")
        stages, _defaults = load_chain(name, strict=True)
        if not 0 <= i < len(stages):
            raise ValueError(f"chain {name!r} has {len(stages)} stages")
        st = {k: v for k, v in stages[i].items() if k != "bypass"}  # a bypassed stage has knobs too
        if any(_has_path(st.get(k)) for k in ("plugin", "state", "preset")):
            raise ValueError("that stage names a file by path; edit that chain by hand")
        return st
    if "plugin" in spec:
        if not isinstance(spec["plugin"], str) or _has_path(spec["plugin"]):
            raise ValueError("a plugin is given by its installed name, not a path")
        return {"plugin": spec["plugin"]}
    if spec["builtin"] not in BUILTINS:
        raise ValueError(f"builtin is one of {sorted(BUILTINS)}")
    return {"builtin": spec["builtin"]}


_SCAN_RECENT: list = [0.0, None]


def _scan_recent(seconds: float = 60.0) -> dict[str, str]:
    """scan(), reused for a minute in a long-lived process (the route), so a kept answer comes back at once."""
    import time
    if _SCAN_RECENT[1] is None or time.monotonic() - _SCAN_RECENT[0] > seconds:
        _SCAN_RECENT[:] = [time.monotonic(), scan()]
    return _SCAN_RECENT[1]


def _knob_cache(st: dict, plugins: dict[str, str]) -> Path:
    import hashlib
    if "builtin" in st:   # pedalboard may live only in the worker's Python, so built-ins are kept too
        key = "\n".join([VERSION, json.dumps(st, sort_keys=True)])
        return HOME / "cache" / "knobs" / (hashlib.sha256(key.encode()).hexdigest()[:40] + ".json")
    path = resolve(st["plugin"], plugins, strict=True)
    files = [Path(path)]
    if st.get("state"):
        files.append(state_path(st["state"], True))
    if st.get("preset"):
        files.append(preset_path(st["preset"], True))
    parts = [VERSION, json.dumps(st, sort_keys=True), path]
    for f in files:
        try:
            info = f.stat()
            parts.append(f"{info.st_size}:{info.st_mtime_ns}")
        except OSError:
            parts.append("missing")
    return HOME / "cache" / "knobs" / (hashlib.sha256("\n".join(parts).encode()).hexdigest()[:40] + ".json")


def stage_knobs(spec, cached_only: bool = False) -> dict | None:
    """Every knob of one stage (see above). cached_only: the kept answer, else None (nothing is loaded)."""
    plugins = _scan_recent() if cached_only else scan()
    st = _stage_for_knobs(spec)
    cache = _knob_cache(st, plugins)
    if cache.is_file():
        try:
            return json.loads(cache.read_text("utf-8"))
        except ValueError:
            pass
    if cached_only:
        return None
    fx, label = build_stage(st, plugins, strict=True)
    row = knob_rows([st], {0: (fx, label)})[0]
    knobs = row["knobs"][:MAX_KNOBS]
    if "plugin" in st:
        params = fx.parameters
        for n, k in enumerate(knobs):
            p = params.get(k["param"])
            if p is None or n > MAX_TABLED:
                continue
            steps = k.get("steps")
            xs = [j / (steps - 1) for j in range(steps)] if steps else [j / (KNOB_TABLE - 1) for j in range(KNOB_TABLE)]
            try:
                table = [str(p.get_text_for_raw_value(x))[:24] for x in xs]
            except Exception:
                continue
            if len(set(table)) > 1:
                k["table"] = table
    res = {"label": row["label"], "kind": row["kind"], "count": len(row["knobs"]), "knobs": knobs}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.stem}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res), "utf-8")
    os.replace(tmp, cache)
    return res


def _stage_knob_edits(st: dict, out_st: dict, n: int) -> None:
    """A saved stage's "knobs": {key: position 0..1}. A plugin's go into raw_params, set after its state and preset
    (so only the knobs moved change); a built-in's become its settings; stage_mix is the stage's mix."""
    edits = st["knobs"]
    if not isinstance(edits, dict) or len(edits) > MAX_KNOB_EDITS:
        raise ValueError(f"stage {n}: knobs is an object of up to {MAX_KNOB_EDITS} positions")
    for key, pos in edits.items():
        if not isinstance(key, str) or not re.fullmatch(KNOB_KEY, key):
            raise ValueError(f"stage {n}: a knob is a key from the stage's knob list")
        if isinstance(pos, bool) or not isinstance(pos, (int, float)) or not np.isfinite(pos) or not 0.0 <= pos <= 1.0:
            raise ValueError(f"stage {n}: knob {key} is a position from 0 to 1")
        pos = round(float(pos), 6)
        if key == STAGE_MIX:
            if "stage_mix" not in st:
                out_st.pop(STAGE_MIX, None)
                if pos < 1.0:
                    out_st[STAGE_MIX] = pos
        elif "builtin" in out_st:
            spec = BUILTIN_KNOBS.get(out_st["builtin"], {}).get(key)
            if spec is None:
                raise ValueError(f"stage {n}: {out_st['builtin']} has no knob {key!r}")
            out_st[key] = round(knob_to_value(spec, pos), 6)
        else:
            out_st.setdefault("raw_params", {})[key] = pos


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
    lanes = parse_automation(json.loads(Path(a.automation).read_text("utf-8"))) if a.automation else []
    built = build_chain(chain, plugins, a.strict)
    stages = [built[i][0] for i in sorted(built)]
    for i, st in enumerate(chain):
        report["stages"].append({"stage": built[i][1]} if i in built else
                                {"stage": st.get("plugin") or st.get("builtin"), "bypassed": True})
    bound = bind_lanes(lanes, chain, built)
    if audio.shape[0] == 1 and stages:
        audio = np.repeat(audio, 2, axis=0)  # most effects expect stereo; a mono source comes out stereo
        report["upmixed_to_stereo"] = True
    if needs_staged(chain, built, bound):
        result = run_staged(chain, built, audio, sr, bound)
        if bound:
            report["automation"] = {"lanes": len(bound), "block": AUTOMATION_BLOCK,
                                    "digest": automation_digest(lanes)}
    else:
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
    p = sub.add_parser("knobs"); p.add_argument("--chain", required=True)
    p.add_argument("--strict", action="store_true", help=strict_help)
    sub.add_parser("plugins", help="installed plugins with kind and vendor (no plugin is loaded)")
    p = sub.add_parser("chain", help="one saved chain's stages, for an editor"); p.add_argument("--name", required=True)
    p = sub.add_parser("save", help="save a chain from a JSON file (see save_chain)"); p.add_argument("--file", required=True)
    p.add_argument("--strict", action="store_true", help=strict_help)
    p = sub.add_parser("stage-knobs", help="one stage's knobs, for an editor (see stage_knobs)")
    p.add_argument("--spec", required=True, help='{"plugin": NAME} | {"builtin": NAME} | {"chain": NAME, "stage": i}')
    p.add_argument("--strict", action="store_true", help=strict_help)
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
    p.add_argument("--automation", help='a JSON file of knob lanes: {"lanes": [{"stage": 0, "param": "mix", '
                                        '"points": [[0, 0.1], [4, 0.8, "smooth"]]}]}')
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
        elif a.cmd == "knobs":
            cmd_knobs(a)
        elif a.cmd == "plugins":
            out(plugin_rows())
        elif a.cmd == "chain":
            out(chain_detail(a.name))
        elif a.cmd == "save":
            out(save_chain(json.loads(Path(a.file).read_text("utf-8"))))
        elif a.cmd == "stage-knobs":
            out(stage_knobs(json.loads(a.spec)))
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

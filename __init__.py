"""comfyui-vst-chain: ComfyUI nodes that run AUDIO through your installed VST3 plugins (Spotify's pedalboard).

The work happens in a separate process (vst_chain.py, run with ComfyUI's own Python unless VST_CHAIN_PYTHON says
otherwise), so a crashing or hanging plugin can never take ComfyUI down. Plugins are loaded in place, read-only.

Through the node and the routes the engine runs in strict mode: only chain NAMES from the pack's chain folders,
plugins only by name from the VST3 folders, states and presets only as bare names inside the pack's home. No
inline JSON and no file paths, so a ComfyUI listening on a network cannot be pointed at arbitrary files.

Read-only routes (no queue job; usable while other work runs):
  GET /vst_chain/chains  names, descriptions, stages, defaults, revision, runnable + reason
  GET /vst_chain/health  can the worker's Python run the engine (VST_CHAIN_PYTHON may differ from ComfyUI's)
  GET /vst_chain/knobs?chain=NAME  every stage's knobs that automation lanes can move, with start positions
  GET /vst_chain/plugins  installed plugins (name, effect/instrument, vendor) and the built-in effects
  GET /vst_chain/chain?name=NAME  one chain's stages, for an editor
  POST /vst_chain/stage_knobs  one stage's knobs with the plugin's own value text ({"plugin": NAME} |
                               {"builtin": NAME} | {"chain": NAME, "stage": i}); kept in <home>/cache/knobs

Write route (chains only, by plugin NAME; a replaced chain is kept in chains/.history):
  POST /vst_chain/chain  save a chain (see vst_chain.save_chain)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
try:  # pure Python + numpy at import; pedalboard loads only in the worker process
    from . import vst_chain as engine
except ImportError:  # loaded as a plain module (tests)
    sys.path.insert(0, HERE)
    import vst_chain as engine  # noqa: E402

PY = os.environ.get("VST_CHAIN_PYTHON") or sys.executable
CLI = os.path.join(HERE, "vst_chain.py")
TIMEOUT_S = int(os.environ.get("VST_CHAIN_TIMEOUT", "900"))
LOUDNESS = ["chain default", "off", "target"]


def _run(args: list[str], timeout: int = TIMEOUT_S) -> dict:
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        p = subprocess.run([PY, CLI, *args], capture_output=True, text=True, timeout=timeout, creationflags=flags)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"vst-chain timed out after {timeout}s (a plugin may be waiting on a license or dialog)")
    line = (p.stdout or "").strip().splitlines()[-1:] or [""]
    try:
        res = json.loads(line[0])
    except Exception:
        raise RuntimeError(f"vst-chain failed (exit {p.returncode}): {(p.stderr or p.stdout)[-800:]}")
    if p.returncode or "error" in res:
        raise RuntimeError(f"vst-chain: {res.get('error') or res}")
    return res


def chain_revision(chain: str) -> str:
    """The chain's current revision, computed in-process without loading plugins (cheap enough for IS_CHANGED)."""
    return engine.inspect_chain(chain.strip())["revision"]


class VSTChain:
    CATEGORY = "audio/vst-chain"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "run"
    DESCRIPTION = ("Run mono or stereo audio through a saved chain of VST3 plugins and pedalboard effects, then "
                   "set loudness and a true-peak ceiling.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "chain": ("STRING", {"default": "warm-master",
                                     "tooltip": "a saved chain name (GET /vst_chain/chains or VST Chain Info lists them)"}),
                "loudness": (LOUDNESS, {"default": "chain default",
                                        "tooltip": "chain default: the chain's own target (if any); off: effects and "
                                                   "ceiling only, no loudness gain; target: target_lufs"}),
                "target_lufs": ("FLOAT", {"default": -14.0, "min": -40.0, "max": -5.0, "step": 0.5,
                                          "tooltip": "used only when loudness = target; e.g. -14 streaming, -23 broadcast"}),
                "ceiling_dbtp": ("FLOAT", {"default": -1.0, "min": -12.0, "max": 0.0, "step": 0.1,
                                           "tooltip": "true-peak ceiling (4x oversampled); always wins over the chain's"}),
                "tail_seconds": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 30.0, "step": 0.5,
                                           "tooltip": "-1 = the chain's own tail; otherwise seconds of silence added so "
                                                      "reverb and delay tails ring out (the result gets longer)"}),
            },
            "optional": {
                "expected_revision": ("STRING", {"default": "",
                                                 "tooltip": "if set, refuse to run unless the chain still has this "
                                                            "revision (from the chain list)"}),
                "automation": ("STRING", {"default": "", "multiline": True,
                                          "tooltip": 'knob lanes as JSON: {"lanes": [{"stage": 0, "param": "mix", '
                                                     '"points": [[0, 0.1], [4, 0.8, "smooth"]]}]}; empty = none. '
                                                     "GET /vst_chain/knobs?chain=NAME lists the knobs."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, chain, expected_revision="", **_):
        # ComfyUI's cache only sees literal inputs: fold in the chain's revision so an edited chain (or state,
        # preset, plugin update) with the same name re-renders instead of returning the old audio.
        try:
            return chain_revision(chain)
        except Exception:
            return float("nan")  # unknown: always run (the run itself reports the error)

    def run(self, audio, chain, loudness, target_lufs, ceiling_dbtp, tail_seconds, expected_revision="",
            automation=""):
        wav = audio["waveform"]
        engine.check_channels(int(wav.shape[1]))  # refuse >2 ch before any work
        if automation.strip():
            # Checked here (numbers, shapes, stage index, parameter key) and again by the engine against the chain.
            engine.parse_automation(json.loads(automation))
        import torch  # ComfyUI always has it; imported here so the engine and its tests never need it

        name = chain.strip()
        sr = int(audio["sample_rate"])
        mode = {"chain default": "chain", "off": "off", "target": "target"}[loudness]
        args_base = ["process", "--strict", "--sr", str(sr), "--chain", name, "--loudness", mode,
                     "--ceiling", str(ceiling_dbtp)]
        if mode == "target":
            args_base += ["--lufs", str(target_lufs)]
        if tail_seconds >= 0:
            args_base += ["--tail", str(tail_seconds)]
        if expected_revision.strip():
            args_base += ["--expect-revision", expected_revision.strip()]
        tmp = tempfile.mkdtemp(prefix="vst-chain-")
        outs, reports = [], []
        try:
            if automation.strip():
                lanes_file = os.path.join(tmp, f"automation-{uuid.uuid4().hex}.json")
                with open(lanes_file, "w", encoding="utf-8") as f:
                    f.write(automation)
                args_base += ["--automation", lanes_file]
            for b in range(wav.shape[0]):
                src = os.path.join(tmp, f"in-{uuid.uuid4().hex}.npy")
                dst = os.path.join(tmp, f"out-{uuid.uuid4().hex}.npy")
                np.save(src, wav[b].detach().cpu().float().numpy())
                reports.append(_run(args_base + ["--in", src, "--out", dst]))
                outs.append(torch.from_numpy(np.load(dst)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)  # only this run's own temporary files
        n = max(o.shape[-1] for o in outs)
        ch = max(o.shape[0] for o in outs)
        batch = torch.zeros((len(outs), ch, n))
        for i, o in enumerate(outs):
            batch[i, : o.shape[0], : o.shape[-1]] = o
        # The report is path-free: settings, revision, stages, measurements.
        return ({"waveform": batch, "sample_rate": sr}, json.dumps(reports if len(reports) > 1 else reports[0]))


class VSTChainInfo:
    CATEGORY = "audio/vst-chain"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("json",)
    FUNCTION = "run"
    DESCRIPTION = "List installed VST3 plugins, one plugin's parameters, or the saved chains."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mode": (["list", "params", "chains"],),
                             "query": ("STRING", {"default": "", "tooltip": "list: name filter; params: plugin name"})}}

    @classmethod
    def IS_CHANGED(cls, mode, query):
        return float("nan")  # always re-read: plugins and chains change between runs

    def run(self, mode, query):
        # Every mode is strict through the node: plugins by installed name only, never a path.
        args = {"list": ["list", "--strict", "--filter", query], "params": ["params", "--strict", "--plugin", query],
                "chains": ["chains", "--strict"]}[mode]
        return (json.dumps(_run(args)),)


NODE_CLASS_MAPPINGS = {"VSTChain": VSTChain, "VSTChainInfo": VSTChainInfo}
NODE_DISPLAY_NAME_MAPPINGS = {"VSTChain": "VST Chain", "VSTChainInfo": "VST Chain Info"}


def _register_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return  # not inside ComfyUI (tests, CLI)
    import asyncio

    routes = PromptServer.instance.routes

    def _warm():
        try:  # the first plugin scan reads thousands of small files from a cold disk; do it before anyone waits on it
            engine.plugin_rows()
        except Exception:
            pass
    import threading
    threading.Thread(target=_warm, name="vst-chain-warm", daemon=True).start()

    @routes.get("/vst_chain/chains")
    async def vst_chain_chains(_request):
        try:
            return web.json_response(await asyncio.to_thread(_run, ["chains", "--strict"], 120))
        except Exception as e:
            return web.json_response({"error": str(e)[:300]}, status=503)

    @routes.get("/vst_chain/knobs")
    async def vst_chain_knobs(request):
        import re
        name = request.query.get("chain", "")
        if not re.fullmatch(engine.NAME_RE, name):
            return web.json_response({"error": "a chain is chosen by its name"}, status=400)
        try:
            return web.json_response(await asyncio.to_thread(_run, ["knobs", "--strict", "--chain", name], 180))
        except Exception as e:
            return web.json_response({"error": str(e)[:300]}, status=503)

    @routes.get("/vst_chain/plugins")
    async def vst_chain_plugins(_request):
        try:  # in-process: a folder scan and small JSON reads, no plugin is loaded
            return web.json_response(await asyncio.to_thread(engine.plugin_rows))
        except Exception as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=503)

    @routes.get("/vst_chain/chain")
    async def vst_chain_chain(request):
        import re
        name = request.query.get("name", "")
        if not re.fullmatch(engine.NAME_RE, name):
            return web.json_response({"error": "a chain is chosen by its name"}, status=400)
        try:
            return web.json_response(await asyncio.to_thread(engine.chain_detail, name))
        except ValueError as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=404)
        except Exception as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=503)

    @routes.post("/vst_chain/chain")
    async def vst_chain_save(request):
        if (request.content_length or 0) > 64 * 1024:
            return web.json_response({"error": "too large"}, status=413)
        try:
            doc = await request.json()
        except Exception:
            return web.json_response({"error": "expected a JSON body"}, status=400)
        try:
            return web.json_response(await asyncio.to_thread(engine.save_chain, doc))
        except ValueError as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=422)
        except Exception as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=503)

    @routes.post("/vst_chain/stage_knobs")
    async def vst_chain_stage_knobs(request):
        if (request.content_length or 0) > 4096:
            return web.json_response({"error": "too large"}, status=413)
        try:
            spec = await request.json()
            engine._stage_for_knobs(spec)   # checked here before any process starts
        except ValueError as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=422)
        except Exception:
            return web.json_response({"error": "expected a JSON body"}, status=400)
        try:  # a built-in or a kept answer in-process; a plugin is loaded in the worker process, never in ComfyUI
            quick = await asyncio.to_thread(engine.stage_knobs, spec, True)
            if quick is not None:
                return web.json_response(quick)
            return web.json_response(await asyncio.to_thread(_run, ["stage-knobs", "--strict", "--spec", json.dumps(spec)], 180))
        except ValueError as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=422)
        except Exception as e:
            return web.json_response({"error": engine.strip_paths(str(e))[:300]}, status=503)

    @routes.get("/vst_chain/health")
    async def vst_chain_health(_request):
        try:
            res = await asyncio.to_thread(_run, ["doctor"], 60)
        except Exception as e:
            res = {"ok": False, "missing": [], "error": str(e)[:300]}
        res["pack_version"] = engine.VERSION
        return web.json_response(res, status=200 if res.get("ok") else 503)


_register_routes()

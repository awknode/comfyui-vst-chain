"""comfyui-vst-chain: ComfyUI nodes that run AUDIO through your installed VST3 plugins (Spotify's pedalboard).

The work happens in a separate process (vst_chain.py, run with ComfyUI's own Python unless VST_CHAIN_PYTHON says
otherwise), so a crashing or hanging plugin can never take ComfyUI down. Plugins are loaded in place, read-only.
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
PY = os.environ.get("VST_CHAIN_PYTHON") or sys.executable
CLI = os.path.join(HERE, "vst_chain.py")
TIMEOUT_S = int(os.environ.get("VST_CHAIN_TIMEOUT", "900"))


def _run(args: list[str]) -> dict:
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        p = subprocess.run([PY, CLI, *args], capture_output=True, text=True, timeout=TIMEOUT_S, creationflags=flags)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"vst-chain timed out after {TIMEOUT_S}s (a plugin may be waiting on a license or dialog)")
    line = (p.stdout or "").strip().splitlines()[-1:] or [""]
    try:
        res = json.loads(line[0])
    except Exception:
        raise RuntimeError(f"vst-chain failed (exit {p.returncode}): {(p.stderr or p.stdout)[-800:]}")
    if p.returncode or "error" in res:
        raise RuntimeError(f"vst-chain: {res.get('error') or res}")
    return res


class VSTChain:
    CATEGORY = "audio/vst-chain"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "run"
    DESCRIPTION = "Run audio through a chain of VST3 plugins and pedalboard effects, then set loudness and a peak ceiling."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "chain": ("STRING", {"multiline": True, "default": "warm-master",
                                 "tooltip": "a saved chain name (VST Chain Info > chains lists them) or a JSON list of stages"}),
            "target_lufs": ("FLOAT", {"default": 0.0, "min": -40.0, "max": 0.0, "step": 0.5,
                                      "tooltip": "0 = the chain's own target, or leave loudness alone; e.g. -14 streaming, -23 broadcast"}),
            "ceiling_db": ("FLOAT", {"default": -1.0, "min": -12.0, "max": 0.0, "step": 0.1,
                                     "tooltip": "sample-peak ceiling, held by a transparent look-ahead limiter"}),
            "tail_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 30.0, "step": 0.5,
                                       "tooltip": "silence added at the end so reverb and delay tails ring out"}),
        }}

    def run(self, audio, chain, target_lufs, ceiling_db, tail_seconds):
        import torch  # ComfyUI always has it; imported here so the engine and its tests never need it

        if chain.strip()[:1] in "[{":
            json.loads(chain)  # fail fast on bad JSON (a bare name is a saved chain)
        wav = audio["waveform"]
        sr = int(audio["sample_rate"])
        tmp = tempfile.mkdtemp(prefix="vst-chain-")
        outs, reports = [], []
        try:
            for b in range(wav.shape[0]):
                src = os.path.join(tmp, f"in-{uuid.uuid4().hex}.npy")
                dst = os.path.join(tmp, f"out-{uuid.uuid4().hex}.npy")
                np.save(src, wav[b].detach().cpu().float().numpy())
                args = ["process", "--in", src, "--out", dst, "--sr", str(sr), "--chain", chain,
                        "--ceiling", str(ceiling_db), "--tail", str(tail_seconds)]
                if target_lufs < 0:
                    args += ["--lufs", str(target_lufs)]
                reports.append(_run(args))
                outs.append(torch.from_numpy(np.load(dst)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)  # only this run's own temporary files
        n = max(o.shape[-1] for o in outs)
        ch = max(o.shape[0] for o in outs)
        batch = torch.zeros((len(outs), ch, n))
        for i, o in enumerate(outs):
            batch[i, : o.shape[0], : o.shape[-1]] = o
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
        args = {"list": ["list", "--filter", query], "params": ["params", "--plugin", query], "chains": ["chains"]}[mode]
        return (json.dumps(_run(args)),)


NODE_CLASS_MAPPINGS = {"VSTChain": VSTChain, "VSTChainInfo": VSTChainInfo}
NODE_DISPLAY_NAME_MAPPINGS = {"VSTChain": "VST Chain", "VSTChainInfo": "VST Chain Info"}

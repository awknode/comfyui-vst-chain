# VST Chain for ComfyUI

Run audio through **your own installed VST3 plugins** inside a ComfyUI graph, with Spotify's
[pedalboard](https://github.com/spotify/pedalboard). Save chains as small JSON files, capture a plugin's
state from its own window, and finish at an exact loudness with a transparent peak limiter.

- **VST Chain**: AUDIO in, AUDIO out. Runs a saved chain (or inline JSON), then sets loudness (LUFS) and a
  sample-peak ceiling. Also returns a JSON report (loudness in and out, peaks, the stages that ran).
- **VST Chain Info**: lists your installed VST3 plugins, one plugin's parameters, or the saved chains.

Plugins run in a separate process, so a plugin that crashes or hangs never takes ComfyUI down. Plugins are
loaded in place, read-only: nothing here moves, copies or changes plugin files. No plugins are included.

## Install

With ComfyUI-Manager: **Install via Git URL** → `https://github.com/awknode/comfyui-vst-chain`, then restart.

By hand, from `ComfyUI/custom_nodes`:

```bash
git clone https://github.com/awknode/comfyui-vst-chain
<ComfyUI's python> -m pip install -r comfyui-vst-chain/requirements.txt
```

(Windows portable: `python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\comfyui-vst-chain\requirements.txt`.)

## Plugins it finds

The standard VST3 folders of your system, plus any folders in `VST_CHAIN_PLUGIN_PATHS` (separated like `PATH`):

| System | Folders |
|---|---|
| Windows | `%CommonProgramFiles%\VST3`, `%CommonProgramFiles(x86)%\VST3`, `%LOCALAPPDATA%\Programs\Common\VST3` |
| macOS | `/Library/Audio/Plug-Ins/VST3`, `~/Library/Audio/Plug-Ins/VST3` |
| Linux | `~/.vst3`, `/usr/lib/vst3`, `/usr/local/lib/vst3` |

Run **VST Chain Info** with mode `list` to see the names to use in a chain.

## Chains

A chain is a JSON file in `user/chains/` (next to this README; set `VST_CHAIN_HOME` to keep it elsewhere).
Use it by its file name. The examples in `examples/chains/` use only pedalboard's built-in effects, so they
work on any machine: `warm-master`, `radio-voice`, `big-room`. `plugin-example` is a template for your own.

```json
{
  "description": "Saturation, then a tape preset, then glue. -16 LUFS.",
  "target_lufs": -16,
  "tail_seconds": 1.0,
  "chain": [
    {"plugin": "MySaturator", "params": {"drive": 40, "mix": 50}},
    {"plugin": "MyTape", "state": "my-tape-preset"},
    {"builtin": "Compressor", "threshold_db": -20, "ratio": 2.0}
  ]
}
```

A stage is either a plugin or a built-in effect:

| Key | Meaning |
|---|---|
| `plugin` | the plugin's name from `list` (or a path to a `.vst3`) |
| `plugin_name` | for shell plugins that hold several (the error lists them) |
| `params` | parameter values by name (see `params`) |
| `raw_params` | exact normalised 0..1 values, the way presets store them |
| `state` | a captured state from `user/states/<name>.bin` (see below) |
| `preset` | a `.vstpreset` file |
| `bypass` | `true` skips the stage |
| `builtin` | a pedalboard effect: Bitcrush, Chorus, Clipping, Compressor, Delay, Distortion, Gain, HighShelfFilter, HighpassFilter, LadderFilter, Limiter, LowShelfFilter, LowpassFilter, NoiseGate, PeakFilter, Phaser, PitchShift, Reverb and others, with its own arguments |

`target_lufs` (0 on the node = the chain's own value), `ceiling_db` and `tail_seconds` on the node win over
the chain's values. Loudness is measured with pyloudnorm (ITU-R BS.1770); the ceiling is held by a look-ahead
limiter that only dips around peaks, so it never changes the loudness you asked for by more than a fraction.

## Capture a plugin's own preset

Many plugins keep their presets inside their own window. Open the plugin, pick or tweak a preset, close it,
and its full state is saved for chains to use:

```bash
python vst_chain.py capture --plugin "MyTape" --name my-tape-preset
```

The state is saved every two seconds while the window is open and once more when it closes, so nothing is
lost if a plugin closes oddly.

## Windows: plugins that need the desktop

Some plugins only start inside a signed-in desktop session (license checks, some GUI frameworks). When
`vst_chain.py` finds itself outside one (for example started over SSH), it runs the job through a one-shot
interactive scheduled task in the signed-in user's session and returns that result. Set
`VST_CHAIN_NO_RELAY=1` to turn this off. ComfyUI started normally from the desktop never needs it.

## Settings

| Variable | Default | Use |
|---|---|---|
| `VST_CHAIN_HOME` | `user/` next to this file | where `chains/` and `states/` live |
| `VST_CHAIN_PLUGIN_PATHS` | | extra plugin folders |
| `VST_CHAIN_PYTHON` | ComfyUI's Python | the Python that runs the plugins (e.g. a separate venv) |
| `VST_CHAIN_TIMEOUT` | 900 | seconds before a run is given up |
| `VST_CHAIN_NO_RELAY` | | `1` turns off the Windows desktop relay |

## Command line

Everything the nodes do works from a terminal too; every command prints one JSON object:

```bash
python vst_chain.py list --filter tape
python vst_chain.py params --plugin "MyTape"
python vst_chain.py chains
python vst_chain.py process --in song.wav --out song-warm.flac --chain warm-master --lufs -14
```

## License

GPL-3.0, because pedalboard is GPL-3.0. Your plugins keep their own licenses; this project only hosts them.

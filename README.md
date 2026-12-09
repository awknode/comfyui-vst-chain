# VST Chain for ComfyUI

Run audio through **your own installed VST3 plugins** inside a ComfyUI graph, with Spotify's
[pedalboard](https://github.com/spotify/pedalboard). Save chains as small JSON files, capture a plugin's
state from its own window, and finish at a loudness target under a true-peak ceiling.

- **VST Chain**: AUDIO in, AUDIO out. Runs a saved chain by name, then sets loudness (LUFS) and a
  true-peak ceiling. Also returns a path-free JSON report (settings, chain revision, loudness and true peak in
  and out, the stages that ran).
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

## Audio contract

- **Mono or stereo in.** More channels are refused (mix them down first); nothing is folded down silently.
- **What comes out can differ from the source:** any active effect turns mono into stereo, and a tail makes
  the result longer (`big-room`: 2 s in, 4 s out). The report says so (`upmixed_to_stereo`, `seconds_out`).
- **Loudness has three cases**, kept apart:
  - *chain default*: the chain's own `target_lufs`, if it has one (otherwise no loudness gain);
  - *off*: effects and the ceiling run, no loudness gain at all;
  - *target*: your `target_lufs`.
- **The ceiling is a true-peak ceiling (dBTP)**, measured 4x oversampled (ITU-R BS.1770). A look-ahead limiter
  dips only around peaks, then the result is measured again and trimmed if anything is still over. Your
  ceiling always wins over the chain's; a chain may only lower it, never set it above 0 dBTP.
- **Loudness is a target, not a guarantee.** Very short or silent audio has no integrated loudness; the report
  says `loudness_status: "not_measurable"` then (otherwise `target_met`, `target_missed` or `off`).
- Writing to a 16-bit file (e.g. ComfyUI's `SaveAudio` FLAC) adds dither-level noise only; check the delivered
  file if your delivery spec needs it (`ffmpeg -i out.flac -af ebur128=peak=true -f null -`).

## Safe on a network: strict mode

Through the node and the routes, the engine only accepts:

- a chain **name** from `examples/chains/` or `user/chains/` (no inline JSON, no `.json` paths);
- plugins by their **installed name** from the VST3 folders (no `.vst3` paths, no fuzzy matching);
- states and presets as **bare names** inside `user/states/` and `user/presets/` (no folders, no `..`).

This holds for every mode of both nodes: **VST Chain Info** looks plugins up (`list`, `params`) by installed
name only, and errors carry file names, never folders. So a ComfyUI that listens on a network cannot be pointed
at arbitrary files. The command line keeps paths and inline JSON for your own use (`--strict` shows what the
node accepts).

## Chain revision and caching

Every chain has an opaque **revision**: a hash of the chain file, the bytes of the states and presets it
uses, each plugin's installed version, and the pack and engine versions. The node folds it into ComfyUI's
cache key, so editing a chain (or re-capturing a state, or updating a plugin) re-renders instead of returning
the old audio. Pass `expected_revision` to refuse to run if the chain changed since you listed it.

## Routes (for apps)

Read-only, no queue job, so they answer while other work runs:

- `GET /vst_chain/chains`: every chain's name, description, stages, defaults (`target_lufs`, `ceiling_db`,
  `tail_seconds`), revision, and whether it can run here (`runnable`, with a `reason` when not; e.g.
  `plugin-example` cannot as shipped).
- `GET /vst_chain/health`: whether the Python that runs the engine (`VST_CHAIN_PYTHON`, which may differ from
  ComfyUI's) has everything it needs; 200 when ready, 503 with what is missing.
- `GET /vst_chain/knobs?chain=NAME`: every stage of a chain with the knobs automation lanes can move, each with
  its start position (0 to 1), a display text and, for plugins, the text at 0, middle and full. Loads the
  chain's plugins, so it takes a few seconds.
- `GET /vst_chain/plugins`: installed plugins (name, effect / instrument / unknown, vendor; never a path) and the
  built-in effects. `GET /vst_chain/chain?name=NAME`: one chain's stages, for an editor.
- `POST /vst_chain/stage_knobs` with `{"plugin": NAME}`, `{"builtin": NAME}` or `{"chain": NAME, "stage": i}`:
  every knob of that one stage (a saved stage with its state and settings applied), each with the plugin's own
  label, position and text, plus a `table` of the plugin's text at every step of a switch or at 0 to 100 % of a
  knob's travel, so an editor shows real values while a slider moves. Kept in `<home>/cache/knobs` until the
  plugin or its state file changes, so only the first read loads the plugin.

Write route: `POST /vst_chain/chain` saves a chain by plugin names. Each stage is `{"plugin": NAME}`,
`{"builtin": NAME}` or `{"keep": i}` (stage i of the chain being edited, given as `base: {name, revision}`), with
optional `bypass`, `stage_mix` and `knobs: {key: position 0..1}`. A plugin's knobs are saved as `raw_params`,
applied after its state or preset, so only the knobs you moved change; a built-in's become its settings. A
replaced chain is kept in `chains/.history`.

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
| `plugin` | the plugin's name from `list` (a path to a `.vst3` works on the command line only) |
| `plugin_name` | for shell plugins that hold several (the error lists them) |
| `params` | parameter values by name (see `params`) |
| `raw_params` | exact normalised 0..1 values, the way presets store them |
| `state` | a captured state from `user/states/<name>.bin` (see below) |
| `preset` | a `.vstpreset` from `user/presets/<name>.vstpreset` (any path on the command line only) |
| `bypass` | `true` skips the stage |
| `stage_mix` | 0 (dry) to 1 (fully through the stage, the default), like a mixer slot's mix knob. Needs a stage that reports no latency |
| `builtin` | a pedalboard effect: Bitcrush, Chorus, Clipping, Compressor, Delay, Distortion, Gain, HighShelfFilter, HighpassFilter, LadderFilter, Limiter, LowShelfFilter, LowpassFilter, NoiseGate, PeakFilter, Phaser, PitchShift, Reverb and others, with its own arguments |

A chain's `target_lufs` (-40 to -5), `ceiling_db` (-12 to 0) and `tail_seconds` (0 to 30) are defaults; the
node's settings win (see the audio contract above). Loudness is measured with pyloudnorm (ITU-R BS.1770).

## Automation: knobs that move

The VST Chain node's optional `automation` input (and `process --automation FILE`) moves knobs over time, so a
reverb can swell in and stop, a filter can sweep or a delay can throw on one word. Only the knobs you give a lane
move; everything else stays as the chain sets it.

```json
{"lanes": [
  {"stage": 3, "param": "wet_level", "points": [[0, 0], [8, 0.6, "smooth"], [12, 0.6], [12.5, 0]]},
  {"stage": 0, "param": "stage_mix", "points": [[0, 0], [16, 0], [16, 1, "hold"]]}
]}
```

- `stage` is the stage's position in the chain, from 0. `param` is a key from `knobs` (a plugin's parameter, a
  built-in's knob, or `stage_mix`).
- A point is `[seconds, position]` or `[seconds, position, shape]`. The position is the knob's travel from 0 to 1
  (a plugin parameter's normalised value; a built-in knob's range is in `knobs`). The shape is how the knob
  travels into that point: `linear` (default), `smooth` (eases in and out) or `hold` (stays, then jumps).
  Two points at the same time are a jump. Before the first point the knob sits at the first one; after the last
  it stays at the last. One point is a plain knob setting.
- Up to 64 lanes, 20,000 points each (drawn curves are dense).
- With lanes, the chain runs in blocks of 256 samples (about 5 ms at 48 kHz) and every moving knob is set at
  the start of each block. Without lanes it runs in one pass as before. Lanes that hold the chain's own settings
  give exactly the same audio as no lanes.
- The report's `automation` has the lane count and a digest of the lanes, so an app can key its cache on them.

`automation-rack` (in the examples) is a starting point that works without any plugins: drive, a low-pass
filter, delay and reverb, all set out of the way so the rack changes nothing until a lane brings a stage in. The
low-pass sits open at 20 kHz, so a lane on its cutoff sweeps it down; drive, delay and reverb start with their Mix at 0
and the effect inside already set to be heard, so a Mix lane brings each in.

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
| `VST_CHAIN_HOME` | `user/` next to this file | where `chains/`, `states/` and `presets/` live |
| `VST_CHAIN_PLUGIN_PATHS` | | extra plugin folders |
| `VST_CHAIN_PYTHON` | ComfyUI's Python | the Python that runs the plugins (e.g. a separate venv) |
| `VST_CHAIN_TIMEOUT` | 900 | seconds before a run is given up |
| `VST_CHAIN_NO_RELAY` | | `1` turns off the Windows desktop relay |

## Command line

Everything the nodes do works from a terminal too; every command prints one JSON object:

```bash
python vst_chain.py list --filter tape
python vst_chain.py params --plugin "MyTape"
python vst_chain.py chains            # add --strict to see what the node accepts
python vst_chain.py doctor            # can this Python run the engine?
python vst_chain.py process --in song.wav --out song-warm.flac --chain warm-master --lufs -14
python vst_chain.py process --in song.wav --out song-fx.flac --chain big-room --loudness off --ceiling -1
```

## License

GPL-3.0, because pedalboard is GPL-3.0. Your plugins keep their own licenses; this project only hosts them.

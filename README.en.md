# morpheion-blender-addon

[简体中文](README.md) · **English**　|　Blender 4.5 - 0.0.1 · [GPL-3.0-or-later](LICENSE)

Two independently installable Blender add-ons. Browse both source directories under [plugins/](plugins/). Neither add-on requires the CLI, Codex or DSH.

| Add-on | Features | Download | Source |
|---|---|---|---|
| Modeling tools | Lofting, surface editing, geometry measurement and review | [morpheion-blender-4.5-0.0.1.zip](https://github.com/callvesper/morpheion-blender-addon/releases/download/4.5-0.0.1/morpheion-blender-4.5-0.0.1.zip) | [morpheion_blender](plugins/morpheion_blender/) |
| Figure guide | Look up proportions from known measurements and exchange regional presets | [figure-guide-4.5-0.0.1.zip](https://github.com/callvesper/morpheion-blender-addon/releases/download/4.5-0.0.1/figure-guide-4.5-0.0.1.zip) | [figure_guide](plugins/figure_guide/) |

## JSON keys

Use ASCII keys in all new recipes and reports. The [knob example](tests/fixtures/knob.json) uses `cross_sections`, `ring_points`, `segments` and `capped`. Text values, including object names, keep their original language. Current source reads legacy Chinese keys and rejects duplicate aliases. The [field map](plugins/morpheion_blender/json_io.py) lists the external names. Unmapped dynamic keys use a reversible `__utf8_` prefix and hexadecimal UTF-8 bytes.

**Blender compatibility** — Release 4.5-0.0.1 predates these keys. For ASCII recipes, build the [add-ons from main](https://github.com/callvesper/morpheion-blender-addon#readme) with `python3 -B build.py`. The [legacy knob recipe](https://github.com/callvesper/morpheion-blender-addon/blob/4.5-0.0.1/tests/fixtures/knob.json) works with the published ZIP.

## Installation

1. Download an add-on ZIP from the table or [Release 4.5-0.0.1](https://github.com/callvesper/morpheion-blender-addon/releases/tag/4.5-0.0.1). Keep it zipped. In `4.5-0.0.1`, the Blender version comes first, followed by the add-on version.
2. In Blender 4.5, open **Edit → Preferences → Add-ons**. Choose **Install from Disk** from the top-right menu, select the ZIP and enable the add-on. Install each ZIP separately if you want both.
3. Press `N` in the 3D Viewport and open the **造型台** tab. The interface uses Chinese labels. To try the main add-on, copy the [knob recipe](tests/fixtures/knob.json) into the loft tool in the 起稿 panel. The figure guide can be used without loading a character.

The module names remain `morpheion_agentkit` and `figure_guide`. Back up settings and disable any older installation of the same module before installing this version.

## Build and verify

Run from the repository root with Python 3.11 or later. On Windows, use `python` instead of `python3` if needed.

```bash
python3 -B build.py
python3 -B build.py --check
python3 -B test.py
```

The first command builds both ZIPs in `downloads/`. The second checks their contents against the source files. For the third, put Blender on PATH or set `BLENDER` to its absolute executable path. The test uses temporary Blender preferences to install, enable and disable the add-ons. It checks guide exchange and creates, updates and reverts a loft.

## License and provenance

This project derives from the two standalone add-ons in morpheion-agentkit 0.0.1. The source, bundled parameters, tests and packages are available under the [GNU GPL version 3 or any later version](LICENSE). See [NOTICE](NOTICE) for attribution, changes and scope. Character files, trained weights and personal settings are excluded.

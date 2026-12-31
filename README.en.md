# morpheion-blender-addon

[简体中文](README.md) · **English**　|　0.0.1 · Blender 4.5 · [GPL-3.0-or-later](LICENSE)

Two independently installable Blender add-ons. Browse both source directories under [plugins/](plugins/). Build the installation ZIPs locally. Neither add-on requires the CLI, Codex or DSH.

| Add-on | Features | Local build output | Source |
|---|---|---|---|
| Modeling tools | Lofting, surface editing, geometry measurement and review | `downloads/morpheion-blender-0.0.1.zip` | [morpheion_agentkit](plugins/morpheion_agentkit/) |
| Figure guide | Look up proportions from known measurements and exchange regional presets | `downloads/figure-guide-0.0.1.zip` | [figure_guide](plugins/figure_guide/) |

## Installation

1. Clone the repository and run `python3 -B build.py` from its root. This creates both installation ZIPs in the local `downloads/` directory.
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

The first command rebuilds both ZIPs. The second checks their contents against the source files. For the third, put Blender on PATH or set `BLENDER` to its absolute executable path. The test uses temporary Blender preferences to install, enable and disable the add-ons. It checks guide exchange and creates, updates and reverts a loft.

## License and provenance

This project derives from the two standalone add-ons in morpheion-agentkit 0.0.1. The source, bundled parameters, tests and packages are available under the [GNU GPL version 3 or any later version](LICENSE). See [NOTICE](NOTICE) for attribution, changes and scope. Character files, trained weights and personal settings are excluded.

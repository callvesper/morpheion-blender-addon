# morpheion-blender-addon

[简体中文](README.md) · **English**　|　Blender 4.5 - 0.0.1 · [GPL-3.0-or-later](LICENSE)

**morpheion-blender-addon helps Blender artists turn shapes into editable parameters and check proportions, surface transitions and joint deformation after an edit.**

Refining an organic form often takes several passes. Each change to a contour raises new questions about neighboring surfaces, dimensions and clearance in other poses. These two add-ons put modeling controls, proportional references and geometry checks in the 3D Viewport sidebar so you can compare alternatives in the same scene.

[Interface and examples](#interface-and-examples) · [Build and install](#build) · [Source](plugins/) · [Agent toolkit](https://github.com/callvesper/morpheion-agentkit)

## Which add-on do I need?

| Task | Add-on |
|---|---|
| Generate a mesh from cross sections, refine surfaces and inspect deformed geometry or contact between parts | [Modeling workbench](plugins/morpheion_blender/) |
| Estimate proportional ranges from known dimensions and adjust torso, limb or pelvis presets | [Figure guide](plugins/figure_guide/) |

Install either add-on or both. Each runs directly in Blender. For agent-driven operations and reusable measurement reports, see [morpheion-agentkit](https://github.com/callvesper/morpheion-agentkit).

## Interface and examples

### Modeling workbench · Iterate on the same mesh

![Blender viewport with a lofted knob and sidebar controls for creating, updating and reverting a recipe](docs/morpheion-blender.png)

A loft builds a continuous surface through a series of cross sections. The [knob recipe](tests/fixtures/knob.json) uses 15 sections to define the base, neck and rounded top. The sidebar uses Chinese labels.

1. In Object Mode, copy the entire recipe. Open **造型台 → 起稿 → 独立试样** and click **粘贴配方新建** (create from clipboard).
2. Keep the knob selected. Change the height of the final section from 34 to 35, copy the full edited recipe and click **粘贴并更新** (update in place). The knob grows by 1 mm.
3. Click **撤回上一次** (revert the last edit) to compare silhouettes. Use **复制当前配方** to copy the parameters you want to keep.

For existing meshes, use **量测复查** to inspect dimensions and profiles, **骨架关节** to examine joint deformation and **装配动作** to reproduce collisions at selected times. Sampled checks cover only the poses and times inspected.

### Figure guide · Estimate proportions from a known dimension

![Figure guide showing a 160 mm waist width and reference ranges beside a simplified loft](docs/figure-guide.png)

Open **造型台 → 人体结构建议**. Select **二次元游戏 → 女性 → 综合 → 腰胯外缘** (anime game, female, general, waist-to-hip contour). Choose **腰宽** (waist width) and enter **160 mm**. Across seven reference groups, the built-in catalog gives a median maximum width of **314.9 mm** and an interquartile range of **311.2–317.8 mm**.

This measures the widest lateral span below the waist, including the upper thighs. Hip circumference is a separate measurement. The simplified loft illustrates the contour. The figures come from the catalog, and the query leaves the mesh untouched. Artists decide how closely those proportions suit their design.

<a id="build"></a>
## Build and install

Build from source using the commands below. If you download the repository as an archive, extract it first. Keep the two generated installer ZIPs intact.

| Installer | Blender module |
|---|---|
| `downloads/morpheion-blender-4.5-0.0.1.zip` | `morpheion_agentkit` |
| `downloads/figure-guide-4.5-0.0.1.zip` | `figure_guide` |

The filenames list the Blender version first (`4.5`) and the add-on version second (`0.0.1`). Back up your settings and disable older copies of the same modules before upgrading.

In Blender 4.5, open **Edit → Preferences → Add-ons → Install from Disk**. Select and enable each ZIP you need. In the 3D Viewport, press `N` and open the **造型台** tab.

### Build and verify

Run from the repository root with Python 3.11 or later. On Windows, use `python` instead of `python3` if needed.

```bash
python3 -B build.py
python3 -B build.py --check
python3 -B test.py
```

The first command builds both ZIPs in `downloads/`. The second checks their contents against the source files. For the third, put Blender on PATH or set `BLENDER` to its absolute executable path. The test uses temporary Blender preferences to install, enable and disable the add-ons. It checks guide exchange and creates, updates and reverts a loft.

## JSON compatibility

Use ASCII keys in all new recipes and reports. The [knob example](tests/fixtures/knob.json) uses `cross_sections`, `ring_points`, `segments` and `capped`. Text values, including object names, keep their original language. Current source reads legacy Chinese keys and rejects duplicate aliases. The [field map](plugins/morpheion_blender/json_io.py) lists the external names. Unmapped dynamic keys use a reversible `__utf8_` prefix and hexadecimal UTF-8 bytes.

## License and provenance

This project derives from the two standalone add-ons in [morpheion-agentkit](https://github.com/callvesper/morpheion-agentkit) 0.0.1. The source, bundled parameters, tests and packages are available under the [GNU GPL version 3 or any later version](LICENSE). See [NOTICE](NOTICE) for attribution, changes and scope. Character files, trained weights and personal settings are excluded.

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
import bpy, sys, json, tempfile, os
from pathlib import Path

src = Path(__file__).resolve().parents[1]
assert os.environ.get("BLENDER_USER_SCRIPTS") and os.environ.get("BLENDER_USER_CONFIG")
assert "FINISHED" in bpy.ops.preferences.addon_install(
    filepath=str(src / "downloads/figure-guide-4.5-0.0.1.zip")
)
assert "FINISHED" in bpy.ops.preferences.addon_enable(module="figure_guide")
import figure_guide as m
from figure_guide import json_io
from figure_guide.bridge import Bridge


def check_keys(pairs):
    assert all(k.isascii() for k, _ in pairs) and len(dict(pairs)) == len(pairs)
    return dict(pairs)


def read_export(path):
    raw = path.read_bytes()
    json.loads(raw, object_pairs_hook=check_keys)
    return json_io.loads(raw)


assert (
    Bridge(
        dict(顶点=55, 曲率=0.015, 桥深=70, 平底半宽=5, 边缘落差=0, 转角宽=6, 转角高=4)
    ).base(2)
    == 70
)

assert Path(m.__file__).is_relative_to(os.environ["BLENDER_USER_SCRIPTS"])
g = m.guide
ops = bpy.ops.figure_guide
p = bpy.context.scene.figure_guide
before = set(bpy.data.objects)
ops.reset()
assert not p.span_mm and not p.measured_pct and not p.target_pct
p.span_mm, p.measured_pct, p.target_pct = 500, 22, 21
assert m.torso.center_shift(p.span_mm, p.measured_pct, p.target_pct) == 5
assert p.measure == "腰宽"
p.part = "腰胯外缘"
p.measure = "腰宽"
print(m.query(p)["结果"][0])
p.style = "写实"
assert m.query(p)["状态"] == "待补"
p.sex = "男性"
assert p.kind == "综合"
p.part = "手部"
assert m.query(p)["状态"] == "待补"
ops.reset()
p.part = "手部"
p.measure = "食指骨长"
p.amount = 80
rows = m.query(p)["结果"]
assert len(rows) == 3 and abs(sum(r["参考值"] for r in rows) - 80) < 1e-5
p.part = "足部"
assert p.measure == "前掌宽"
p.amount = 70
rows = m.query(p)["结果"]
assert len(rows) == 2 and all("26.2°" in row["口径"] and row["组数"] == 2 for row in rows)
p.measure = "胫骨长"
assert {r["目标"] for r in m.query(p)["结果"]} == {"后伸26.2°", "后伸34°"}
p.part = "下半脸"
assert p.measure == "眼颏高"
p.amount = 100
assert len(m.query(p)["结果"]) == 6
p.kind = "少女"
assert m.query(p)["状态"] == "待补"
ops.reset()
with tempfile.TemporaryDirectory() as tmp:
    spec = src / "tests/fixtures/torso.json"
    assert "FINISHED" in ops.torso_load(filepath=str(spec))
    p.waist_gain = 0.5
    dest = Path(tmp) / "torso.json"
    assert "FINISHED" in ops.torso_export(filepath=str(dest))
    assert read_export(dest) == m.torso.stroke(g.read(spec), (1, .5, 1))
    saved = p.torso_data
    try:
        ops.torso_load(filepath=str(dest))
    except RuntimeError:
        pass
    assert p.torso_data == saved and p.waist_gain == 0.5
    p.part = "下肢"
    leg = src / "tests/fixtures/legs.json"
    assert "FINISHED" in ops.torso_load(filepath=str(leg))
    p.calf_gain = .25
    out = Path(tmp) / "leg.json"
    assert "FINISHED" in ops.torso_export(filepath=str(out))
    assert read_export(out) == m.torso.leg(g.read(leg), (.25, 1, 1))
    p.part = "上肢"
    arm = src / "tests/fixtures/arms.json"
    assert "FINISHED" in ops.torso_load(filepath=str(arm))
    p.upper_arm_gain = .75
    out = Path(tmp) / "arm.json"
    assert "FINISHED" in ops.torso_export(filepath=str(out))
    assert read_export(out) == m.torso.arm(g.read(arm), (1, 1, .75))
    assert p.calf_gain == .25
    p.part = "躯干"
    assert p.torso_data == saved and p.waist_gain == 0.5
    ops.hip_load(filepath=str(src / "tests/fixtures/hip.json"))
    assert p.pelvis and p.femur == 400
    p.left = 75
    p.femur = 600
    dst = Path(tmp) / "grid.json"
    assert "FINISHED" in ops.hip_export(filepath=str(dst))
    grid = read_export(dst)
    assert len(grid["局部曲面"]) == 41 and grid["随动系数"][-2:] == [0.5, 0.0]
    assert abs(grid["桥面"][64][1] - 102) < 1e-5
    path = Path(tmp) / "guide.json"
    ops.export(filepath=str(path))
    d = g.load(path)
    assert read_export(path) == d
    assert d == g.load(src / "plugins/figure_guide/catalog.json")
    d["风格"][0] = "自定义"
    for row in d["数据"]:
        row["风格"] = "自定义"
    path.write_text(json_io.dumps(d, ensure_ascii=False))
    ops.load(filepath=str(path))
    assert p.style == "自定义" and m.query(p)["结果"]
    path.write_text("{}")
    initial = p.pelvis
    try:
        ops.hip_load(filepath=str(path))
    except RuntimeError:
        pass
    assert initial == p.pelvis
    try:
        ops.load(filepath=str(path))
    except RuntimeError:
        pass
    assert p.style == "自定义"
    ops.reset()
    assert p.style == "二次元游戏"
assert "FINISHED" in bpy.ops.preferences.addon_install(
    filepath=str(src / "downloads/morpheion-blender-4.5-0.0.1.zip")
)
assert "FINISHED" in bpy.ops.preferences.addon_enable(module="morpheion_agentkit")
import morpheion_agentkit
assert Path(morpheion_agentkit.__file__).is_relative_to(os.environ["BLENDER_USER_SCRIPTS"])
from morpheion_agentkit.scan_panel import reference

assert (
    len(reference(g.export_scan(g.calculate(g.load(), p.style, p.sex, p.kind)))[0]) == 7
)
assert set(bpy.data.objects) == before
assert "FINISHED" in bpy.ops.preferences.addon_disable(module="figure_guide")
print("插件回装及量形兼容通过")

knob = (src / "tests/fixtures/knob.json").read_text(encoding="utf-8")
loft = bpy.ops.view3d.morpheion_agentkit_loft
assert "FINISHED" in loft(action="NEW", recipe=knob)
part = bpy.context.active_object
mesh = part.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
mesh.calc_loop_triangles()
assert len(mesh.loop_triangles) == 5472
changed = json.loads(knob, object_pairs_hook=check_keys)
assert set(changed) == {"cross_sections", "ring_points", "segments", "capped"}
changed["cross_sections"][-1][0] = 35
assert "FINISHED" in loft(action="UPDATE", recipe=json.dumps(changed, ensure_ascii=False))
assert abs(bpy.context.active_object.dimensions.z - 0.035) < 1e-6
assert "FINISHED" in loft(action="REVERT")
assert abs(bpy.context.active_object.dimensions.z - 0.034) < 1e-6
assert "FINISHED" in bpy.ops.preferences.addon_disable(module="morpheion_agentkit")
print("PASS: installed both archives, guide exchange, loft, update and revert")

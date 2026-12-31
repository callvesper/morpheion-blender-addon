# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Shared sidebar lifecycle. Object choice, recipes and checks stay in the tool."""

from .contact_panel import ERRORS, ready
from .core import check
from .interpose_motion import seek
from .routes import canonical


def reset(o, c):
    o.message = o.token = o.stats = ""


def inputs(c, raw):
    if type(raw) is dict and set(raw) == {"对象", "配方"}:
        check(
            type(raw["对象"]) is str and type(raw["配方"]) is dict,
            "请指定裁片对象和配方",
        )
        ob = c.view_layer.objects.get(raw["对象"])
        check(ob and ob.type == "MESH", "目标裁片不在视图层")
        return ob, raw["配方"]
    return c.active_object, raw


def buttons(ui, o, operator, label):
    ui.prop(o, "path")
    ui.prop(o, "amount")
    row = ui.row(align=True)
    row.operator(operator, text="试算").action = "TRIAL"
    side = row.row()
    side.enabled = bool(o.token)
    side.operator(operator, text="装入").action = "APPLY"
    row = ui.row(align=True)
    for mode, title in [("CHECK", "复测"), ("PEAK", "峰帧"), ("DROP", "撤" + label)]:
        row.operator(operator, text=title).action = mode


def activate(c, o):
    if c.active_object:
        c.active_object.select_set(False)
    c.view_layer.objects.active = o
    o.select_set(True)


def execute(
    op,
    c,
    o,
    scene,
    current,
    label,
    *,
    layer=False,
    transfer=False,
    peak_key="峰帧",
    omit=None,
):
    """Trial tokens apply once. Generated layers switch selection to their owner on drop."""
    action = op.action
    try:
        ready(c)
        if action in ("TRIAL", "APPLY"):
            target, doc = current(c, o)
            install = action == "APPLY"
            check(not install or o.token, "请先试算")
            rec = scene.evaluate(
                c, target, doc, install=install, expected=o.token if install else None
            )
            o.token = "" if install else rec["批次"]
            if layer:
                o.message = "已装入 · 选中" + label if install else "试算已复原"
                if install:
                    activate(c, c.scene.objects[rec["目标"]])
            elif install:
                o.message = "已装入 · 原件保留" if transfer else "已装入 · 原裁片保留"
            else:
                o.message = "试算完成 · 原场已恢复"
        elif layer and action != "CHECK":
            _, source = scene.saved(c, c.active_object)
            if action == "DROP":
                scene.revoke(c, c.active_object)
            activate(c, source)
            reset(o, c)
            o.message = "已撤回 · 选中承载" if action == "DROP" else "已选承载"
            return {"FINISHED"}
        elif action == "DROP":
            info = scene.revoke(c, c.active_object)
            reset(o, c)
            o.message = (
                f"已撤 {info['撤回节点数']} 个轨迹节点"
                if transfer
                else f"已撤 {info['撤回键数']} 个增量键"
            )
            return {"FINISHED"}
        else:
            rec = (
                scene.replay(c, c.active_object)
                if action == "CHECK"
                else scene.verify(c, c.active_object)
            )
            o.token = ""
            if action == "PEAK":
                peak = rec[peak_key]
                if peak_key == "峰移位置":
                    peak = peak[0]
                seek(c, peak)
                o.message = f"已定位第 {peak:g} 帧"
            elif layer:
                o.message = label + "和承载一致"
            else:
                o.message = ("原件和" if transfer else "原衣和") + label + "均已复核"
        o.stats = canonical(
            rec if omit is None else {k: v for k, v in rec.items() if k != omit}
        )
        return {"FINISHED"}
    except ERRORS as exc:
        reset(o, c)
        o.message = str(exc)
        op.report({"ERROR"}, o.message)
        return {"CANCELLED"}

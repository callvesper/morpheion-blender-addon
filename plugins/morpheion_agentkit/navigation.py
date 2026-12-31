# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Grouped sidebar. Only window-manager settings change when switching pages."""

import bpy
from bpy.props import BoolProperty, EnumProperty

from .pages import PARENT, SPLIT, TABS

# Related pages never change object selection or execute a modelling operation.
RELATED = {
    "起稿": ("量体", "保护"),
    "曲面": ("保护", "迁移复查"),
    "连雕": ("曲面", "保护"),
    "通用件": ("碰撞", "布线"),
    "保护": ("曲面", "碰撞"),
    "量体": ("起稿", "关节"),
    "扫截": ("曲面", "关节"),
    "布线": ("迁移复查", "保护"),
    "迁移复查": ("布线", "保护"),
    "关节": ("碰撞", "保护"),
    "屈伸": ("碰撞", "保护"),
    "骨架复查": ("屈伸", "碰撞"),
    "联动": ("骨架复查", "碰撞"),
    "碰撞": ("保护", "适衣"),
    "补样": ("碰撞", "保护"),
    "同移": ("碰撞", "骨架复查"),
    "转移": ("碰撞", "保护"),
    "摄影": ("配色", "调色"),
    "配色": ("摄影", "调色"),
    "调色": ("摄影", "配色"),
    "发束": ("梳理", "摄影"),
    "梳理": ("摄影", "碰撞"),
    "饰组": ("联动", "碰撞"),
}
HINTS = {
    "关节": "同姿剖面与搭盖  ·  plan joint",
    "屈伸": "分布扭转  ·  plan twist",
    "布线": "多姿势减面  ·  mesh --lod",
    "曲面": "候选排序  ·  plan surface-rank",
    "保护": "多姿试修  ·  plan local-fit",
    "摄影": "同灯对照  ·  plan gallery",
    "碰撞": "换重受力  ·  plan balance",
    "扫截": "四缘曲线  ·  plan body-curves",
}
FIELDS = {tab: f"morpheion_agentkit_page_{i}" for i, tab in enumerate(TABS)}
_registered = []
_originals = []


class Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    separate: BoolProperty(
        name="使用旧版独立标签",
        default=False,
        description="保留独立标签和原按钮位置，修改后重启 Blender 生效",
    )

    def draw(self, context):
        self.layout.prop(self, "separate")
        self.layout.label(text="保存偏好设置并重启 Blender 后生效")


def select(context, page):
    region = next(r for r in context.area.regions if r.type == "UI")
    tab = PARENT[page]
    setattr(context.window_manager, FIELDS[tab], page)
    region.active_panel_category = tab
    context.area.tag_redraw()


class Jump(bpy.types.Operator):
    bl_idname = "morpheion_agentkit.open_page"
    bl_label = "切换造型台工具"
    bl_description = "仅切换工具页，保留当前对象与编辑记录"
    page: EnumProperty(items=[(p, p, tab) for p, tab in PARENT.items()])

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D" and context.area.spaces.active.show_region_ui

    def execute(self, context):
        select(context, self.page)
        return {"FINISHED"}


def navigator(tab, index):
    pages = TABS[tab]

    class Navigation(bpy.types.Panel):
        bl_label = "造型台工具"
        bl_idname = f"MORPHEION_AGENTKIT_PT_navigation_{index}"
        bl_category = tab
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_order = -100
        bl_options = {"HIDE_HEADER"}

        def draw(self, c):
            ui = self.layout
            wm = c.window_manager
            page = getattr(wm, FIELDS[tab])
            cols = 2 if len(pages) == 4 else 3
            grid = ui.grid_flow(row_major=True, columns=cols, even_columns=True, align=True)
            for target in pages:
                grid.prop_enum(wm, FIELDS[tab], target, text=target)
            row = ui.row(align=True)
            row.scale_y = 0.9
            row.label(text="关联", icon="LINKED")
            for target in RELATED.get(page, ("碰撞", "保护")):
                row.operator(Jump.bl_idname, text=target).page = target
            if page in HINTS:
                ui.label(text=HINTS[page], icon="CONSOLE")
            if page == "骨架复查":
                from .rig_panel import Panel

                if not Panel.poll(c):
                    ui.label(text="请选已记录姿势的主件", icon="INFO")

    Navigation.__name__ = Navigation.bl_idname
    return Navigation


def visible(tab, page, original):
    def poll(cls, c):
        return getattr(c.window_manager, FIELDS[tab], None) == page and (original is None or original(c))

    return classmethod(poll)


def install(modules, separate=None):
    bpy.utils.register_class(Preferences)
    _registered.append(Preferences)
    if separate is None:
        addon = bpy.context.preferences.addons.get(__package__)
        separate = bool(addon and addon.preferences.separate)
    if separate:
        return
    bpy.utils.register_class(Jump)
    _registered.append(Jump)
    for i, (tab, pages) in enumerate(TABS.items()):
        setattr(
            bpy.types.WindowManager,
            FIELDS[tab],
            EnumProperty(
                name=tab, items=[(p, p, p) for p in pages], default=pages[0], options={"SKIP_SAVE"}
            ),
        )
        cls = navigator(tab, i)
        bpy.utils.register_class(cls)
        _registered.append(cls)
    found = set()
    for mod in modules:
        for cls in vars(mod).values():
            if not (
                isinstance(cls, type)
                and issubclass(cls, bpy.types.Panel)
                and cls.__module__ == mod.__name__
            ):
                continue
            page = SPLIT.get(mod.__name__.split(".")[-1], cls.bl_category)
            tab = PARENT[page]
            found.add(page)
            # Restore exactly the declarations we replaced, including inherited poll.
            _originals.append((cls, {k: vars(cls).get(k) for k in ("bl_category", "poll", "bl_options")}))
            cls.bl_category = tab
            cls.poll = visible(tab, page, getattr(cls, "poll", None) if "poll" in vars(cls) else None)
            if page in ("保护", "扫截") or cls.bl_idname == "VIEW3D_PT_morpheion_agentkit_start":
                cls.bl_options = set()
    if found != set(PARENT):
        raise RuntimeError("工具页与注册面板不一致 " + str(found ^ set(PARENT)))


def uninstall():
    while _originals:
        cls, attrs = _originals.pop()
        for key, value in attrs.items():
            if value is not None:
                setattr(cls, key, value)
            elif key in vars(cls):
                delattr(cls, key)
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    for key in FIELDS.values():
        if hasattr(bpy.types.WindowManager, key):
            delattr(bpy.types.WindowManager, key)

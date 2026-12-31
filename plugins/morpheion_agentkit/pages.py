# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Stable page identifiers shared by the CLI and Blender. No bpy dependency."""

# Tab, pages in display order. Each page keeps the panel order of its module(s).
TABS = {
    "造型台": ("起稿", "曲面", "连雕", "通用件"),
    "量测复查": ("保护", "量体", "扫截", "布线", "迁移复查"),
    "骨架关节": ("关节", "屈伸", "骨架复查", "联动"),
    "装配动作": ("碰撞", "补样", "同移", "转移"),
    "衣装发束": ("裁片", "适衣", "改摆", "叠片", "覆层", "扩口", "发束", "梳理", "饰组"),
    "摄影材质": ("摄影", "配色", "调色"),
}
PARENT = {p: tab for tab, pages in TABS.items() for p in pages}
# The former 造型台 tab held seven unrelated panels. Other tabs map 1:1 to pages.
SPLIT = {
    "panel": "起稿",
    "adaptive_panel": "曲面",
    "surface_panel": "曲面",
    "local_panel": "保护",
    "scan_panel": "扫截",
}


def location(page):
    return PARENT[page] + " / " + page if page else "仅座舱"

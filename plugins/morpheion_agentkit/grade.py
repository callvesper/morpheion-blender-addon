# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit material adjustments. Do not change the support coordinates of installed pigments."""

import re
from copy import deepcopy

from .core import check
from .grade_slot import Routing
from .locks import label
from .pigment import code, recipe
from .pose import stamp
from .routes import number


def shading(raw):
    check(
        type(raw) is dict
        and set(raw)
        <= {"分界", "过渡", "深度", "暗调", "暗调量", "边色", "描边", "边幂", "反光", "背光色"},
        "请核对光阶参数",
    )
    return dict(
        分界=number(raw.get("分界", 0.42), 0.01, 0.99, "光阶分界"),
        过渡=number(raw.get("过渡", 0.19), 0.002, 1.0, "光阶过渡"),
        深度=number(raw.get("深度", 0.14), 0.0, 0.95, "光阶深度"),
        暗调=code(raw.get("暗调", "#77628c")),
        暗调量=number(raw.get("暗调量", 0.1), 0.0, 1.0, "暗调量"),
        边色=code(raw.get("边色", "#472945")),
        描边=number(raw.get("描边", 0.0), 0.0, 1.0, "描边浓度"),
        边幂=number(raw.get("边幂", 6.0), 1.0, 42.0, "边缘指数"),
        反光=number(raw.get("反光", 0.0), 0.0, 3.0, "边缘反光"),
        背光色=code(raw.get("背光色", "#ffeaff")),
    )


def sheen(kind, raw):
    check(
        kind == "发丝"
        and type(raw) is dict
        and set(raw) <= {"宽带", "细带", "偏角", "散射", "压纹", "尖端", "发根", "强度"},
        "丝光只适用发丝材质",
    )
    return dict(
        宽带=number(raw.get("宽带", 18.0), 2.0, 160.0, "宽带指数"),
        细带=number(raw.get("细带", 105.0), 15.0, 512.0, "细带指数"),
        偏角=number(raw.get("偏角", 0.11), -0.6, 0.6, "细带偏置"),
        散射=number(raw.get("散射", 0.68), 0.0, 2.0, "横向散射"),
        压纹=number(raw.get("压纹", 0.36), 0.0, 1.0, "压低条纹"),
        尖端=number(raw.get("尖端", 0.15), 0.0, 1.0, "尖端透色"),
        发根=number(raw.get("发根", 0.18), 0.0, 1.0, "根部暗度"),
        强度=number(raw.get("强度", 0.42), 0.0, 3.0, "丝光强度"),
    )


class Adjustment:
    def __init__(self, spec):
        check(
            type(spec) is dict
            and {"名称", "调整"} <= set(spec) <= {"名称", "调整", "曝光EV", "接续"}
            and type(spec["调整"]) is list
            and 1 <= len(spec["调整"]) <= 128,
            "需要名称和明确的材质调整表",
        )
        self.prev = spec.get("接续")
        if "接续" in spec:
            check(
                type(self.prev) is str and re.fullmatch("[a-f0-9]{64}", self.prev),
                "接续需要顶层批次的 64 位小写指纹",
            )
        self.name = label(spec["名称"])
        self.ev = number(spec.get("曝光EV", 0.0), -4.0, 4.0, "曝光EV")
        allowed = {
            "基色",
            "暗色",
            "高光色",
            "纹色",
            "光泽",
            "轮廓",
            "纹样",
            "不透明度",
            "明度",
            "暗部下限",
            "光源轴",
            "遮蔽",
            "频率",
            "细纹",
            "眼球",
            "色层",
            "光阶",
            "丝光",
            "根梢",
            "虹彩",
            "透光",
        }
        self.routes = Routing(spec["调整"], allowed)
        self.updates = self.routes.updates
        self.digest = stamp(spec)

    def apply(self, alias, source):
        check(alias in self.updates, "清单未列材质 " + alias)
        cfg = recipe(source)
        old = deepcopy(cfg)
        for k, value in self.updates[alias].items():
            if k == "眼球":
                check(
                    k in cfg and type(value) is dict and set(value) <= {"眼白", "瞳色", "光点"},
                    "保留眼球坐标、视线和瞳孔比例",
                )
                cfg[k].update(value)
            elif k == "色层":
                by_name = {r["名称"]: r for r in cfg[k]}
                check(type(value) is dict and set(value) <= by_name.keys(), "没有对应的随形色层")
                for name, params in value.items():
                    check(
                        type(params) is dict and set(params) <= {"色号", "浓度", "羽化", "明度"},
                        "保留随形色层的形状和位置",
                    )
                    by_name[name].update(params)
            elif k in ("细纹", "光阶", "丝光", "虹彩", "根梢", "透光"):
                check(type(value) is dict, "材质细节需要参数表")
                cfg.setdefault(k, {}).update(value)
            else:
                cfg[k] = deepcopy(value)
        cfg["明度"] = number(cfg["明度"], 0.02, 10.0, "明度") * 2.0**self.ev
        if "透光" in self.updates[alias]:
            cfg.pop("透明方式", None)
        result = recipe(cfg)
        check(result != old or alias in self.routes.split, "调整没有变化 " + alias)
        return result

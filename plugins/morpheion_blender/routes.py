# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
from math import isfinite
import re
from . import json_io as json
from .core import check


def canonical(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def number(x, low, high, key):
    check(
        type(x) in (int, float) and low <= x <= high and isfinite(x),
        f"{key} 需要 {low} 到 {high} 的有限数",
    )
    return float(x)


def vec(x, n, limit, key):
    check(isinstance(x, (list, tuple)) and len(x) == n, f"{key} 需要 {n} 个数")
    return [number(i, -limit, limit, key) for i in x]


def ids(x):
    check(
        isinstance(x, list) and 2 <= len(x) <= 4096 and all(type(i) is int and i >= 0 for i in x),
        "缝边需要至少两个有序点号",
    )
    check(len(set(x)) == len(x), "同一缝边不应重复材料点")
    return x


def control_spec(r, q, get):
    def position(v):
        if type(v) is int and v >= 0:
            return v
        if type(v) is dict:
            check(
                set(v) == {"视图", "平面"} and v["视图"] in ("正", "背", "正X", "负X", "俯", "仰"),
                "射线定位需要视图（正/背/正X/负X/俯/仰）及平面毫米坐标",
            )
            return dict(视图=v["视图"], 平面=vec(v["平面"], 2, 1e6, "平面"))
        return vec(v, 3, 1e6, "定位")

    controls = r.pop("控点", None)
    pins = r.pop("保护", [])
    check(type(controls) is list and 1 <= len(controls) <= 16, "请给 1–16 个控点")
    check(type(pins) is list and len(pins) <= 32, "保护点最多 32 个")
    q.update(
        半径=get("半径", 16, 0.01, 80),
        容差=get("容差", 2, 0, 10),
        控点=[],
        保护=[position(p) for p in pins],
    )
    if "网格指纹" in r:
        stamp = r.pop("网格指纹")
        check(type(stamp) is str and re.fullmatch("[0-9a-f]{64}", stamp), "无效网格指纹")
        q["网格指纹"] = stamp
    for item in controls:
        check(
            type(item) is dict and set(item) in ({"定位", "法向"}, {"定位", "位移"}, {"定位", "目标"}),
            "每个控点需要定位，加法向毫米数、三轴位移或目标坐标",
        )
        out = dict(定位=position(item["定位"]))
        if "法向" in item:
            out["法向"] = number(item["法向"], -3, 3, "法向")
        elif "目标" in item:
            out["目标"] = vec(item["目标"], 3, 1e6, "目标")
        else:
            out["位移"] = vec(item["位移"], 3, 3, "位移")
            check(sum(v * v for v in out["位移"]) <= 9, "控点位移长度不能超过 3 mm")
        q["控点"].append(out)


def scan_options(r, overview=False):
    q = {}
    for k, default, hi in (("接续差", 0.025, 10), ("角差", 2, 180), ("曲率差", 0.035, 20)):
        q[k] = number(r.pop(k, default), 1e-6, hi, k)
    q["上限"] = r.pop("上限", 5)
    check(type(q["上限"]) is int and 1 <= q["上限"] <= 24, "上限须为 1–24")
    for k in ("剖面", "图", "分区", "自交") if overview else ("剖面",):
        q[k] = r.pop(k, False)
        check(type(q[k]) is bool, k + "须为布尔值")
    if overview:
        q["带角"] = number(r.pop("带角", 7), 0.1, 90, "带角")
        q["折边角"] = number(r.pop("折边角", 5), 0.1, 180, "折边角")
        if "步距" in r:
            q["步距"] = number(r.pop("步距"), 0.001, 100, "步距")
        q["半窗"] = r.pop("半窗", 4)
        check(type(q["半窗"]) is int and 3 <= q["半窗"] <= 12, "半窗需为 3–12 的整数")
        if "范围" in r:
            bounds = r.pop("范围")
            check(type(bounds) is list and len(bounds) == 2, "范围需要两个世界坐标 [最小,最大]")
            q["范围"] = [vec(v, 3, 1e6, "范围") for v in bounds]
            check(all(a < b for a, b in zip(*q["范围"])), "范围最小值需小于最大值")
        views = ("正", "正X", "俯", "背", "负X", "仰")
        names = r.pop("视图", list(views))
        if type(names) is str:
            names = [names]
        check(
            type(names) is list
            and 1 <= len(names) <= len(views)
            and all(t in views for t in names)
            and len(set(names)) == len(names),
            "视图用不重复的正、背、正X、负X、俯、仰",
        )
        q["视图"] = names
    return q


def overview_options(raw):
    check(type(raw) is dict, "总览需要一个对象")
    r = raw.copy()
    q = scan_options(r, True)
    check(not r, "未识别总览选项 " + "、".join(r))
    return q


def pop_stamp(r, q):
    if "网格指纹" in r:
        stamp = r.pop("网格指纹")
        check(type(stamp) is str and re.fullmatch("[0-9a-f]{64}", stamp), "无效网格指纹")
        q["网格指纹"] = stamp


def depth_options(raw):
    """Shared by the model, blank studies and image picks. Reject misspelled options."""
    check(type(raw) is dict, "深度选项需要对象")
    r = raw.copy()
    q = dict(
        半径=number(r.pop("半径", 5), 0.05, 250, "半径"),
        格数=r.pop("格数", 33),
        阈值=number(r.pop("阈值", 0.02), 0, 10, "阈值"),
        矩阵=r.pop("矩阵", False),
    )
    q["连续"] = r.pop("连续", False)
    check(type(q["连续"]) is bool, "连续用布尔值")
    if q["连续"]:
        q.update(scan_options(r))
    n = q["格数"]
    check(type(n) is int and n % 2 == 1 and 13 <= n <= 65, "格数需要 13–65 的奇数")
    check(type(q["矩阵"]) is bool, "矩阵需为布尔值")
    if "参照" in r:
        other = r.pop("参照")
        check(type(other) is str and 0 < len(other) < 256, "请提供参照网格名")
        q.update(参照=other)
    check(not r, "未识别深度选项 " + "、".join(r))
    return q


def depth_location(raw):
    if type(raw) is int:
        check(raw >= 0, "求值点号不能为负")
        return raw
    if type(raw) is dict:
        if set(raw) == {"起点", "方向"}:
            axis = vec(raw["方向"], 3, 1e6, "方向")
            check(sum(v * v for v in axis) > 1e-20, "射线方向不能为零")
            return dict(起点=vec(raw["起点"], 3, 1e9, "起点"), 方向=axis)
        check(
            set(raw) == {"视图", "平面"} and raw["视图"] in ("正", "背", "正X", "负X", "俯", "仰"),
            "定位需要视图与平面，或起点与方向",
        )
        return dict(视图=raw["视图"], 平面=vec(raw["平面"], 2, 1e6, "平面"))
    check(isinstance(raw, (list, tuple)), "深度需要定位，请给点号、世界坐标或射线")
    return vec(raw, 3, 1e6, "定位")


def curve_spec(r, q, get):
    q.update(
        半径=get("半径", 5, 0.05, 250),
        定位=depth_location(r.pop("定位", None)),
        容差=get("容差", 2, 0, 100),
    )
    if "横向" in r:
        axis = vec(r.pop("横向"), 3, 1e6, "横向")
        check(sum(a * a for a in axis) > 1e-14, "横向不能为零")
        q["横向"] = axis
    if "拟合半径" in r:
        q["拟合半径"] = get("拟合半径", 0, q["半径"] * 0.15, q["半径"] * 0.55)
    pop_stamp(r, q)
    if "目标曲率" in r:
        goal = r.pop("目标曲率")
        if goal == "邻域":
            q["目标曲率"] = goal
        else:
            if isinstance(goal, (tuple, list)):
                check(len(goal) in (2, 3), "目标曲率用标量、[横,纵] 或 [横,纵,混合]")
                q["目标曲率"] = vec(goal, len(goal), 20, "目标曲率")
            else:
                q["目标曲率"] = number(goal, -20, 20, "目标曲率")
            q["外移"] = get("外移", 0, -3, 3)
        pins = r.pop("保护", [])
        check(
            type(pins) is list
            and len(pins) <= 32
            and all(type(t) is int and t >= 0 for t in pins)
            and len(pins) == len(set(pins)),
            "曲率保护用至多 32 个互异点号",
        )
        q["保护"] = pins


def check_grids(items):
    check(sum(x.get("图", False) for x in items) <= 3, "总览带图一次最多三项")
    check(sum(x.get("上限", 0) for x in items if x.get("剖面")) <= 800, "剖面过多，请缩小上限或分批")
    # Leave room for the full query metadata in the 4 MiB local bridge packet.
    check(
        sum(x["格数"] ** 2 for x in items if x.get("矩阵")) <= 42000,
        "深度矩阵太多，请降低格数或分批请求（合计最多 42000 格）",
    )


def parse(raw):
    check(type(raw) is dict,"控点配方需为对象")
    r=raw.copy()
    check(r.pop("流程",None)=="身体","只处理独立网格")
    mode=r.pop("操作",None)
    q=dict(操作=mode)
    def get(name,default,lo,hi):return number(r.pop(name,default),lo,hi,name)
    check(mode in ("曲率","控点"),"未知修形操作")
    (curve_spec if mode=="曲率" else control_spec)(r,q,get)
    check(not r,"不支持的字段 "+"、".join(r))
    return q


def depth_brief(data):
    """Normal samples stay in Blender. Keep the point, scale, uncertainty and distances."""
    result = {
        k: data[k]
        for k in ("对象", "材料点", "测点mm", "沿内向同件下一层mm", "提示", "连续性")
        if k in data
    }
    r = data["局部"]
    result["局部"] = {
        k: r[k] for k in ("半径mm", "中心凹深mm", "判读", "判读门槛mm", "基准差mm") if k in r
    }
    if "射线" in data:
        result["射线"] = {
            k: data["射线"][k] for k in ("起点mm", "首交距离mm", "同件层数", "首两层间距mm", "入射角度")
        }
    if "参照" in data:
        result["参照"] = {
            k: v for k, v in data["参照"].items() if k not in ("三角面", "沿线交点mm", "最近点mm")
        }
    if "连续性" in data:
        s = data["连续性"]
        brief = {
            k: s[k]
            for k in ("命中点", "可测点", "超限点", "区域数", "省略区域", "各项峰值", "正轴半跨mm")
        }
        if "径向弦高" in s:
            brief["径向弦高"] = [
                {k: v for k, v in row.items() if k not in ("缺测方向度", "极值方向度")}
                for row in s["径向弦高"]
            ]
        if "重复沟" in s:
            brief["重复沟"] = {k: v for k, v in s["重复沟"].items() if k != "中线横距和弦高mm"}
        if s["实边"].get("边数"):
            brief["实边"] = {
                k: v
                for k, v in s["实边"].items()
                if k in ("边数", "角度P50P95", "最大夹角度", "峰边", "峰位置mm", "类型")
            }
        brief["问题区"] = [
            dict(
                位置mm=r["位置mm"],
                点数=r["点数"],
                方向=r["方向"],
                超限倍数=r["超限倍数"],
                **{r["主项"]: r[r["主项"]]},
            )
            for r in s["问题区"]
        ]
        result["连续性"] = brief
    return result


def curve_brief(v):
    out = {
        key: v[key]
        for key in (
            "对象",
            "材料点",
            "测点mm",
            "拟合半径mm",
            "中心顶点",
            "目标曲率每mm",
            "最大曲率误差每mm",
            "中心外移mm",
            "影响点",
            "峰值mm",
            "提示",
            "过渡方式",
            "半径外最大位移mm",
        )
        if key in v
    }
    for k in ("原形", "邻域", "试形"):
        if v.get(k):
            out[k + "曲率每mm"] = v[k]["曲率每mm"]
    if "前后复测" in v:
        out.update(
            表面复测每mm=v["前后复测"][1]["表面采样曲率每mm"],
            过渡前后=[a["过渡"]["峰值"] for a in v["前后复测"]],
        )
    return out

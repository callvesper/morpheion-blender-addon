# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Shared order of work. Data are declared by the caller, never inferred from a filename."""

from .core import check

GENERAL = (
    ("尺寸与基准", "确定用途、单位、轴向和关键尺寸", "按已知长度核对比例，标出安装面、对称面和必须保留的间隙。"),
    ("主体体块", "用截面、路径或已有网格搭出主体", "对照多视轮廓、包围尺寸和关键截面，确认各部件相对位置。"),
    ("曲面与细节", "调整曲率、厚度和转折，按需添加细节", "检查相邻截面、接缝和固定区，保留设计中的锐边与开口。"),
    ("拓扑与连接", "整理布线、法向与部件连接", "检查退化面、自交和意外开边。组合件另查配合和可动范围。"),
    ("形体验证", "在目标尺度复查实际求值网格", "复测关键尺寸与轮廓，按用途检查静态间隙或代表姿态，标明未测项。"),
    ("交付复查", "保存独立工程或导出件，再重新打开", "比对尺寸、轴向、部件和依赖，按需核对材质与动画。"),
)

BASE = (
    (
        "头颈",
        "先用正侧参照定全身比例、头颈轮廓、下颌和耳根",
        "保留无遮挡正、斜、侧、后视图，标明遮挡处假设。",
    ),
    (
        "眼球",
        "做左右独立眼球、眶腔与上下睑开口",
        "核对角膜与睑缘贴合、左右转视和闭眼，区分静态与动作检查。",
    ),
    (
        "口腔",
        "先量人中和唇颏的横纵曲面与斜向过渡，再做唇缝、口腔内壁、舌体和所需牙弓",
        "正、斜、侧复查口角与下颌。分开脸型和闭唇修形，查默认露齿、咬合及微笑和张口过渡中的唇舌、牙弓与内壁穿插。",
    ),
    ("躯干", "从颈肩接胸背、腰腹、骨盆和胯部", "同外展角看肩线和肩背横截面。按肩髋垂高对照胸部中心、最前点与下缘，再查腰胯宽深和转折。"),
    ("四肢", "接肩臂、肘腕、髋膝和小腿", "检查关节方向、近端衔接和向腕踝的收束。"),
    (
        "手足",
        "选手足通用件，核对指节比例、拇指方向与腕踝连接",
        "握拳、松拳、分指及复位时检查拳峰、虎口内隙、甲床贴合与跨指穿插。沿各趾轴量宽厚与趾尖上收。裸足踮脚查前掌支撑、足弓、后跟与踝前折角，复查趾缝和甲床。",
    ),
    (
        "素体复验",
        "无遮挡检查完整素体",
        "头颈、双眼、口腔、身体和手足齐备后，复核全身正侧背、局部连接、开口、自交与代表动作。标注未测项。",
    ),
)
DETAILS = (
    ("头发", "用发束曲线分层搭建发型，保留眼睑与耳部空间", "用发束复验试片，检查正侧投影、发根、眉睫、眼耳遮挡与转头间隙。"),
    ("服装", "按素体定位裁片，缝合并保留固定区", "用裁片复验检查厚度、偏移、褶形、关节处间隙和布面回摆。"),
    ("饰品与细节", "按已定承载面排列饰组，分层装配翼片和挂件", "用饰组复验核对悬挂点、贴合、刚性边长、层间隔离和动作范围。"),
    ("材质", "检查纹理方向和接缝，按明确图像取色并分配对象材质", "用材质复验检查真实样本、色层和共享保护，再看多光照与动作。"),
)
GROUPS = {
    "general": (("建模", GENERAL[:4]), ("复查与交付", GENERAL[4:])),
    "character": (("素体", BASE), ("细节", DETAILS)),
}
STAGES = {
    "general": "scale blockout surface topology check deliver".split(),
    "character": "head eyes mouth torso limbs extremities review hair clothing details material".split(),
}
RULES = {
    "general": "按用途确定尺度与约束，从整体形体到局部细节，再复查求值结果和交付件。",
    "character": "先做完整素体，再做头发、服装、饰品等细节。头部素体包含眼球和口腔。",
}
ALIASES = {"头壳": "头颈", "头模": "头颈", "body": "素体"}


def guide(done=(), verbose=False, workflow=None):
    check(isinstance(done, (tuple, list)) and all(type(k) is str for k in done), "已有项用阶段名列表")
    # Pre-migration --done and manifests used character steps without a workflow tag.
    if workflow is None:
        character = set(STAGES["character"]) | set(ALIASES) | {"素体"} | {s[0] for s in BASE + DETAILS}
        workflow = "character" if character.intersection(done) else "general"
    check(isinstance(workflow, str) and workflow in GROUPS, "workflow 需为 general 或 character")
    (first, base), (second, details) = GROUPS[workflow]
    steps = base + details
    names = [s[0] for s in steps]
    stages = dict(zip(STAGES[workflow], names, strict=True))
    known = set()
    for key in done:
        k = stages.get(key, ALIASES.get(key, key))
        if workflow == "character" and k == "素体":
            known.update(names[: len(BASE) - 1])
        else:
            check(k in names, "未知起稿阶段 " + key + "。使用 " + " ".join(stages))
            known.add(k)
    missing = [s for s in base if s[0] not in known]
    # A claimed review must not suppress a missing part.
    if workflow == "character" and missing and "素体复验" in known:
        missing.append(BASE[-1])
    detail = [s for s in details if s[0] not in known or (missing and workflow == "general")]
    next_row = (missing or detail or [("复查", "复查未覆盖项", "登记实际证据及遗留问题。")])[0]
    result = dict(
        workflow=workflow,
        stage=next((key for key, name in stages.items() if name == next_row[0]), None),
        原则=RULES[workflow],
        当前=first if missing else second if detail else "复查",
        下一步=next_row[0],
        建议=next_row[1],
        复查=next_row[2],
        流程=names,
        验收=0,
        依据="进度为输入声明，不代替实际求值或观感验收",
    )
    if workflow == "character":
        result["素体待做"] = [x[0] for x in missing]
        if missing:
            result["后置"] = [t[0] for t in details]
    else:
        result["待做"] = [s[0] for s in missing + detail]
    if verbose:
        result["各步"] = [
            dict(stage=key, 阶段=k, 工作=w, 检查=t)
            for key, (k, w, t) in zip(stages, steps, strict=True)
        ]
    return result

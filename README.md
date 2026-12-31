# morpheion-blender-addon

**简体中文** · [English](README.en.md)　|　Blender 4.5 - 0.0.1 · [GPL-3.0-or-later](LICENSE)

**morpheion-blender-addon 是一套面向 Blender 建模者的工具，帮助你把造型意图转成可调整的几何参数，并在修改后检查形体、比例和关节变形。**

处理复杂曲面时，最费时间的往往是反复试形。改动一处轮廓后，要判断相邻曲面是否自然、尺寸是否合适，还要看换个姿势会不会穿插。两个插件把参数调整、尺寸参考和几何复查放进 3D 视图侧栏，让你在同一场景中比较方案。

[界面与示例](#界面与示例) · [构建与安装](#build) · [源码](plugins/) · [智能体工具](https://github.com/callvesper/morpheion-agentkit)

## 选哪个插件

| 你的任务 | 选择 |
|---|---|
| 从截面生成模型，反复调整曲面，检查变形后的网格与部件接触 | [造型台](plugins/morpheion_blender/) |
| 根据已知尺寸估算相关部位的参考范围，调整躯干、四肢或胯部预制 | [人体结构建议](plugins/figure_guide/) |

两个插件可以单独安装，也可以一起使用。手动建模只需要 Blender 和对应插件。需要让智能体批量调用工具或复用测量报告时，可另接 [morpheion-agentkit](https://github.com/callvesper/morpheion-agentkit)。

## 界面与示例

### 造型台 · 反复调整同一个模型

![Blender 造型台起稿页，左侧为旋钮模型，右侧为配方新建、更新与撤回操作](docs/morpheion-blender.png)

放样是沿一系列截面生成连续曲面。[旋钮配方](tests/fixtures/knob.json)用 15 道截面控制底座、收腰和顶部。安装后可以直接试一次修改。

1. 在物体模式复制完整配方，打开「造型台 → 起稿 → 独立试样」，点击「粘贴配方新建」。
2. 保持旋钮选中，把最后一道截面的高度从 34 改为 35，复制修改后的完整配方，点击「粘贴并更新」。模型会原位增高 1 mm。
3. 点击「撤回上一次」，比较修改前后的轮廓。用「复制当前配方」保存希望保留的参数。

处理已有网格时，还可以在「量测复查」检查尺寸和侧线，在「骨架关节」检查屈伸形变，在「装配动作」复现指定时刻的碰撞。姿势采样只能说明已检查时刻的情况。

### 人体结构建议 · 从一个尺寸推算比例范围

![人体结构建议侧栏按 160 毫米腰宽查询腰胯外缘，左侧为简化截面试件](docs/figure-guide.png)

在「造型台 → 人体结构建议」选择「二次元游戏 → 女性 → 综合 → 腰胯外缘」，已知尺寸选择「腰宽」，输入 **160 mm**。当前内置库按 7 组参考数据换算，腰胯最大横宽的中位数约为 **314.9 mm**，组间四分位范围约为 **311.2–317.8 mm**。

这里量的是从腰部向下、包含大腿上段的最大左右跨度。它与臀围是不同的测量项目。图中简化试件用于说明轮廓，数值来自参考库。查询不会自动修改网格。角色风格和有意夸张的比例仍由建模者决定。

<a id="build"></a>
## 构建与安装

当前从源码构建。克隆本仓库或下载并解压源码，在仓库根目录运行下方构建命令。生成的两个安装包无需解压。

| 安装包 | Blender 模块名 |
|---|---|
| `downloads/morpheion-blender-4.5-0.0.1.zip` | `morpheion_agentkit` |
| `downloads/figure-guide-4.5-0.0.1.zip` | `figure_guide` |

文件名中的 `4.5` 表示 Blender 版本，`0.0.1` 表示插件版本。若已安装同名模块，请先备份设置并停用旧版。

在 Blender 4.5 打开「编辑 → 偏好设置 → 插件 → 从磁盘安装」，逐个选择所需 ZIP 并启用。在 3D 视图按 `N`，打开「造型台」标签页。

### 从源码构建

在仓库根目录使用 Python 3.11 或更高版本。Windows 上可将 `python3` 换成 `python`。

```bash
python3 -B build.py
python3 -B build.py --check
python3 -B test.py
```

第一条命令在 `downloads/` 下生成两个 ZIP，第二条逐项核对源码与包内文件。第三条要求 Blender 在 PATH 上，或设置 `BLENDER` 为可执行文件的绝对路径。测试使用临时用户目录，实际安装、启用和停用插件，并验证建议库交换与旋钮放样、更新、撤回。

## JSON 配方兼容

新配方和报告统一使用 ASCII 键名。[旋钮示例](tests/fixtures/knob.json)用 `cross_sections` 表示截面，`ring_points` 表示每环点数，`segments` 表示分段数，`capped` 控制封口。对象名称等文本值保留原语言。当前源码兼容读取旧中文键，同一字段的新旧键并存时会报错。[字段表](plugins/morpheion_blender/json_io.py)列出固定键名。未收录的非 ASCII 动态键使用 `__utf8_` 前缀和 UTF-8 十六进制编码，可无损还原。

## 许可与来源

本项目基于 [morpheion-agentkit](https://github.com/callvesper/morpheion-agentkit) 0.0.1 的两个独立插件。源码、内置参数、测试和发行包按 [GNU GPL 第 3 版或任何后续版本](LICENSE) 提供。版权声明、变更和范围见 [NOTICE](NOTICE)。不包含角色工程、模型、训练权重或个人配置。

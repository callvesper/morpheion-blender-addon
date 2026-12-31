# morpheion-blender-addon

**简体中文** · [English](README.en.md)　|　Blender 4.5 - 0.0.1 · [GPL-3.0-or-later](LICENSE)

两个可独立安装的 Blender 插件。两个插件的完整源码都在 [plugins/](plugins/)。使用插件无需安装命令行工具、Codex 或 DSH。

| 插件 | 用途 | 安装包下载 | 展开的源码 |
|---|---|---|---|
| 造型台 | 截面放样、曲面调整、几何测量与复查 | [morpheion-blender-4.5-0.0.1.zip](https://github.com/callvesper/morpheion-blender-addon/releases/download/4.5-0.0.1/morpheion-blender-4.5-0.0.1.zip) | [morpheion_blender](plugins/morpheion_blender/) |
| 人体结构建议 | 按已知尺寸查询参考比例，导入导出分区预制 | [figure-guide-4.5-0.0.1.zip](https://github.com/callvesper/morpheion-blender-addon/releases/download/4.5-0.0.1/figure-guide-4.5-0.0.1.zip) | [figure_guide](plugins/figure_guide/) |

## JSON 键名

新配方和报告统一使用 ASCII 键名。[旋钮示例](tests/fixtures/knob.json)用 `cross_sections` 表示截面，`ring_points` 表示每环点数，`segments` 表示分段数，`capped` 控制封口。对象名称等文本值保留原语言。当前源码兼容读取旧中文键，同一字段的新旧键并存时会报错。[字段表](plugins/morpheion_blender/json_io.py)列出固定键名。未收录的非 ASCII 动态键使用 `__utf8_` 前缀和 UTF-8 十六进制编码，可无损还原。

**Blender 兼容性**　已发布的 4.5-0.0.1 使用旧格式。读取新配方请在[插件仓库](https://github.com/callvesper/morpheion-blender-addon)的 main 分支运行 `python3 -B build.py`，再从磁盘安装。已发布的 ZIP 可使用[旧版旋钮配方](https://github.com/callvesper/morpheion-blender-addon/blob/4.5-0.0.1/tests/fixtures/knob.json)。

## 安装

1. 从上表或 [Release 4.5-0.0.1](https://github.com/callvesper/morpheion-blender-addon/releases/tag/4.5-0.0.1) 下载插件 ZIP，无需解压。文件名中的 `4.5-0.0.1` 依次表示 Blender 版本和插件版本。
2. 打开 Blender 4.5 的「编辑 → 偏好设置 → 插件」，从右上角菜单选「从磁盘安装」。选择一个插件 ZIP 并确认启用。需要两个插件时分开安装。
3. 在 3D 视图按 `N`，打开「造型台」。主插件可在起稿面板粘贴[旋钮样例](tests/fixtures/knob.json)的 JSON 内容。人体结构建议可单独查询尺寸，无需打开角色文件。

主插件沿用 `morpheion_agentkit` 模块名，人体结构建议沿用 `figure_guide`。安装过旧版时，请先备份设置并停用同名旧插件，避免重复注册。

## 从源码构建

在仓库根目录使用 Python 3.11 或更高版本。Windows 上可将 `python3` 换成 `python`。

```bash
python3 -B build.py
python3 -B build.py --check
python3 -B test.py
```

第一条命令在 `downloads/` 下生成两个 ZIP，第二条逐项核对源码与包内文件。第三条要求 Blender 在 PATH 上，或设置 `BLENDER` 为可执行文件的绝对路径。测试使用临时用户目录，实际安装、启用和停用插件，并验证建议库交换与旋钮放样、更新、撤回。

## 许可与来源

本项目基于 morpheion-agentkit 0.0.1 的两个独立插件。源码、内置参数、测试和发行包按 [GNU GPL 第 3 版或任何后续版本](LICENSE) 提供。版权声明、变更和范围见 [NOTICE](NOTICE)。不包含角色工程、模型、训练权重或个人配置。

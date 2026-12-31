# morpheion-blender-addon

**简体中文** · [English](README.en.md)　|　0.0.1 · Blender 4.5 · [GPL-3.0-or-later](LICENSE)

两个可独立安装的 Blender 插件。两个插件的完整源码都在 [plugins/](plugins/)。安装包只在本地生成。使用插件无需安装命令行工具、Codex 或 DSH。

| 插件 | 用途 | 本地构建产物 | 展开的源码 |
|---|---|---|---|
| 造型台 | 截面放样、曲面调整、几何测量与复查 | `downloads/morpheion-blender-0.0.1.zip` | [morpheion_agentkit](plugins/morpheion_agentkit/) |
| 人体结构建议 | 按已知尺寸查询参考比例，导入导出分区预制 | `downloads/figure-guide-0.0.1.zip` | [figure_guide](plugins/figure_guide/) |

## 安装

1. 克隆仓库，在根目录运行 `python3 -B build.py`。两个插件 ZIP 会生成在本机的 `downloads/` 目录。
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

第一条命令更新两个 ZIP，第二条逐项核对源码与包内文件。第三条要求 Blender 在 PATH 上，或设置 `BLENDER` 为可执行文件的绝对路径。测试使用临时用户目录，实际安装、启用和停用插件，并验证建议库交换与旋钮放样、更新、撤回。

## 许可与来源

本项目基于 morpheion-agentkit 0.0.1 的两个独立插件。源码、内置参数、测试和发行包按 [GNU GPL 第 3 版或任何后续版本](LICENSE) 提供。版权声明、变更和范围见 [NOTICE](NOTICE)。不包含角色工程、模型、训练权重或个人配置。

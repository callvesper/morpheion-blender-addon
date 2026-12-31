# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Non-destructive 3D drag session. Only Enter writes a list to the clipboard."""

from . import json_io as json
import bpy
import numpy as np
from bpy_extras import view3d_utils as views
from . import adaptive_panel as batch
from .series import Stack
from . import stroke_hud as hud
from .core import check, unit
from .live import Frame, tree
from .adaptive import Trial
from .detail import material_normals
from .surface import mesh_key
from .surface_panel import key

_active = None


def stripe_shader():
    # Evaluate the reflection at each pixel to avoid vertex-frequency aliasing.
    import gpu

    varying = gpu.types.GPUStageInterfaceInfo("series_reflected")
    varying.smooth("VEC3", "surfaceNormal")
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant("MAT4", "clipMatrix")
    info.push_constant("VEC3", "toward")
    info.push_constant("VEC3", "rightAxis")
    info.vertex_in(0, "VEC3", "position")
    info.vertex_in(1, "VEC3", "normal")
    info.vertex_out(varying)
    info.fragment_out(0, "VEC4", "fragColor")
    info.vertex_source("""
        void main(){
            surfaceNormal=normal;
            gl_Position=clipMatrix*vec4(position,1.0);
        }
    """)
    info.fragment_source("""
        void main(){
            vec3 n=normalize(surfaceNormal);
            float phase=32.0*dot(reflect(-toward,n),rightAxis);
            float fade=1.0-smoothstep(0.6,3.0,fwidth(phase));
            float shade=0.44+0.39*fade*tanh(3.0*cos(phase));
            fragColor=vec4(shade,shade,shade,1.0);
        }
    """)
    return gpu.shader.create_from_info(info)


class Drag(bpy.types.Operator):
    bl_idname = "view3d.morpheion_agentkit_series"
    bl_label = "开始连雕"
    bl_options = {"BLOCKING"}

    def invoke(self, c, event):
        global _active
        try:
            check(_active is None, "请先结束上一次连雕")
            obj = batch.selected(c)
            check(not obj.modifiers, "连雕需要无修改器网格")
            self.area = c.area
            self.region = next(r for r in c.area.regions if r.type == "WINDOW")
            self.camera = c.space_data.region_3d
            frame = Frame(c)
            self.mm = frame.units
            self.base = frame.surface(obj.name)
            self.stamp = key(c), mesh_key(self.base)
            if batch.eligible(obj, c):
                recipe = batch.component(json.loads(obj["放样配方"]))["形体"]
                if "函数面" in recipe:
                    original, _ = batch.build(recipe)
                    actual = (original["v"] / frame.units).astype("f").astype(float) * frame.units
                    if np.array_equal(actual, self.base["v"]):
                        self.base = original
            self.stack = Stack(self.base)
            self.shader = None
            self.radius = c.window_manager.morpheion_agentkit_adaptive.radius
            self.tool = int(c.window_manager.morpheion_agentkit_fine_tool)
            self.strength = c.window_manager.morpheion_agentkit_fine_strength
            self.volume = c.window_manager.morpheion_agentkit_fine_volume
            self.smooth_axis = list(c.window_manager.morpheion_agentkit_smooth_axis)
            self.saved_view = None
            self.hover = None
            self.cursor = None
            self.notice = ""
            self.handles = []
            self.pins = []
            self.base_view = False
            self.stripe = False
            self.mode = None
            self.overlay = None
            self.refresh()
            batch.clear()
            self.handler = bpy.types.SpaceView3D.draw_handler_add(self.paint, (), "WINDOW", "POST_VIEW")
            self.hud_handler = bpy.types.SpaceView3D.draw_handler_add(
                self.overlay_draw, (), "WINDOW", "POST_PIXEL"
            )
            c.window_manager.modal_handler_add(self)
            _active = self
            self.status()
            return {"RUNNING_MODAL"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

    def status(self, note=""):
        self.notice = note
        self.area.header_text_set(
            f"{hud.TOOLS[self.tool]} · 历史 {len(self.stack.past)} · {self.radius:.2f} mm · 控点 {len(self.handles)} · 保护 {len(self.pins)} · 精修保体量 {'开' if self.volume else '关'}   "
            + (
                note
                or "拖动 · Shift 圈选 · Ctrl 保护 · Z 撤回 · Y 恢复 · B 原面 · T 条纹 · Enter 复制 · Esc 退出"
            )
        )
        self.area.tag_redraw()

    def finish(self):
        global _active
        if self.handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handler, "WINDOW")
            self.handler = None
        if self.hud_handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.hud_handler, "WINDOW")
            self.hud_handler = None
        if self.saved_view:
            self.focus((0, 0))
        _active = None
        self.area.header_text_set(None)
        self.area.tag_redraw()

    def refresh(self):
        self.bvh = tree(self.stack.mesh)
        self.surface(self.stack.mesh["v"])

    def surface(self, p):
        base = self.base["v"]
        diff = np.linalg.norm(base - p, axis=1)
        self.points = p
        self.overlay = None
        if not diff.any():
            return
        f = self.base["f"]
        local = f[(diff[f] > 0).any(1)]
        ids = np.unique(local)
        local = f if len(p) < 12000 else f[np.isin(f, ids).any(1)]
        ids, tri = np.unique(local, return_inverse=True)
        tri = tri.reshape(-1, 3)
        self.overlay = (p[ids], tri, material_normals(p[ids], tri), (0.01 + diff.max()) / self.mm)
        self.reference = (base[ids], tri, material_normals(base[ids], tri), 0.01 / self.mm)

    def paint(self):
        import gpu
        from gpu_extras.batch import batch_for_shader

        c = bpy.context
        if c.area != self.area or not c.region_data or (self.base_view and not self.stripe):
            return
        test = gpu.state.depth_test_get()
        mask = gpu.state.depth_mask_get()
        try:
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set("LESS_EQUAL")
            if self.overlay:
                p, f, n, offset = self.reference if self.base_view else self.overlay
                mat = c.region_data.view_matrix
                view = np.asarray(mat)[:3, :3]
                pos = p / self.mm
                ray = (
                    unit(np.asarray(mat.inverted().translation) - pos)
                    if c.region_data.is_perspective
                    else view[2]
                )
                positions = (pos + ray * offset).astype("f")
                if self.stripe:
                    if self.shader is None:
                        self.shader = stripe_shader()
                    shader = self.shader
                    shader.bind()
                    shader.uniform_float("clipMatrix", c.region_data.perspective_matrix)
                    shader.uniform_float("toward", view[2].tolist())
                    shader.uniform_float("rightAxis", view[0].tolist())
                    attrs = {"position": positions, "normal": n.astype("f")}
                else:
                    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
                    shader.bind()
                    attrs = {"pos": positions, "color": batch.tints(n, view, "LIT", None)}
                batch_for_shader(shader, "TRIS", attrs, indices=f.astype("i")).draw(shader)
            if self.base_view:
                return
            gpu.state.depth_test_set("NONE")
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            shader.bind()
            gpu.state.point_size_set(8)
            for ids, color in ((self.handles, (0, 1, 0.42, 1)), (self.pins, (1, 0.22, 0.58, 1))):
                if ids:
                    shader.uniform_float("color", color)
                    batch_for_shader(
                        shader, "POINTS", {"pos": (self.points[ids] / self.mm).astype("f")}
                    ).draw(shader)
        finally:
            gpu.state.point_size_set(1)
            gpu.state.depth_mask_set(mask)
            gpu.state.depth_test_set(test)

    def overlay_draw(self):
        hud.draw(self)

    def aim(self, xy):
        self.cursor = None
        self.hover = None
        if (
            self.base_view
            or not (0 <= xy[0] < self.region.width and 0 <= xy[1] < self.region.height)
            or hud.hit(self, xy)
        ):
            return
        origin = views.region_2d_to_origin_3d(self.region, self.camera, xy)
        ray = views.region_2d_to_vector_3d(self.region, self.camera, xy)
        hit = self.bvh.ray_cast(origin * self.mm, ray)[0]
        if hit is None:
            return
        self.hover = hit / self.mm
        right = views.region_2d_to_location_3d(self.region, self.camera, (xy[0] + 16, xy[1]), self.hover)
        px = self.radius * 16 / max(1.0e-8, (right - self.hover).length * self.mm)
        self.cursor = (*xy, px)

    def focus(self, xy):
        camera = self.camera
        if self.saved_view:
            camera.view_location, camera.view_distance = self.saved_view
            self.saved_view = None
            self.cursor = None
        else:
            self.aim(xy)
            check(self.hover is not None, "光标移到网格后按 F")
            self.saved_view = (camera.view_location.copy(), camera.view_distance)
            camera.view_location = self.hover
            camera.view_distance = min(camera.view_distance * 0.6, 4 * self.radius / self.mm)
            self.cursor = None

    def precise(self, xy):
        # A click previews a single visit. Drag vertically to tune its weight.
        change = (xy[1] - self.xy[1]) / 160
        amount = max(0.01, min(1.0, self.strength + change))
        mode = hud.TOOLS[self.tool]
        request = dict(精修=mode, 半径=self.radius, 定位=self.center, 保护=self.pins.copy())
        if mode == "抚平" and any(self.smooth_axis):
            request["横向"] = self.smooth_axis.copy()
        if mode == "体量补偿":
            request["补量mm3"] = (-1 if self.normal else 1) * amount * np.pi * self.radius**2 * 0.01
        else:
            request.update(强度=amount, 保持体量=self.volume)
        if self.pending is None:
            try:
                self.preview = Stack(self.stack.mesh).stroke(request)
            except ValueError:
                self.mode = None
                raise
            self.first_amount = amount
        self.pending = request
        v = self.stack.mesh["v"].copy()
        item = self.preview
        v[item["ids"]] += (item["new"] - item["old"]) * (amount / self.first_amount)
        self.surface(v)
        self.status(f"{mode}  ·  强度 {amount:.0%}  ·  松开复算")

    def accept(self):
        if self.pending == getattr(self, "preview", {}).get("raw") and self.mode == "fine":
            check(len(self.stack.effective) < 16, "已达 16 笔上限")
            self.stack.push(self.preview)
        else:
            self.stack.stroke(self.pending)
        self.refresh()

    def press(self, xy, event):
        target = hud.hit(self, xy)
        if target is None:
            self.aim(xy)
            self.start(xy, event)
            return
        self.cursor = None
        kind, i = target
        if kind == "step":
            self.stack.seek(i)
            self.base_view = False
            self.refresh()
        if kind == "tool":
            self.tool = i

    def start(self, xy, event):
        check(not self.base_view, "先按 B 切回试算")
        origin = views.region_2d_to_origin_3d(self.region, self.camera, xy)
        ray = views.region_2d_to_vector_3d(self.region, self.camera, xy)
        hit, _, face, _ = self.bvh.ray_cast(origin * self.mm, ray)
        check(hit is not None, "未命中当前网格")
        mesh = self.stack.mesh
        ids = mesh["f"][face]
        point = int(ids[np.linalg.norm(mesh["v"][ids] - np.asarray(hit), axis=1).argmin()])
        self.xy = xy
        self.center = point
        self.depth = hit / self.mm
        if event.ctrl or event.shift:
            self.mode = "pins" if event.ctrl else "handles"
            self.original = list(getattr(self, self.mode))
            self.circle(xy)
            return
        check(point not in self.pins, "不能拖动保护点")
        if point not in self.handles:
            self.handles = [point]
        self.normal = event.alt
        self.pending = None
        if self.tool:
            self.handles = [point]
            self.mode = "fine"
            self.precise(xy)
            return
        self.mode = "move"
        self.weight = None

    def delta(self, xy):
        return (
            np.asarray(views.region_2d_to_location_3d(self.region, self.camera, xy, self.depth) - self.depth)
            * self.mm
        )

    def circle(self, xy):
        from .adaptive import local_mesh
        from .brush_walk import Reach

        radius = min(80.0, float(np.linalg.norm(self.delta(xy))))
        limit = 32 if self.mode == "pins" else 16
        selected = [self.center]
        if radius > 0.01:
            ix, rev, p, f, _, _ = local_mesh(self.stack.mesh, [self.center], radius)
            walk = Reach(p, f, material_normals(p, f), radius)
            d, g = walk.field(rev[self.center])
            selected = ix[(d <= radius) & (g > 0.5)].tolist()
        blocked = self.handles if self.mode == "pins" else self.pins
        active = sorted(set(self.original).symmetric_difference(selected) - set(blocked))
        check(len(active) <= limit, f"圈选超过 {limit} 点，缩小范围")
        setattr(self, self.mode, active)
        self.status(f"圈选半径 {radius:.2f} mm · 松开确认")

    def move(self, xy):
        v = self.delta(xy)
        if self.normal:
            v = np.array([float(xy[1] - self.xy[1]) * 0.005])
        size = np.linalg.norm(v)
        if size < 1e-5:
            self.pending = None
            self.surface(self.stack.mesh["v"])
            return
        v *= self.strength * min(1, 3 / size)

        def request(vec):
            data = dict(法向=float(vec[0])) if self.normal else dict(位移=vec.tolist())
            return dict(
                控点=[dict(定位=i, **data) for i in self.handles], 保护=self.pins.copy(), 半径=self.radius
            )

        # One cached basis for the drag. The full candidate search runs on release.
        if self.weight is None:
            trial = Trial(
                self.stack.mesh, request(np.array([1.0]) if self.normal else np.array([1.0, 0.0, 0.0]))
            )
            _, q, _ = trial.solve(dict(半径=self.radius, 指数=3, 叠加="并合"))
            self.weight = (trial.ix, q - trial.p if self.normal else (q - trial.p)[:, :1])
        ids, weight = self.weight
        p = self.stack.mesh["v"].copy()
        p[ids] += weight * v
        self.surface(p)
        self.pending = request(v)
        self.status(f"拖动预览 {np.linalg.norm(v):.3f} mm · 松开复算")

    def modal(self, c, event):
        if _active is not self:
            return {"CANCELLED"}
        k = event.type
        xy = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        press = event.value == "PRESS"
        if k in ("ESC", "RIGHTMOUSE") or key(c) != self.stamp[0] or c.mode != "OBJECT":
            self.finish()
            return {"CANCELLED"}
        if k not in {
            "LEFTMOUSE",
            "MOUSEMOVE",
            "RET",
            "NUMPAD_ENTER",
            "B",
            "Z",
            "Y",
            "T",
            "C",
            "J",
            "F",
            "V",
            "HOME",
            "END",
            *hud.NUMBERS,
            "WHEELUPMOUSE",
            "WHEELDOWNMOUSE",
        }:
            return {"PASS_THROUGH"} if k == "MIDDLEMOUSE" else {"RUNNING_MODAL"}
        try:
            if press or (k == "LEFTMOUSE" and event.value == "RELEASE"):
                if mesh_key(Frame(c).surface(c.active_object.name)) != self.stamp[1]:
                    self.finish()
                    self.report({"WARNING"}, "求值面已变化，连雕已清除")
                    return {"CANCELLED"}
            if (
                k == "LEFTMOUSE"
                and press
                and 0 <= xy[0] < self.region.width
                and 0 <= xy[1] < self.region.height
            ):
                self.press(xy, event)
            elif self.mode and k in ("MOUSEMOVE", "LEFTMOUSE"):
                if self.mode == "move":
                    self.move(xy)
                elif self.mode == "fine":
                    self.precise(xy)
                else:
                    self.circle(xy)
                if k == "LEFTMOUSE" and event.value == "RELEASE":
                    if self.mode in ("move", "fine") and self.pending:
                        self.accept()
                    self.mode = None
                else:
                    return {"RUNNING_MODAL"}
            elif k == "MOUSEMOVE":
                self.aim(xy)
                self.area.tag_redraw()
                return {"RUNNING_MODAL"}
            elif not self.mode and press:
                if k in hud.NUMBERS:
                    self.tool = hud.NUMBERS.index(k)
                if k == "F":
                    self.focus(xy)
                if k == "V":
                    self.volume = not self.volume
                if k == "J":
                    self.stack.join()
                    self.refresh()
                if k in ("HOME", "END"):
                    self.stack.seek(0 if k == "HOME" else len(self.stack.past) + len(self.stack.future))
                    self.refresh()
                if k in ("RET", "NUMPAD_ENTER"):
                    check(self.stack.effective, "尚无笔迹")
                    c.window_manager.clipboard = json.dumps(
                        [r["pen"] for r in self.stack.effective], ensure_ascii=False
                    )
                    self.finish()
                    return {"FINISHED"}
                if k in ("Z", "Y"):
                    self.stack.step(k == "Y" or event.shift)
                    self.refresh()
                if k == "B":
                    self.base_view = not self.base_view
                if k == "T":
                    self.stripe = not self.stripe
                if k == "C":
                    self.handles, self.pins = [], []
                if k.startswith("WHEEL"):
                    if event.ctrl:
                        self.strength = round(
                            min(1.0, max(0.05, self.strength + (0.05 if k == "WHEELUPMOUSE" else -0.05))), 4
                        )
                    else:
                        self.radius = max(
                            0.01, min(80, self.radius * (1.1 if k == "WHEELUPMOUSE" else 1 / 1.1))
                        )
                    self.aim(xy)
            self.status("原面 · B 返回" if self.base_view else "")
        except Exception as exc:
            if self.mode in ("pins", "handles"):
                setattr(self, self.mode, self.original)
            self.mode = None
            self.surface(self.stack.mesh["v"])
            self.status(str(exc))
        return {"RUNNING_MODAL"}


class Control(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "连雕"
    bl_label = "连雕 · 临时预览"
    bl_idname = "VIEW3D_PT_morpheion_agentkit_series"

    def draw(self, c):
        ui = self.layout
        if _active is not None and c.area == _active.area:
            state = _active
            ui.label(
                text=f"{hud.TOOLS[state.tool]}    {state.strength:.0%}    {state.radius:.2f} mm",
                icon="BRUSH_DATA",
            )
            ui.label(text=f"控点 {len(state.handles)}    保护 {len(state.pins)}")
            if hud.TOOLS[state.tool] == "抚平" and any(state.smooth_axis):
                ui.label(
                    text="抚平方向 " + " ".join(f"{a:.3g}" for a in state.smooth_axis)
                )
            ui.label(text="精修保体量已开" if state.volume else "精修保体量已关")
            ui.label(
                text=f"第 {len(state.stack.past)} 步 / 共 {len(state.stack.past) + len(state.stack.future)} 步"
            )
        else:
            ui.prop(c.window_manager.morpheion_agentkit_adaptive, "radius")
            ui.operator(Drag.bl_idname)
            ui.prop(c.window_manager, "morpheion_agentkit_fine_tool")
            if hud.TOOLS[int(c.window_manager.morpheion_agentkit_fine_tool)] == "抚平" or any(
                c.window_manager.morpheion_agentkit_smooth_axis
            ):
                ui.prop(c.window_manager, "morpheion_agentkit_smooth_axis")
            ui.prop(c.window_manager, "morpheion_agentkit_fine_strength", slider=True)
            ui.prop(c.window_manager, "morpheion_agentkit_fine_volume")
        ui.separator()
        for text in (
            "1–9 工具，点击下栏回看",
            "滚轮调半径，Ctrl 滚轮调强度",
            "F 局部放大，J 联解，V 保体量",
            "左拖移动，Alt 拖法向",
            "Shift 圈控点，Ctrl 圈保护",
            "精修点按或上下拖，C 清点组",
            "Z 撤回，Y 恢复",
            "B 原面，T 条纹",
            "Enter 复制操作，Esc 放弃",
            "源件只读，另用连雕回装",
        ):
            ui.label(text=text)


def register():
    wm = bpy.types.WindowManager
    wm.morpheion_agentkit_fine_tool = bpy.props.EnumProperty(
        name="工具", items=[(str(i), t, "") for i, t in enumerate(hud.TOOLS)], default="0"
    )
    wm.morpheion_agentkit_fine_strength = bpy.props.FloatProperty(
        name="强度", default=1.0, min=0.05, max=1.0, precision=2
    )
    wm.morpheion_agentkit_fine_volume = bpy.props.BoolProperty(name="精修保持体量", default=False)
    wm.morpheion_agentkit_smooth_axis = bpy.props.FloatVectorProperty(
        name="抚平方向",
        size=3,
        default=(0, 0, 0),
        description="世界方向投影到测点切面，沿方向优先抚平。全零沿用二次曲面拟合",
    )
    for cls in (Drag, Control):
        bpy.utils.register_class(cls)


def unregister():
    if _active:
        _active.finish()
    for key in ("morpheion_agentkit_fine_strength", "morpheion_agentkit_fine_tool", "morpheion_agentkit_fine_volume", "morpheion_agentkit_smooth_axis"):
        delattr(bpy.types.WindowManager, key)
    for cls in (Control, Drag):
        bpy.utils.unregister_class(cls)

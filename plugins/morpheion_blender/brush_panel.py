# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""Explicit preview and installation of a checked, single-part independent recipe."""
from . import json_io as json
import bpy
import numpy as np
from bpy.props import BoolProperty,EnumProperty,FloatProperty,FloatVectorProperty,IntProperty,PointerProperty
from . import workbench,inspect_surface as kernel,surface_brush as brush,recheck
from .core import check
from .atelier import component,change
from .loft import build
from .live import array,tree,self_hits


class Tools(bpy.types.PropertyGroup):
    mode:EnumProperty(name="方式",items=[('AUTO','按编号试修','')]+[(str(i),k,'') for i,k in enumerate(brush.MODES)])
    index:IntProperty(name="点号",min=0)
    radius:FloatProperty(name="半径 mm",default=4,min=.05,max=48)
    amount:FloatProperty(name="幅度",default=.05,min=-5,max=5,precision=4)
    grab:FloatVectorProperty(name="抓取 mm",default=(0,0,.05),min=-5,max=5,precision=4)
    maximum:FloatProperty(name="限移 mm",default=1,min=.00001,max=5,precision=4)
    preserve:BoolProperty(name="保持轮廓")
    volume:BoolProperty(name="保持体量")
    bilateral:BoolProperty(name="双侧")


def signature(c):
    s=c.window_manager.morpheion_agentkit_scan
    a=c.window_manager.morpheion_agentkit_brush
    return (s.token,s.view,s.balls,a.mode,a.index,a.radius,a.amount,tuple(a.grab),a.maximum,a.preserve,a.volume,a.bilateral)


def measured(c,trial):
    """Exercise Blender tessellation in a disposable scene, without replacing the artist's mesh."""
    scene=bpy.data.scenes.new("造型台 · 试算")
    scene.unit_settings.scale_length=c.scene.unit_settings.scale_length
    group=workbench.Assembly(scene)
    try:
        with c.temp_override(scene=scene,view_layer=scene.view_layers[0]):
            group.populate(trial)
            check(not any(t.get('提示') for t in next(iter(group.outputs.values()))['修形']),"后笔破坏前笔目标")
            c.view_layer.update()
            dg=c.evaluated_depsgraph_get()
            check(dg.scene_eval.original==scene,"试算场景异常")
            data=next(iter(group.parts.values())).evaluated_get(dg).data
            p=array(data.vertices,'co',3).astype(float)*group.unit
            f=array(data.loop_triangles,'vertices',3,'i')
            mesh=dict(v=p,f=f)
            check(not self_hits(mesh,tree(mesh)),"试算发生自交")
            return p,f
    finally:
        group.clear()
        bpy.data.scenes.remove(scene)


def preview(c,state,raw):
    s=c.window_manager.morpheion_agentkit_scan
    a=c.window_manager.morpheion_agentkit_brush
    p,f=state['p'],state['f']
    m=build(component(raw)['形体'])[0]
    balls=json.loads(s.balls)
    locked,_=kernel.restrictions(p,f,balls)
    check(s.view=='ALL','试修需要全表面作邻区复核')
    auto=a.mode=='AUTO'
    if auto:
        report=state['report']
        token=s.token.strip()
        q=kernel.issue(report,token if '/' in token else report['版本']+'/'+token)
        k=q["点"]
        choices=recheck.trials(q)
    else:
        mode=brush.MODES[int(a.mode)]
        k=a.index
        choices=[(mode,a.radius,list(a.grab) if mode=='抓取' else a.amount)]
    opts=dict(保护球=balls,限移=a.maximum,保持体量=a.volume,保持轮廓=a.preserve,对称=a.bilateral,层名='自动试修' if auto else mode)
    base=kernel.scan(p,f,fields=True) if balls else (state['report'],state['fields'])
    options,rejected=recheck.rank(m,p,f,k,choices,opts,base,auto)
    for score,pen in options:
        try:
            trial=change(raw,None,[("加笔",pen)])
            q,g=measured(c,trial)
            row=recheck.evaluate(p,q,f,g,k,pen['半径'],locked,base=base,repair=auto,outline=a.preserve,volume=a.volume,limit=a.maximum)
            check(row["通过"],"、".join(row["需复核"]))
            e=state['fields']['edge']
            moving=np.linalg.norm(q-p,axis=1)>1.e-7
            ids=e[moving[e].any(1)].ravel()
            return dict(试形=trial,复核=row,前后线=(p[ids],q[ids]),选项=signature(c),方案=len(choices),初筛=len(options),原配方=raw)
        except ValueError as ex:
            rejected.append([pen['约束笔'],pen['半径'],str(ex)])
    raise ValueError("保留原件 · "+(" / ".join(sorted(set(x[-1] for x in rejected))) or "无可用半径"))


class TryBrush(bpy.types.Operator):
    bl_idname="view3d.morpheion_agentkit_try_brush"
    bl_label="约束试修"
    bl_options={'REGISTER','UNDO'}
    action:EnumProperty(items=[('TRY','试算',''),('APPLY','应用','')])

    def execute(self,c):
        from . import surface_panel as panel
        try:
            state=panel._last
            ob=c.active_object
            s=c.window_manager.morpheion_agentkit_scan
            check(state and 'report' in state and state['key']==panel.key(c) and state['conditions']==(s.balls,s.view),'请先诊断同一网格')
            check(ob.get('生成器')==workbench.OWNER and ob.get('放样配方') and ob.get('部件数')==1 and
                  not ob.modifiers and not ob.parent and not ob.children and np.allclose(np.array(ob.matrix_world),np.eye(4),atol=1e-9,rtol=0),
                  '仅支持无变换、无挂件和未加厚的独立单件')
            raw=json.loads(ob['放样配方'])
            check('函数面' in component(raw)['形体'],'需要独立函数面')
            p,f,_=panel.read(c)
            check(np.array_equal(p,state['p']) and np.array_equal(f,state['f']),'网格已改，请重新诊断')
            if self.action=='TRY':
                state.pop('preview',None)
                result=preview(c,state,raw)
                check(panel._last is state,"试算期间对象变化，请重测")
                state['preview']=result
                s.overlay="PREVIEW"
            else:
                trial=state.get('preview')
                check(trial and trial['选项']==signature(c) and trial["原配方"]==raw,'条件或配方变化，请重新试算')
                workbench.update(c,ob,trial['试形'])
                panel.clear()
                s.overlay='NONE'
            for area in getattr(c.screen,'areas',()): area.tag_redraw()
            return {'FINISHED'}
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


def controls(ui,c,state):
    a=c.window_manager.morpheion_agentkit_brush
    ui.prop(a,"mode")
    if a.mode!="AUTO":
        ui.prop(a,'index')
        ui.prop(a,'radius')
        ui.prop(a,'grab' if brush.MODES[int(a.mode)]=='抓取' else 'amount')
    ui.prop(a,'maximum')
    for prop in ('preserve','volume','bilateral'):ui.prop(a,prop)
    ui.operator(TryBrush.bl_idname,text='试算并检查邻区').action='TRY'
    trial=state.get('preview')
    if trial and trial["选项"]==signature(c):
        r=trial["复核"]
        ui.label(text=f"候选 {trial['方案']} · 初筛 {trial['初筛']} · 移量 {r['最大位移mm']:.4f} mm")
        ui.label(text=f"全窗峰 {r['分区']['全窗']['全窗峰度']}°")
        ui.label(text="橙为原件，青为试修")
        ui.operator(TryBrush.bl_idname,text='应用到独立件').action='APPLY'


def register():
    for cls in (Tools,TryBrush):bpy.utils.register_class(cls)
    bpy.types.WindowManager.morpheion_agentkit_brush=PointerProperty(type=Tools)


def unregister():
    del bpy.types.WindowManager.morpheion_agentkit_brush
    for cls in (TryBrush,Tools):bpy.utils.unregister_class(cls)

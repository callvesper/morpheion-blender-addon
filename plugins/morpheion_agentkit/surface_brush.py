# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 FormKit Studio contributors
"""One deterministic local stroke on a registered mesh in world millimetres."""
from hashlib import sha256
import numpy as np
from .core import check, quadratic, smootherstep
from .patch_distance import radial
from .forms import edited
from .function_mesh import address,selector,check_quads,snap
from .inspect_surface import graph,restrictions,unit
from .region import volume_change,silhouette
from .surface import hinges
from .routes import number,vec

MODES=("推拉","抓取","膨胀","收缩","平滑","重塑")
TOL=5e-5


def topology(mesh):
    return sha256(np.ascontiguousarray(mesh["f"],dtype='<i4')).hexdigest()


def stroke(mesh,k,mode,radius,amount,**options):
    """Bind UV when possible. Indexed strokes require unchanged topology and a spatial witness."""
    p=mesh['v']
    check(type(k) is int and 0<=k<len(p),"落点越界")
    info=mesh["函数网格"]
    location=selector(info,k)
    pen=dict(约束笔=mode,定位=location,半径=radius,幅度=amount,锚点mm=p[k].round(8).tolist(),**options)
    if type(location) is int:pen["拓扑"]=topology(mesh)
    return pen


def resolve(mesh,pen):
    p=mesh["v"]
    ref=np.asarray(vec(pen["锚点mm"],3,1e6,"原锚点"))
    info=mesh["函数网格"]
    loc=pen["定位"]
    if type(loc) is int:
        check(info["类型"]=="直建" and pen.get("拓扑")==topology(mesh) and 0<=loc<len(p),"点号失效，请按新拓扑重新定位")
        k=loc
    else:
        k=address(info,loc)
        check(snap(mesh,loc)["吸附距离mm"]<=min(1.,pen["半径"]*.15),"UV 落点过远，请加密或重选")
    gap=float(np.linalg.norm(p[k]-ref))
    check(gap<=min(1.,pen["半径"]*.15),"原锚点偏移过大，请复核新表面")
    return k,gap


def reconstruct(p,k,dist,radius,normal,locked):
    """Fit the neighbouring annulus. A quintic transition keeps first and second derivatives at the rim."""
    proof=(dist>=.76*radius)&(dist<1.32*radius)&~locked
    check(proof.sum()>=14,"外环采样不足")
    origin=p[k]
    a=unit(np.cross(normal,np.eye(3)[np.argmin(abs(normal))]))
    frame=np.stack((a,np.cross(normal,a),normal))
    x,y,z=((p-origin)@frame.T/radius).T
    design = quadratic(x, y, dtype=float)
    angles=np.sort(np.arctan2(y[proof],x[proof]))
    check(np.diff(np.r_[angles,angles[0]+2*np.pi]).max()<np.pi*.46,"外环有大缺口，拒绝跨层填补")
    coef,_,rank,sv=np.linalg.lstsq(design[proof],z[proof],rcond=None)
    check(rank==6 and sv[-1]>.001*sv[0] and np.linalg.norm(coef[1:3])<.6,"局部斜率或外环不稳定")
    weight=1-smootherstep((dist/radius-.32)/.68)
    return (weight*radius*(design@coef-z))[:,None]*normal


def compensate(p,q,f,direction):
    # With the boundary fixed this signed swept volume also works on open patches.
    for _ in range(4):
        v,_=volume_change(p,q,f)
        if abs(v)<1.e-8: break
        grad=(volume_change(p,q+direction*.001,f)[0]-v)*1000
        check(abs(grad)>1.e-10,"没有可用的体量补偿区")
        q=q-v/grad*direction
    return q


def apply(mesh,pen):
    keys={"约束笔","定位","半径","幅度","锚点mm","拓扑","保护球","限移","保持轮廓","保持体量","对称","层名"}
    check(set(pen)<=keys and {"约束笔","定位","半径","幅度","锚点mm"}<=set(pen),"约束笔字段错误")
    mode=pen["约束笔"]
    check(mode in MODES,"未知约束笔")
    check(all(type(pen.get(a,False)) is bool for a in ("保持轮廓","保持体量","对称")),"开关必须是布尔值")
    check(type(pen.get("层名",mode)) is str and 0<len(pen.get("层名",mode))<=64,"层名不能为空或超过 64 字")
    radius=number(pen["半径"],.05,48,"半径")
    budget=number(pen.get("限移",1.),.00001,5.,"限移")
    value=pen["幅度"]
    if mode=="抓取": value=np.asarray(vec(value,3,5.,"抓取位移"))
    else: value=number(value,-5. if mode=="推拉" else .001,1. if mode in ("平滑","重塑") else 5.,"幅度")
    k,snap_gap=resolve(mesh,pen)
    p,f=mesh["v"],mesh["f"]
    balls=pen.get("保护球",[])
    locked,_=restrictions(p,f,balls)
    for ball in balls:
        check(np.linalg.norm(p-ball[:3],axis=1).min()<=ball[3],"保护球无材料点，请重新定位")
    edges,_,vn,bad,stats=graph(p,f)
    check(not any(n for key,n in stats.items() if key!="开口边"),"先处理非流形、朝向或退化面")
    protect=locked|bad
    centers=[k]
    flip=np.array([-1.,1.,1.])
    if pen.get("对称"):
        offset=np.linalg.norm(p-p[k]*flip,axis=1)
        opposite=int(offset.argmin())
        check(opposite!=k and offset[opposite]<=min(.45,radius*.1) and vn[opposite]@(vn[k]*flip)>.94,
              "镜像点缺失、朝向不符或位于中线")
        centers.append(opposite)
    q=p.copy()
    dist=np.full(len(p),np.inf)
    patch=radial(p,edges,vn)
    for j,center in enumerate(centers):
        check(not protect[center],"落点受保护或采样不足")
        d=patch(center,1.35*radius if mode=="重塑" else radius)
        check(not ((dist<radius)&(d<radius)).any(),"双侧作用范围重叠，请缩小半径")
        dist=np.minimum(dist,d)
        t=np.minimum(1.,d/radius)
        w=(1-t*t)**3
        active=w>0
        check(active.sum()>=6,"作用区采样不足")
        if mode=="推拉": delta=w[:,None]*vn[center]*value
        elif mode=="抓取": delta=w[:,None]*value*(flip if j else 1)
        elif mode in ("膨胀","收缩"):
            delta=w[:,None]*vn*value*(1 if mode=="膨胀" else -1)
        elif mode=="平滑":
            i,b=edges.T
            mean=np.zeros_like(p)
            np.add.at(mean,i,p[b])
            np.add.at(mean,b,p[i])
            degree=np.bincount(edges.ravel(),minlength=len(p))
            lap=mean/np.maximum(degree,1)[:,None]-p
            delta=vn*(w*value*np.sum(lap*vn,1))[:,None]
        else:
            delta=reconstruct(p,center,d,radius,vn[center],protect)*value
        delta[protect]=0.
        if pen.get('保持体量'):
            compensation=(w*t*t)[:,None]*vn
            compensation[protect]=0.
            delta=compensate(p,p+delta,f,compensation)-p
        q+=delta
    jump=np.linalg.norm(q-p,axis=1)
    check(jump[protect].max(initial=0)==0. and jump[dist>=radius].max(initial=0)<=1e-9,"保护点或作用域外发生移动")
    check(jump.max()>1.e-7,"无有效位移")
    check(jump.max()<=budget+1.e-8,"超出限移")
    if "四边形" in mesh: check_quads(q,mesh["四边形"])
    out=edited(mesh,q)
    check(not out.get("翻面或垂直"),"局部翻面")
    dv,thickness=volume_change(p,q,f)
    outline=silhouette(p,q)
    check(outline<=(TOL if pen.get("保持轮廓") else .6),"超出轮廓保护")
    check(abs(thickness)<=(1e-7 if pen.get("保持体量") else .3),"超出体量保护")
    same=hinges(p,q,f,dist,.73*radius,radius)
    check(same and same.get("邻区",{}).get("最大增角度",0)<=2.,"邻区新增折角")
    out.update(距离="连通局部",约束笔=mode,层名=pen.get("层名",mode),保护点=[],保护落点=[],
        保护点数=int(locked.sum()),保护位移mm=0.,轮廓支持差mm=round(outline,8),体量变化mm3=round(dv,8),
        等效厚度mm=round(thickness,9),同边复核=same,锚点差mm=round(snap_gap,8),
        控点=[dict(点=i,实移mm=(q[i]-p[i]).round(8).tolist(),吸附距离mm=0.) for i in centers])
    return out,q

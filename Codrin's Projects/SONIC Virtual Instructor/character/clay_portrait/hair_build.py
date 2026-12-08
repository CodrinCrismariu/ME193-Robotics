"""Build the calibrated nine-view clay hair in the face sculpt's native metric frame."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from threadpoolctl import threadpool_limits
import trimesh

from character.clay_portrait.hair_guides import OUT
from character.clay_portrait.hair_locks import observed_locks,solid
from character.clay_portrait.hair_surface import CENTER,Scalp,direction,frames,grid,guided_relief,unit,view_normal
from character.stylized.clay_fit import sample


def cap(scalp):
    m=len(scalp.az)
    n=112
    frac=np.linspace(.007,1,n)
    d=direction(scalp.az[None,:],frac[:,None]*scalp.limit[None,:]).reshape(-1,3)
    target=scalp.at(d)
    _,relief=scalp.paint(target,d)
    base=target+d*(-.0030+relief)[:,None]
    triangles=grid(n,m,True)
    # Fix exterior winding, before normals are used by any downstream renderer.
    cross=np.cross(base[triangles[:,1]]-base[triangles[:,0]],base[triangles[:,2]]-base[triangles[:,0]])
    if np.einsum("ij,ij->",cross,d[triangles[:,0]])<0:
        triangles=triangles[:,[0,2,1]]
    norm=np.zeros_like(base);ws=np.zeros(len(base))
    for c in scalp.views:
        xy=c.project(target)
        field=view_normal(c,xy)
        if field is None:continue
        weights=np.maximum(0,d@c.R[2])**10*np.clip((sample(c.signed,xy)+2)/10,0,1)
        norm+=weights[:,None]*field
        ws+=weights
    norm=unit(np.where(ws[:,None]>.002,norm,d))
    fixed=np.zeros(len(d),bool);fixed[:m]=True;fixed[-m:]=True
    base=guided_relief(base,triangles,d,norm,fixed,maxdisplace=.00225)
    scalp.cap_chart=(np.linalg.norm(base-CENTER,axis=1)-np.linalg.norm(target-CENTER,axis=1)).reshape(n,m)
    top=np.mean(base[:m],axis=0)
    edge=base[-m:]-.004*d[-m:]
    pts=np.vstack((base,edge,top))
    k=np.arange(m);kk=(k+1)%m;last=len(base)-m
    skirt=np.vstack((np.column_stack((last+k,last+kk,len(base)+k)),np.column_stack((last+kk,len(base)+kk,len(base)+k))))
    crown=np.column_stack((kk,k,np.full(m,len(pts)-1)))
    triangles=np.vstack((triangles,skirt,crown)).astype("i4")
    # Give both sides of the longitude seam the same positions and normals.
    uv=np.stack(np.meshgrid(np.arange(m)/m,frac),axis=-1).reshape(-1,2)
    uv=np.vstack((uv,np.column_stack((np.arange(m)/m,np.ones(m))),[.5,0]))
    across=np.ptp(uv[triangles,0],axis=1)>.5
    left=np.unique(triangles[across][uv[triangles[across],0]<.5])
    duplicate=np.arange(len(pts));duplicate[left]=len(pts)+np.arange(len(left))
    tri_seam=triangles[across]
    triangles[across]=np.where(uv[tri_seam,0]<.5,duplicate[tri_seam],tri_seam)
    pts=np.vstack((pts,pts[left]))
    uv=np.vstack((uv,uv[left]+[1,0]))
    return "silver_continuous_scalp",pts,triangles,("cap",uv,np.full((len(pts),4),255,"u1"))


def pigment_image(rgb,sigma):
    source=np.asarray(rgb,dtype="f4")
    broad=cv2.GaussianBlur(source,(0,0),sigma)
    reference=np.array([176.,158.,139.],"f4")
    result=reference+.52*(broad-reference)+.97*(source-broad)
    return Image.fromarray(np.rint(result.clip(37,237)).astype("u1"))


def make_materials(scalp):
    material={}
    def add(key,img):
        material[key]=trimesh.visual.material.PBRMaterial(name="Matte silver clay "+key,
            baseColorFactor=[255,255,255,255],baseColorTexture=img,metallicFactor=0.,roughnessFactor=.89,doubleSided=True)
    for c in scalp.views:
        add(c.name,pigment_image(c.albedo,max(2.,c.scale*.0050)))
    h,w=576,1536
    color=np.zeros((h,w,3),"u1")
    for y0 in range(0,h,32):
        rows=np.arange(y0,min(y0+32,h))
        u,v=np.meshgrid((np.arange(w)+.5)/w,(rows+.5)/h)
        a=2*np.pi*u-np.pi
        d=direction(a,v*scalp.hairline(a)).reshape(-1,3)
        xyz=scalp.at(d)
        denom=np.zeros(len(xyz));numer=np.zeros((len(xyz),3))
        for c in scalp.views:
            px=c.project(xyz)
            angle=np.maximum(0,d@c.R[2])
            confidence=np.clip((sample(c.signed,px)+7)/15,.01,1)
            weight=angle**24*confidence
            rgb=sample(c.albedo,px)
            numer+=weight[:,None]*rgb;denom+=weight
        color[rows]=np.rint(numer/np.maximum(1e-11,denom[:,None])).clip(0,255).astype("u1").reshape(len(rows),w,3)
    add("cap",pigment_image(color,8.0))
    return material


def save_glb(parts,file,materials):
    scene=trimesh.Scene()
    for name,xyz,f,(source,uv,modulation) in parts:
        # Trimesh's in-memory texture coordinates use lower-left origins.
        coords=uv.copy();coords[:,1]=1.-coords[:,1]
        visual=trimesh.visual.TextureVisuals(uv=coords,material=materials[source])
        visual.vertex_attributes["color"]=modulation
        mesh=trimesh.Trimesh(xyz,f,visual=visual,process=False)
        if not np.all(np.isfinite(mesh.vertices)):
            raise ValueError("Non-finite coordinates in "+name)
        scene.add_geometry(mesh,node_name=name,geom_name=name)
    blob=trimesh.exchange.gltf.export_glb(scene,include_normals=True)
    temp=file.with_suffix(".partial")
    temp.write_bytes(blob);temp.replace(file)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    out=args.output;out.mkdir(exist_ok=True,parents=True)
    v,f,views=frames()
    scalp=Scalp(v,f,views)
    print("Scalp superior ordinate and fitted angular limits",round(scalp.shell[...,1].max(),5),np.round(scalp.bound[::32],2),flush=True)
    parts=[cap(scalp)]
    selection=observed_locks(scalp)
    source=[]
    for lock in selection:
        item=solid(scalp,lock)
        if item is not None:
            parts.append(item)
            source.append(dict(node=item[0],guide=lock.view.name,type="traced curl" if lock.authored else "SAM silhouette"))
    save_glb(parts,out/"hair.glb",make_materials(scalp))
    allpts=np.vstack([obj[1] for obj in parts])
    report=dict(source="Nine registered clay turnaround illustrations",coordinates="Face sculpt local metres. +X screen right, +Y up, +Z forward",attachment="Rigid instructor_head",
        native_to_robot="stylized.sculpt.robot: (z+.025,x,y+.145)",vertex_color="glTF normalized UNSIGNED_BYTE linear RGBA; white on the pigmented exterior, darker beneath the free tips",
        pigmentation="Embedded sRGB PBR base-color maps preserve the original illustration's directional grain. Lower-frequency lighting is reduced so the new surface can be relit.",
        material=dict(roughness=.89,metallic=0),visible_forms=source,observed_forms=len(source),vertices=sum(len(q[1]) for q in parts),
        triangles=sum(len(q[2]) for q in parts),bounds_m=[allpts.min(0).tolist(),allpts.max(0).tolist()],
        bare_crown_y_m=float(v[:,1].max()),hair_crown_y_m=float(allpts[:,1].max()),crown_offset_mm=round((allpts[:,1].max()-v[:,1].max())*1000,2),
        normal_sources=[c.name for c in views if c.shading_normals is not None],sha256=hashlib.sha256((out/"hair.glb").read_bytes()).hexdigest())
    (out/"hair.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(len(source),"source-shaped locks;",report["vertices"],"vertices,",report["triangles"],"triangles; crown lift",report["crown_offset_mm"],"mm",flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        main()

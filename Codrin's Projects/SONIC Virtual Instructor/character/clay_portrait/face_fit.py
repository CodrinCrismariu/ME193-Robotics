"""Fit a smooth FLAME face to overlapping image observations and the profile outlines."""
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from character.stylized.clay_fit import View, fit_cameras, sample
from character.stylized.clay_surface import raster, split
from character.stylized.clay_views import CANDIDATE
from character.stylized.sculpt import ROOT, open_flame_basis, load_uv, smooth
from da3_head.texture_bake import PROFILE_PIXELS

OUT = ROOT / "assets/likeness/private/clay-portrait/face"
ANCHORS = ROOT / "assets/likeness/private/da3-head/base/fixed-uv/final/surface-registration.npz"
UPPER_LIP = [78,80,81,82,13,312,311,310,308]
LOWER_LIP = [78,88,178,87,14,317,402,318,308]
UPPER = {"right":[33,246,161,160,159,158,157,173,133], "left":[263,466,388,387,386,385,384,398,362]}
LOWER = {"right":[33,7,163,144,145,153,154,155,133], "left":[263,249,390,373,374,380,381,382,362]}
BROWS = {"right":([70,63,105,66,107],[46,53,52,65,55]),"left":([300,293,334,296,336],[276,283,282,295,285])}


def base_fit():
    OUT.mkdir(parents=True,exist_ok=True)
    file=OUT/"fit-camera-prior.npz"
    if not file.exists():
        v,f,lm,eyes,views,_=fit_cameras()
        np.savez_compressed(file,v=v,faces=f,ids=np.array(list(lm)),landmarks=np.stack(list(lm.values())),
            eye0=eyes[0],eye1=eyes[1],names=[c.name for c in views],R=np.stack([c.R for c in views]),
            scale=np.array([c.scale for c in views]),shift=np.stack([c.shift for c in views]))
    data=np.load(file)
    angles=[0,-44,-87,180,45,88,144,0,180]
    views=[]
    for i,name in enumerate(data["names"]):
        q=np.load(CANDIDATE/"views"/(str(name)+".npz"))
        views.append(View(str(name),q["rgb"],q["labels"],q["points"],angles[i],data["R"][i],data["scale"][i],data["shift"][i]))
    return data,views


def rowmesh(v,f,c):
    xy=c.project(v).astype("f4");depth=(v@c.R[2]).astype("f4");h,w=c.rgb.shape[:2]
    return raster(xy,f.astype("i4"),depth,w,h)


def associated(v,f,view,pixels):
    face,bar,_=rowmesh(v,f,view)
    inside=face>=0;near=ndi.distance_transform_edt(~inside,return_distances=False,return_indices=True)
    imh,imw=face.shape;xy=np.asarray(pixels).round().astype(int)
    y,x=near[:,xy[:,1].clip(0,imh-1),xy[:,0].clip(0,imw-1)]
    return f[face[y,x]],bar[y,x]


def coords(v,tri,bary):
    return np.einsum("ij,ijk->ik",bary,v[tri])


def graph(f,n):
    pairs=np.unique(np.sort(np.concatenate((f[:,[0,1]],f[:,[0,2]],f[:,[1,2]])),axis=1),axis=0)
    pairs=np.concatenate((pairs,pairs[:,::-1]));count=np.bincount(pairs[:,0],minlength=n).clip(1)
    return eye(n,format="csr")-coo_matrix((1/count[pairs[:,0]],pairs.T),shape=(n,n)).tocsr()


def profile_fit(v,cameras):
    x,y,z=v.T
    mask=np.exp(-(x/.0095)**2)*smooth(.026,.052,z)*smooth(-.099,-.079,y)*(1-smooth(.039,.060,y))
    shifts=[]
    for c in cameras:
        if c.name not in PROFILE_PIXELS:continue
        uv=c.project(v);fg=c.labels>0;yy=np.arange(fg.shape[0]);left=c.angle<0
        xx=np.argmax(fg,axis=1) if left else fg.shape[1]-1-np.argmax(fg[:,::-1],axis=1)
        border=np.interp(uv[:,1],yy[fg.any(axis=1)],xx[fg.any(axis=1)])
        shifts.append((border-uv[:,0])/(c.R[0,2]*c.scale))
    return mask*.74*np.clip(np.mean(shifts,axis=0),-.007,.007)


def contour_refine(v,f,cams):
    """Recover the mouth's true setback from two nose-aligned profiles and taper the observed neck."""
    values=[];heights=[]
    for cam in (c for c in cams if c.name in PROFILE_PIXELS):
        fi,bar,_=rowmesh(v,f,cam);shape=fi>=0;mask=cam.labels>0
        for row in range(260,512):
            actual=np.flatnonzero(shape[row]);reference=np.flatnonzero(mask[row])
            if not len(actual) or not len(reference):continue
            px=actual[0] if cam.angle<0 else actual[-1];tx=reference[0] if cam.angle<0 else reference[-1]
            pt=bar[row,px]@v[f[fi[row,px]]]
            if abs(pt[0])>.022 or pt[2]<.018:continue
            heights.append(pt[1]);values.append((tx-px)/(cam.R[0,2]*cam.scale))
    h=np.array(heights);errs=np.asarray(values)
    bins=np.linspace(-.093,.041,59);dd=[]
    for j in bins:
        use=abs(h-j)<.0035
        dd.append(np.median(errs[use]) if use.any() else np.nan)
    dd=np.asarray(dd);ok=np.isfinite(dd);dd=np.interp(bins,bins[ok],dd[ok])
    dd=ndi.gaussian_filter1d(np.clip(dd,-.014,.008),1.2)
    x,y,z=v.T
    # All central lip and tongue attachment points share the same depth translation.
    mask=(1-smooth(.022,.064,abs(x)))*smooth(-.034,.028,z)*smooth(-.104,-.088,y)*(1-smooth(.006,.027,y))
    out=v.copy();out[:,2]+=np.interp(y,bins,dd)*mask*.93
    front=cams[0];fi,_,_=rowmesh(out,f,front);sh=fi>=0;src=front.labels>0
    rows=np.arange(394,540)
    source_edges=np.stack([src[rows].argmax(1),src.shape[1]-1-src[rows,::-1].argmax(1)],axis=1)
    generated=np.stack([sh[rows].argmax(1),sh.shape[1]-1-sh[rows,::-1].argmax(1)],axis=1)
    delta=ndi.gaussian_filter1d(np.clip(source_edges-generated,-44,44).astype(float),6,axis=0)
    yy=front.project(out)[:,1]
    dx=np.where(x<0,np.interp(yy,rows,delta[:,0]),np.interp(yy,rows,delta[:,1]))
    amp=smooth(390,421,yy)*smooth(.016,.050,abs(x))*.91
    out[:,0]+=amp*dx/(front.scale*front.R[0,0])
    return out


def first_shape():
    d,cams=base_fit();v=d["v"][:3931].copy()
    fs=d["faces"];mask=(fs<3931).all(1);f=fs[mask]
    q=open_flame_basis();front=cams[0]
    tri,bary=associated(v,f,front,front.points[:,:2])
    ids=q["landmark_indices"];tri[ids]=q["faces"][q["lmk_face_idx"]];bary[ids]=q["lmk_b_coords"]
    source=coords(v,tri,bary);desired=source.copy()
    errors=[]
    for i,p in enumerate(source):
        A=[np.eye(3)*.90];b=[p*.90]
        for c in cams:
            if c.name in {"clay-reverse-0","clay-reverse-1","clay-right-1"}:
                weight=1.65 if c is front else .85
                target=c.points[i,:2]
            elif c.name in PROFILE_PIXELS and i in PROFILE_PIXELS[c.name]:
                weight=.70;target=np.asarray(PROFILE_PIXELS[c.name][i])
            else:continue
            err=np.linalg.norm(c.project(p[None])[0]-target)
            w=weight*min(1.,(12/max(.1,err))**.5)
            A.append(c.R[:2]*w);b.append((target-c.shift)/[c.scale,-c.scale]*w)
        result=np.linalg.lstsq(np.vstack(A),np.concatenate(b),rcond=None)[0]-p
        desired[i]=p+result*min(1,.009/max(1e-6,np.linalg.norm(result)))
    matrix=coo_matrix((bary.ravel(),(np.repeat(np.arange(len(bary)),3),tri.ravel())),shape=(len(tri),len(v))).tocsr()
    x,y,z=v.T
    pin=(1-smooth(-.040,.025,z))*.16 + smooth(.063,.093,y)*.40 + smooth(.070,.098,-y)*.52
    L=graph(f,len(v));reg=6.4*(L.T@L)+diags(.012+pin)
    sol=np.column_stack([spsolve(matrix.T@matrix+reg,matrix.T@(desired-source)[:,k]) for k in range(3)])
    shape=v+sol
    # The smooth observed-depth residual supplies large cheek, jaw and mid-face mass.
    if ANCHORS.is_file():
        a=np.load(ANCHORS);dl=a["mp_landmarks_gltf"][ids];target=coords(shape,tri,bary)[ids]
        am=dl.mean(0);bm=target.mean(0)
        u,sv,vh=np.linalg.svd((dl-am).T@(target-bm));rot=u@vh;sc=sv.sum()/((dl-am)**2).sum()
        guide=(a["vertices_gltf"]-am)@rot*sc+bm
        dt,nn=cKDTree(guide).query(shape,k=10)
        nb=guide[nn].mean(axis=1);normal=trimesh.Trimesh(shape,f,process=False).vertex_normals
        residual=np.einsum("ij,ij->i",nb-shape,normal)
        zone=smooth(-.031,.019,z)*smooth(-.095,-.065,y)*(1-smooth(.052,.078,y))
        exclude=np.exp(-((abs(x)-.032)/.020)**6-((y-.022)/.013)**4)+np.exp(-(x/.030)**6-((y+.045)/.012)**4)
        rhs=.46*zone*(1-.93*np.clip(exclude,0,1))*np.clip(residual,-.0048,.0048)
        broad=spsolve(eye(len(v))+13*(L.T@L),rhs);shape+=normal*broad[:,None]
    shape[:,2]+=profile_fit(shape,cams)
    vfinal=shape.copy()
    # A narrower low collar lets the full head retain a freely poseable neck on the G1.
    neck=smooth(.100,.176,-shape[:,1])
    vfinal[:,0]*=1-.53*neck;vfinal[:,2]=shape[:,2]*(1-.25*neck)+neck*.016
    uv,corner=load_uv(fs)
    return vfinal,f,uv,corner[mask],tri,bary,cams


# Curves are traced in the primary design portrait. Positive and negative offsets soften
# into neighboring 3D tissue. All relief shares the anatomical surface.
CREASES=[
    ([(137,291),(146,296),(159,298)],-0.48,1.7),
    ([(152,298),(162,311),(176,317),(195,311),(207,303)],-0.80,2.7),
    ([(158,293),(169,301),(185,306),(198,301),(208,296)],1.22,5.4),
    ([(155,295),(168,305),(186,309),(201,302)],-0.52,1.85),
    ([(280,299),(295,308),(311,312),(324,305),(333,297)],1.15,5.6),
    ([(281,301),(293,312),(311,320),(323,317),(332,307)],-0.83,2.6),
    ([(277,296),(291,301),(306,306),(320,304)],-0.48,1.75),
    ([(331,296),(344,300),(356,295)],-0.46,1.8),
    ([(196,263),(183,259),(167,262),(156,271)],-0.65,2.4),
    ([(289,268),(298,263),(312,263),(325,270)],-0.60,2.3),
    ([(218,348),(205,360),(193,376),(181,397),(178,413),(181,430)],-1.0,3.2),
    ([(211,351),(198,365),(187,380),(177,404)],0.87,5.9),
    ([(276,348),(287,360),(300,377),(310,395),(313,410),(313,424)],-1.0,3.0),
    ([(282,350),(294,363),(304,379),(316,405)],0.80,5.5),
    ([(222,231),(217,219),(214,215)],-0.42,2.1),
    ([(251,238),(249,225),(250,210)],-0.45,2.6),
    ([(258,236),(263,224),(270,218)],-0.35,1.8),
    ([(136,209),(157,201),(178,201),(196,208),(202,218)],-0.41,1.9),
    ([(138,193),(160,184),(187,183),(209,188),(220,192)],-0.36,1.7),
    ([(266,210),(286,204),(307,202),(325,203),(336,209)],-0.38,2.0),
    ([(270,193),(293,188),(315,185),(331,188)],-0.34,1.8),
    ([(199,447),(220,453),(241,455),(261,452),(284,446)],-0.36,4.2),
]


def facial_relief(vertices,faces,front):
    from scipy.interpolate import splprep,splev
    field=np.zeros(front.labels.shape,"f4")
    for points,amplitude,width in CREASES:
        p=np.asarray(points,dtype=float)
        spl,_=splprep(p.T,s=1.1,k=min(3,len(p)-1));t=np.linspace(0,1,100)
        x,y=splev(t,spl);layer=np.zeros_like(field)
        for a,b,e in zip(x,y,np.sin(np.pi*t)**.52):
            cv2.circle(layer,(round(a),round(b)),1,float(e),-1)
        layer=cv2.GaussianBlur(layer,(0,0),width)
        field+=amplitude*layer/max(1e-6,layer.max())
    xy=front.project(vertices);normal=trimesh.Trimesh(vertices,faces,process=False).vertex_normals
    orientation=smooth(-.05,.55,normal@front.R[2])*smooth(-.004,.031,vertices[:,2])
    offset=sample(field,xy)*.001*orientation
    return vertices+normal*offset[:,None]


def nasal_wings(vertices,faces,cam):
    """Shape the two observed frontal vestibules and the rounded columella in the same real skin."""
    v=vertices.copy();xy=cam.project(v);x,y=xy.T
    field=np.zeros(len(v));down=np.zeros(len(v))
    for cx,cy,side in ((225.0,357.4,-1.),(264.0,357.9,1.)):
        xx=x-cx;yy=y-cy
        # The opening lies below a soft alar arch. The outer wing projects past both corners.
        cavity=np.exp(-(xx/5.3)**2-((yy-side*.15*xx)/3.2)**2)
        arch=np.exp(-(xx/7.8)**4-((yy+4.0+.028*xx**2)/2.8)**2)
        wing=np.exp(-((xx-side*7.4)/5.7)**2-((yy-.1)/6.8)**2)
        field+=-.0036*cavity+.00098*arch+.00165*wing
        down+=.00118*wing-.0010*cavity
    bulb=np.exp(-((x-244.)/9.6)**2-((y-359.4)/6.9)**2)
    field+=.0019*bulb;down+=.0017*bulb
    active=(abs(x-244)<42)&(abs(y-357)<25)&(v[:,2]>.045)
    v[active]+=field[active,None]*cam.R[2]-down[active,None]*cam.R[1]
    return v


def build():
    v,f,uv,fu,tri,bar,cams=first_shape()
    v=contour_refine(v,f,cams)
    low=v.copy();low_faces=f.copy()
    mp0=coords(v,tri,bar)
    T=eye(len(v),format="csr")
    for n in range(2):
        f,A=split(f,T.shape[0],True);fu,B=split(fu,len(uv),False);T=A@T;uv=B@uv
    v=nasal_wings(facial_relief(T@v,f,cams[0]),f,cams[0])
    from character.clay_portrait.relief import integrate, observed_normals
    protected_ids=sorted(set(UPPER_LIP+LOWER_LIP+sum(UPPER.values(),[])+sum(LOWER.values(),[])))
    protected=mp0[protected_ids]
    v,normal_report=integrate(v,f,cams,protected)
    (OUT/"normal-fit.json").write_text(json.dumps(normal_report,indent=2)+"\n",encoding="utf-8")
    source_normal=np.array(trimesh.Trimesh(v,f,process=False).vertex_normals)
    target,support,_=observed_normals(v,f,source_normal,cams,OUT.parent/"normals")
    protected_dist=cKDTree(protected).query(v)[0]
    trust=.55*smooth(.0012,.0042,protected_dist)*support*smooth(-.027,.009,v[:,2])
    corrected_normal=source_normal*(1-trust[:,None])+target*trust[:,None]
    corrected_normal/=np.maximum(1e-8,np.linalg.norm(corrected_normal,axis=1,keepdims=True))
    # Project non-donor surface measurements onto this final fine topology for custom rig elements.
    fine_tri,bary=associated(v,f,cams[0],cams[0].project(mp0))
    final=coords(v,fine_tri,bary)
    for ids in (UPPER_LIP,LOWER_LIP,*UPPER.values(),*LOWER.values()):
        final[ids]=mp0[ids]
    np.savez_compressed(OUT/"fitted-surface.npz",vertices=v,faces=f,uv=uv,uv_faces=fu,base_vertices=low,
        base_faces=low_faces,landmarks=final,normal_source=source_normal,normal_detail=corrected_normal,mp_triangles=fine_tri,mp_barycentric=bary,low_mp_triangles=tri,low_mp_barycentric=bar)
    result={"axes":"x across, +Y up, +Z forward, metres","bounds":np.array([v.min(0),v.max(0)]).tolist(),
        "registration_inputs":[c.name for c in cams if not c.name.startswith("clay-crown")],
        "primary_screen_anchor_rmse_px":float(np.sqrt(np.mean((cams[0].project(final)-cams[0].points[:,:2])**2))),
        "front":cams[0].R.tolist(),"chin":final[152].tolist(),"nose_tip":final[4].tolist(),"eye_rims":
           {k:final[q].tolist() for k,q in UPPER.items()},"vertices":len(v),"triangles":len(f)}
    (OUT/"fit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result["bounds"],result["chin"],result["nose_tip"],len(f),flush=True)


if __name__=="__main__":
    with threadpool_limits(2):build()


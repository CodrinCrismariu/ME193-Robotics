"""Build the stylized silver-haired instructor from fitted, multi-view identity landmarks."""
import json
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from character.stylized.sculpt import OUT, load_face, load_uv, morph, robot, smooth
from character.stylized.geometry import Pieces, ellipsoid, grid, tube, unit
from character.stylized.hair import make_hair
from character.stylized.paint import skin as paint_skin


def sph_cap(centre,radii,alpha,outer,offset=0.0, rings=7,cols=64,inner=.0001,phase=None):
    a=np.linspace(0,2*np.pi,cols,endpoint=False)
    if phase is not None:
        a=np.linspace(phase[0],phase[1],cols);wrap=False
    else:
        wrap=True
    p=np.linspace(inner,outer,rings)[:,None]
    z=unit(alpha);x=unit(np.cross([0.,1.,0.],z));y=unit(np.cross(z,x))
    d=z[None,None]*np.cos(p)[:,:,None]+(x*np.cos(a)[:,None]+y*np.sin(a)[:,None])[None]*np.sin(p)[:,:,None]
    return centre+(radii+offset)*d.reshape(-1,3),grid(rings,cols,wrap)


def make_eyes(parts,verts,tri,eyes,lm,anchors):
    for ids in eyes:
        c=verts[ids].mean(0);r=(verts[ids].max(0)-verts[ids].min(0))*.5
        left=c[0]>0;side="left" if left else "right"
        anchors["eye_"+side]=robot(morph(c[None]))[0]
        for label in ("upper_","lower_"):
            anchors[label+side]=anchors["eye_"+side].copy()
        idx=np.full(len(verts),-1);idx[ids]=np.arange(len(ids));f=idx[tri];f=f[(f>=0).all(1)]
        parts.add("porcelain_eye_"+side,[.935,.897,.817,1],verts[ids],f,bone="eye_"+side,shine=.55,gloss=.66)
        d=unit([.025 if left else .054,-.015,1.])
        for name,color,start,end,off in (
            ("iris_rim",[.115,.166,.150,1],0,.573,.00018),
            ("iris_moss",[.346,.420,.397,1],0,.511,.00030),
            ("iris_gold",[.441,.411,.311,1],0,.325,.00039),
            ("pupil",[.043,.055,.048,1],0,.272,.00053)):
            sv,sf=sph_cap(c,r,d,end,off,inner=max(.0001,start))
            parts.add(name+"_"+side,color,sv,sf,bone="eye_"+side,shine=.33,gloss=.52)
        for i in range(24):
            a=i*np.pi/12
            sv,sf=sph_cap(c,r,d,.493,.00042,inner=.316+.063*np.sin(i*2.1),rings=4,cols=4,phase=(a,a+.028))
            parts.add("iris_threads_"+side,[.53,.529,.342,1],sv,sf,bone="eye_"+side,shine=.22)
        highlight=unit(d+[-.17,.18,0]);c0=c+(r+.00058)*highlight
        sv,sf=ellipsoid(c0,[.00146,.00165,.00071],10,15)
        parts.add("wet_glint_"+side,[.995,.976,.913,1],sv,sf,bone="eye_"+side,shine=.68,gloss=.72)
        if left:
            upper=[362,398,384,385,386,387,388,466,263];lower=[362,382,381,380,374,373,390,249,263]
            brow=[285,295,282,283,276,300]
        else:
            upper=[133,173,157,158,159,160,161,246,33];lower=[133,155,154,153,145,144,163,7,33]
            brow=[55,65,52,53,46,70]
        for label,arr,radius,col in (("upper",upper,.00056,[.335,.222,.184,1]),("lower",lower,.00041,[.780,.566,.469,1])):
            points=np.array([lm[i] for i in arr if i in lm])
            points=points[np.argsort(abs(points[:,0]))];points[:,2]+=.00060
            sv,sf=tube(points,[.00013,radius*.79,radius,radius*.95,.00012],flat=.76,steps=42)
            parts.add(label+"_lid_rim_"+side,col,sv,sf,bone=label+"_"+side,shine=.11)
        p=np.array([lm[i] for i in brow]);p=p[np.argsort(abs(p[:,0]))]
        anchors["brow_"+side]=robot(morph(p.mean(0)[None]))[0]
        anchors["corner_"+side]=robot(morph(lm[291 if left else 61][None]))[0]
        p[:,2]+=.0017
        p[:,1] = .68*p[:,1]+.32*p[:,1].mean()+(.0008 if left else -.0005)
        # The inner eyebrow has more mass, tapering above the outer corner.
        sv,sf=tube(p,[.0019,.0040,.0038,.0028,.00032],flat=.76,steps=46,sides=12)
        parts.add("ash_brow_"+side,[.471,.419,.353,1],sv,sf,bone="brow_"+side,shine=.08)
        for j in range(2):
            q=p.copy();q[:,1]+=(j-.2)*.0011;q[:,2]+=.00145
            sv,sf=tube(q,[.00015,.00063,.00044,.0001],flat=.62)
            parts.add("brow_filaments_"+side,[.591,.540,.471,1],sv,sf,bone="brow_"+side)


def lips_depth(x,lm):
    pts=np.array([lm[i] for i in (78,80,81,82,13,312,311,310,308) if i in lm])
    pts=pts[np.argsort(pts[:,0])]
    return np.interp(x,pts[:,0],pts[:,2]),np.interp(x,pts[:,0],pts[:,1])


def make_mouth(parts,lm):
    corners=(lm[78][0],lm[308][0])
    x=np.linspace(corners[0],corners[1],54)
    h=np.linspace(-1,1,17)
    d,centre=lips_depth(x,lm)
    u=np.linspace(-1,1,len(x));rim=(1-u*u)**.60
    xx,hh=np.meshgrid(x,h)
    front=d-.0045-.0027*(1-hh**2)
    y=centre[None]+(.0075*hh-.006)*rim
    slab=np.stack([xx,y,front],axis=-1).reshape(-1,3)
    parts.add("avatar_mouth",[.220,.080,.073,1],slab,grid(len(h),len(x)),shine=.03,gloss=.04)
    # A gently curved row of small, individual ivory incisors physically behind the lips.
    positions=np.linspace(-.0189,.0201,7)
    for i,x0 in enumerate(positions):
        z,y=lips_depth(x0,lm)
        w=.00305 if i in (2,3,4) else .00260
        centre=np.array([x0,y+.00165,z-.00380])
        sv,sf=ellipsoid(centre,[w,.00326,.00152],12,18,exponent=.56)
        parts.add("upper_ivory_teeth",[.884,.815,.674,1],sv,sf,shine=.20,gloss=.39)


def preserve_bind(path, verts, uv, f, bones):
    with path.open("wb") as out:
        out.write(struct.pack("<4i",len(verts),len(uv),len(f),len(bones)))
        for a,ty in ((verts,"<f4"),(uv,"<f4"),(f,"<i4")):out.write(np.asarray(a,ty).tobytes())
        for name,pivot,weights in bones:
            ids=np.flatnonzero(weights>1e-7)
            out.write(struct.pack("<40s7fi",name.encode("ascii"),*pivot,1,0,0,0,len(ids)))
            out.write(np.asarray(ids,"<i4").tobytes());out.write(np.asarray(weights[ids],"<f4").tobytes())


def build_face(v,tri,body,eyes,lm,anchors):
    uv,fuv=load_uv(tri)
    f=tri[body];fu=fuv[body]
    paint_skin(OUT/"clay.png",v,f,uv,fu,lm)
    # Split UV seams, retaining exact positions and skin weights for each copy.
    pairs,raw=np.unique(np.stack((f,fu),axis=-1).reshape(-1,2),axis=0,return_inverse=True)
    ff=raw.reshape(-1,3);a=v[pairs[:,0]]
    uvs=uv[pairs[:,1]].copy();uvs[:,1]=1-uvs[:,1]
    x,h,z=a.T
    # This root/jaw bind has a fast transition between the actual upper and lower lips.
    # At the cheeks, the wider transition area preserves volume during pronunciation.
    depth,mid=lips_depth(x,lm)
    mid=(mid+np.interp(x,[lm[78][0],lm[13][0],lm[308][0]],[lm[78][1],lm[14][1],lm[308][1]]))*.5
    central=1-smooth(.018,.043,abs(x))
    feather=.0115*(1-central)+.00052*central
    j=(1-smooth(-feather,feather,h-mid))*smooth(-.047,.028,z)*(1-smooth(.038,.071,abs(x)))*smooth(-.142,-.092,h)
    # Upper/lower rim skin is attached to independent closing-lid hinges.
    bones=[("instructor_jaw",anchors["jaw"],j)]
    used=j.copy()
    for eye in eyes:
        c=v[eye].mean(0);left=c[0]>0;side="left" if left else "right"
        center_lm=[lm[i] for i in ((362,263,374,386) if left else (133,33,145,159))]
        inner,outer,low,high=center_lm
        ox=np.array([inner[0],outer[0]])
        order=np.argsort(ox)
        height=np.interp(x,ox[order],np.array([inner[1],outer[1]])[order])
        # Eyelid rims remain firmly attached while the neighboring brow and cheek stay in place.
        lateral=np.exp(-((x-c[0])/.0183)**6)
        front=smooth(c[2]-.003,c[2]+.006,z)
        for label,level,width in (("upper",high[1],.0074),("lower",low[1],.0062)):
            portion=smooth(-.0004,.0008,h-height) if label=="upper" else 1-smooth(-.0004,.0008,h-height)
            w=portion*lateral*front*np.exp(-((h-level)/width)**2)
            w=np.minimum(w,1-used)
            bones.append(("sculpt_"+label+"_"+side,anchors[label+"_"+side],w))
            used+=w
    for side,sgn in (("left",1),("right",-1)):
        t=lm[291 if side=="left" else 61]
        for name,mask in (("brow",np.exp(-((x-sgn*.035)/.024)**4-((h-.040)/.011)**2)),
                          ("corner",np.exp(-((x-t[0])/.010)**2-((h-t[1])/.009)**2))):
            key=name+"_"+side
            w=np.minimum(1-used,mask*smooth(.012,.039,z))
            bones.append(("sculpt_"+key,anchors[key],w))
            used+=w
    torso=(1-smooth(-.134,-.066,h))*(1-used)
    bones.append(("torso_link",np.array([-.007,0,-.289]),torso))
    bones.insert(0,("instructor_head",np.zeros(3),np.clip(1-used-torso,0,1)))
    preserve_bind(OUT/"character-face.skn",robot(morph(a)),uvs,ff,bones)
    return dict(face_vertices=len(a),face_triangles=len(ff),skin_bones=[i[0] for i in bones])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/"identity.npz"
    if cache.exists():
        d=np.load(cache);v,tri,body=d["vertices"],d["tri"],d["body"]
        eyes=[d["eye0"],d["eye1"]];lm=dict(zip(d["ids"],d["points"]))
    else:
        v,tri,body,eyes,lm=load_face()
        np.savez_compressed(cache,vertices=v,tri=tri,body=body,eye0=eyes[0],eye1=eyes[1],
                            ids=np.array(list(lm)),points=np.array(list(lm.values())))
    from character.stylized.sculpt import loop_components
    comp=loop_components(tri,len(v))
    body=comp[tri[:,0]]==np.bincount(comp).argmax()
    parts=Pieces();anchors={"jaw":np.array([-.006,0,.125])}
    make_eyes(parts,v,tri,eyes,lm,anchors)
    from character.stylized.folds import face_details
    face_details(parts,v,tri[body],lm)
    make_mouth(parts,lm)
    make_hair(parts,v,tri[body])
    summary=build_face(v,tri,body,eyes,lm,anchors)
    summary.update(parts=parts.save(),anchors={k:p.tolist() for k,p in anchors.items()})
    (OUT/"character.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("Built",summary["face_vertices"],"face vertices and",len(summary["parts"]),"modeled parts.",flush=True)


if __name__=="__main__":
    main()

"""Fit the CC0 Namuhekam polo to the animated G1 and retain the artist's UVs and fold maps."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import requests
from scipy import ndimage
from scipy.spatial import cKDTree,Delaunay
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import trimesh

from character.instructor_clothing import ROOT, ASSETS, OUTPUT, BODY_AXES, Bind, fit_proxy, read_obj, numbers
from character.apparel_texture import HEIGHT,PIXEL_Y,SCALE,sources,pulls

OUT=ROOT/"assets/likeness/private/clay-portrait/wardrobe"
PACK=ASSETS/"namuhekam-polo"
URL="https://files.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip"
SHA="a5a723b0e84a109bb190fcfeac7f1de4138d875da3e30fe5b3340eac9f38bcd3"


def fetch():
    stamp=PACK/"source.json"
    if stamp.is_file():
        manifest=json.loads(stamp.read_text())
        if manifest["archive_sha256"]==SHA and all((PACK/x["name"]).is_file() and
                hashlib.sha256((PACK/x["name"]).read_bytes()).hexdigest()==x["sha256"] for x in manifest["files"]):
            return
    content=requests.get(URL,timeout=(15,90)).content
    if hashlib.sha256(content).hexdigest()!=SHA:raise ValueError("Unexpected MakeHuman garment pack.")
    PACK.mkdir(parents=True,exist_ok=True)
    files=[]
    with ZipFile(BytesIO(content)) as src:
        for entry in src.namelist():
            if "/namuhekam_male_polo_shirt/" in entry and not entry.endswith("/"):
                f=PACK/Path(entry).name
                f.write_bytes(src.read(entry))
                files.append(dict(name=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    stamp.write_text(json.dumps(dict(url=URL,archive_sha256=SHA,files=files),indent=2),encoding="utf8")


def make_cage(binder):
    orig,uv,faces=read_obj(PACK/"Polo_t-shirt.obj")
    proxy=fit_proxy("namuhekam-polo/namuhekam_male_polo_shirt",binder.human,orig)
    ids=np.flatnonzero(binder.weights.sum(1)>.25)
    dist,nearest=cKDTree(binder.human[ids]).query(proxy,k=12)
    blend=1/(dist+.022)**2.4
    base=(binder.weights[ids[nearest]]*blend[:,:,None]).sum(1)/blend.sum(1,keepdims=True)
    # Weight continuity through a shoulder makes the knit follow the arm without a hard hinge.
    edges=np.unique(np.sort(np.concatenate((faces[:,[0,1],0],faces[:,[1,2],0],faces[:,[2,0],0])),axis=1),axis=0)
    e=np.concatenate((edges,edges[:,::-1]))
    graph=coo_matrix((np.ones(len(e)),e.T),shape=(len(orig),len(orig))).tocsr()
    denom=np.maximum(1,np.asarray(graph.sum(1)).ravel())
    for _ in range(2):
        base=.72*base+.28*(graph@base)/denom[:,None]
    base[base<.0005]=0
    base/=np.maximum(base.sum(1,keepdims=True),1e-12)
    pos=proxy@BODY_AXES.T
    rest=sum((pos@a.T+b)*base[:,i,None] for i,(a,b) in enumerate(binder.transforms))
    from character.clay_portrait.neckline import tailor
    rest=tailor(rest)
    groups=connected_components(graph,directed=False)[1]
    sizes=np.bincount(groups)
    buttons=[np.where(groups==i)[0] for i in np.unique(groups) if 4<=sizes[i]<=12]
    keep=sizes[groups]>12
    poly=[];coords=[]
    for line in (PACK/"Polo_t-shirt.obj").read_text().splitlines():
        if line.startswith("f "):
            ix=np.array([list(map(int,c.split("/")[:2])) for c in line.split()[1:]])-1
            if keep[ix[0,0]]:
                poly.append(ix[:,0]);coords.append(uv[ix[:,1]])
    unique=np.flatnonzero(keep)
    inverse=np.full(len(orig),-1);inverse[unique]=np.arange(len(unique))
    np.savez(OUT/"polo-cage.npz",vertices=rest[unique],weights=base[unique],
             bone_names=np.array(binder.names),corners=inverse[np.concatenate(poly)],sizes=[len(x) for x in poly],corner_uv=np.concatenate(coords))
    return [(rest[i].mean(0),base[i].mean(0)) for i in buttons]


def write_skin(root,name,xyz,uv,faces,weights,binder,material):
    skin=ET.SubElement(root,"skin",name=name,group="1",material=material,
           vertex=numbers(xyz),face=" ".join(map(str,faces.ravel())),texcoord=numbers(uv))
    weights=weights.copy();weights[weights<.0004]=0
    weights/=weights.sum(1,keepdims=True)
    for i,bone in enumerate(binder.names):
        ids=np.flatnonzero(weights[:,i]>.000001)
        if len(ids):
            b=binder.robot.body(bone).id
            ET.SubElement(skin,"bone",body=bone,bindpos=numbers(binder.rest.xpos[b]),
                bindquat=numbers(binder.rest.xquat[b]),vertid=" ".join(map(str,ids)),vertweight=numbers(weights[ids,i]))
    return skin


def cloth_surface(data):
    v,f,w=data["vertices"],data["faces"],data["weights"]
    normals=np.asarray(trimesh.Trimesh(v,f,process=False).vertex_normals)
    x,y,z=v.T
    cloth,_,_=sources(ASSETS/"polo-reference.png")
    displacement=np.zeros(len(v))
    for i,im in enumerate(cloth):
        g=cv2.cvtColor(im.astype("u1"),cv2.COLOR_RGB2GRAY).astype("f4")
        band=cv2.GaussianBlur(g,(0,0),4)-cv2.GaussianBlur(g,(0,0),22)
        px=444+(1 if i==0 else -1)*y*np.interp(z,HEIGHT,SCALE)
        py=np.interp(z,HEIGHT,PIXEL_Y)
        patch=pulls(band,px,py)
        orientation=np.maximum((1 if i==0 else -1)*normals[:,0],0)**2
        blend=np.clip((1.075-z)/.045,0,1)*np.clip((z-.68)/.04,0,1)
        displacement+=np.clip(patch*.00015,-.0023,.0023)*orientation*blend
    v=v+normals*displacement[:,None]
    uv=data["uv"].copy()
    uv[:,:,1]=1-uv[:,:,1]
    unique,inv=np.unique(np.column_stack((f.ravel(),np.rint(uv.reshape(-1,2)*1e7).astype("i8"))),
                         axis=0,return_inverse=True)
    indices=unique[:,0].astype("i4")
    return v[indices],unique[:,1:]/1e7,inv.reshape(-1,3).astype("i4"),w[indices]


def button_disk():
    angles=lambda n: np.stack((np.cos(np.arange(n)*2*np.pi/n),np.sin(np.arange(n)*2*np.pi/n)),axis=1)
    centers=np.array([[-.30,-.30],[-.30,.30],[.30,-.30],[.30,.30]])
    rings=[angles(64)]+[c+.145*angles(18) for c in centers]
    outline=np.vstack(rings)
    shape=np.vstack((outline,.78*angles(44),.60*angles(31),[[0.,0.]]))
    top=Delaunay(shape).simplices
    cent=shape[top].mean(1)
    top=top[np.min(np.linalg.norm(cent[:,None]-centers[None],axis=2),axis=1)>.141]
    radius=np.linalg.norm(shape,axis=1)
    z=.13+.16*np.exp(-((radius-.83)/.13)**2)
    verts=np.vstack((np.column_stack((shape,z)),np.column_stack((shape,np.full(len(shape),-.075)))))
    faces=[top,top[:,::-1]+len(shape)]
    cursor=0
    for ring in rings:
        a=cursor+np.arange(len(ring));b=np.roll(a,-1);cursor+=len(ring)
        faces.extend((np.c_[a,b,b+len(shape)],np.c_[a,b+len(shape),a+len(shape)]))
    m=trimesh.Trimesh(verts,np.concatenate(faces),process=False)
    m.fix_normals()
    return m.vertices,m.faces


def buttons(root,anchors,cloth,binder):
    pos,_,faces,weights=cloth
    base,tri=button_disk()
    tree=cKDTree(pos);mesh=trimesh.Trimesh(pos,faces,process=False)
    if not anchors:raise ValueError("Could not locate the artist's sewn button positions")
    vertices=[];polys=[];bind=[]
    for center,weight in anchors:
        ids=tree.query(center,k=24)[1];n=mesh.vertex_normals[ids].mean(0)
        n/=np.linalg.norm(n)
        if n[0]<0:n*=-1
        side=np.array([0.,1.,0.]);side-=n*(side@n);side/=np.linalg.norm(side)
        up=np.cross(n,side)
        distance=np.max((pos[ids]-center)@n)
        origin=center+n*(np.clip(distance,-.001,.0025)+.0005)
        vertices.append(origin+.0048*(base[:,0,None]*side+base[:,1,None]*up+base[:,2,None]*n))
        polys.append(tri+(len(vertices)-1)*len(base))
        bind.append(np.broadcast_to(weight,(len(base),len(weight))))
    vv=np.vstack(vertices)
    uv=np.tile([[.5,.5]],(len(vv),1))
    write_skin(root,"polo_mother_of_pearl",vv,uv,np.vstack(polys),np.vstack(bind),binder,"clay_polo_buttons_fabric")


def textures():
    tex=np.asarray(Image.open(PACK/"Polo_Base_Color.png").convert("L"),"f4")
    guide=np.asarray(Image.open(ROOT/"assets/likeness/private/generated-angles/clay-reverse.png").convert("RGB"))
    # Measure the dye from the reference's blue piquÃƒÆ’Ã‚Â©, including its naturally desaturated highlights.
    lower=guide[int(.74*len(guide)):].astype("f4")
    cloth=(lower[:,:,2]>lower[:,:,0]*1.18)&(lower[:,:,1]>lower[:,:,0]*1.06)&(lower[:,:,0]>39)
    dye=np.percentile(lower[cloth],65,axis=0)
    micro=(tex-cv2.GaussianBlur(tex,(0,0),2.6))/100.
    tone=np.clip((tex-145)/135,-.22,.12)
    rgb=dye[None,None,:]*(1+.52*tone[:,:,None]+.80*micro[:,:,None])
    Image.fromarray(np.clip(rgb,0,255).astype("u1")).save(OUT/"clay_polo.png")
    Image.new("RGB",(16,16),(216,210,183)).save(OUT/"clay_polo_buttons.png")
    shutil.copyfile(PACK/"Polo_Normal_OpenGL.png",OUT/"knit-normal.png")
    rough=np.asarray(Image.open(PACK/"Polo_Roughness.png").convert("L"))
    pbr=np.zeros((*rough.shape,3),"u1");pbr[:,:,0]=255;pbr[:,:,1]=np.clip(rough,135,245)
    Image.fromarray(pbr).save(OUT/"knit-roughness.png")
    return dye.round(1).tolist()


def build():
    fetch();OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/"clay-hand-pigment.png").exists():
        from character.clay_portrait.hands import main as build_hands
        build_hands()
    human,_,_=read_obj(ASSETS/"human.obj")
    binder=Bind(human);binder.human=human
    anchors=make_cage(binder)
    blender=ROOT/"assets/tools/blender-4.5.3-windows-x64/blender.exe"
    subprocess.run([str(blender),"-b","--factory-startup","-t","2","--python-exit-code","1","-P",
          str(Path(__file__).with_name("polo_subdivision.py")),"--",str(OUT/"polo-cage.npz"),str(OUT/"polo-subdivided.npz")],check=True)
    data=np.load(OUT/"polo-subdivided.npz")
    garment=cloth_surface(data)
    root=ET.parse(OUTPUT/"wardrobe.xml").getroot()
    for item in list(root):
        if item.get("name") in ("blue_collar","blue_shirt","polo_buttons"):root.remove(item)
    write_skin(root,"tailored_pique_polo",*garment,binder,"clay_polo_fabric")
    buttons(root,anchors,garment,binder)
    from character.clay_portrait.garment_finish import layer
    from character.clay_portrait.neckline import sew
    tailoring=layer(root,garment)
    tailoring.update(sew(root,binder))
    ET.ElementTree(root).write(OUT/"wardrobe.xml",encoding="utf8")
    prev=json.loads((OUTPUT/"materials.json").read_text())
    keep=[m for m in prev if m not in ("blue_collar","blue_shirt","polo_buttons")]
    for name in keep:shutil.copyfile(OUTPUT/(name+".png"),OUT/(name+".png"))
    color=textures()
    (OUT/"materials.json").write_text(json.dumps(keep+["clay_polo","clay_polo_buttons","neck_clay"]),encoding="utf8")
    report=dict(source="Namuhekam, Male polo shirt (CC0)",url=URL,vertices=len(garment[0]),triangles=len(garment[2]),
                original_buttons=len(anchors),tailoring=tailoring,color_srgb=color,subdivision="Blender Catmull-Clark level 2",
                maps=["clay_polo.png","knit-normal.png","knit-roughness.png"])
    (OUT/"fitting.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":
    build()


"""Bake an observed polo and its three sewn buttons into the fitted garment skin."""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import hashlib
import json
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT=Path(__file__).resolve().parents[1]
CLOTH=ROOT/"assets/apparel"
FITTED=CLOTH/"fitted"
REVIEW=FITTED/"review"
VERSION=3

def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)

def nums(x):return " ".join(f"{float(v):.7g}" for v in np.asarray(x).ravel())

def pulls(image,x,y):
    q=np.column_stack((x,y)).astype("f4")
    out=[]
    for j in range(0,len(q),25000):
        a=q[j:j+25000];out.append(cv2.remap(image,a[:,0,None],a[:,1,None],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)[:,0])
    return np.concatenate(out)

def garments(root):
    d={}
    for name in ("blue_shirt","blue_collar"):
        s=root.find("skin[@name='"+name+"']")
        verts=np.fromstring(s.get("vertex"),sep=" ").reshape(-1,3)
        tx=np.fromstring(s.get("texcoord"),sep=" ").reshape(-1,2)
        f=np.fromstring(s.get("face"),sep=" ",dtype="i4").reshape(-1,3)
        d[name]=(s,verts,tx,f)
    return d

def raster_space(v,uv,faces,w,h):
    coord=uv*[w-1,h-1]
    xyz=np.zeros((h,w,3),"f4");used=np.zeros((h,w),bool)
    for fi in faces:
        a,b,c=coord[fi];u=b-a;p=c-a;det=u[0]*p[1]-u[1]*p[0]
        if abs(det)<1.e-7:continue
        lo=np.maximum(0,np.floor(np.min([a,b,c],0)).astype(int));hi=np.minimum([w-1,h-1],np.ceil(np.max([a,b,c],0)).astype(int))
        if np.any(hi<lo):continue
        yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        xx=xx-a[0];yy=yy-a[1]
        b0=(xx*p[1]-yy*p[0])/det;c0=(u[0]*yy-u[1]*xx)/det
        inside=(b0>=-.001)&(c0>=-.001)&(b0+c0<=1.001)
        region=np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        out=xyz[region];out[inside]=v[fi[0]]+(v[fi[1]]-v[fi[0]])*b0[inside,None]+(v[fi[2]]-v[fi[0]])*c0[inside,None]
        used[region]|=inside
    return xyz[used],used

def bounds(v,faces):
    distinct,ids=np.unique(v.round(5),axis=0,return_inverse=True);f=ids[faces]
    e=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    edges,count=np.unique(e,axis=0,return_counts=True)
    a,b=edges[count==1].T
    graph=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(distinct),len(distinct))).tocsr()
    _,groups=connected_components(graph,directed=False)
    return [distinct[groups==i] for i in np.unique(groups[a])]

BUTTONS=np.array([[448.23,202.60],[447.49,254.12],[446.59,303.88]])
HEIGHT=np.array([.664,.702,.775,.860,.930,.972,1.018,1.070,1.100,1.132])
PIXEL_Y=np.array([864,834,710,570,448,385,319,228,175,77])
SCALE=np.array([1300,1370,1490,1630,1730,1770,1770,1820,1820,1800])

def sources(reference):
    whole=np.array(Image.open(reference).convert("RGB"))
    if whole.shape[:2]!=(887,1774):
        whole=cv2.resize(whole,(1774,887),interpolation=cv2.INTER_LANCZOS4)
    panels=[whole[:,:887].copy(),whole[:,887:].copy()]
    buttons=Image.new("RGB",(3*96,96))
    for i,(cx,cy) in enumerate(BUTTONS):
        x,y=round(cx),round(cy)
        chip=Image.fromarray(panels[0][y-13:y+14,x-13:x+14]).resize((96,96),Image.Resampling.LANCZOS)
        buttons.paste(chip,(96*i,0))
    # Remove the photographed buttons on the flat body. The separate raised geometry carries them.
    holes=np.zeros((887,887),"u1")
    for (cx,cy) in BUTTONS:cv2.ellipse(holes,(round(cx),round(cy)),(10,11),0,0,360,255,-1)
    panels[0]=cv2.inpaint(panels[0],holes,4,cv2.INPAINT_TELEA)
    cloth=[];collars=[]
    Y,X=np.indices(holes.shape)
    for i,img in enumerate(panels):
        r,g,b=img.astype("f4").transpose(2,0,1)
        mask=(b-r>10)&(b>56)&(b>g*1.022)
        # The front and rear collar have their own skinned geometric surface and texture.
        direct=img.copy();inside=np.zeros(mask.shape,"u1")
        if i==0:
            poly=np.array([(298,0),(589,0),(604,171),(569,185),(482,183),(462,205),
                           (432,205),(406,183),(306,179),(294,143)])
            cv2.fillPoly(inside,[poly],255)
        else:
            cv2.fillPoly(inside,[np.array([(341,12),(536,15),(572,70),(553,85),(324,84),(311,65)])],255)
        # Duplicate collar imagery and its dark neck cavity are filled from side jersey of the same image.
        support=~ndi.binary_dilation(inside>0,iterations=9)&mask
        ref=ndi.distance_transform_edt(~support,return_distances=False,return_indices=True)
        torso=direct[tuple(ref)].astype("f4")
        donor_x=np.where(X<444,281+((X+Y//6)%75),543+((X+Y//6)%72))
        donor_y=190+((Y+X//5)%80)
        alpha=np.clip(cv2.GaussianBlur(inside.astype("f4")/255,(0,0),2.2),0,1)[...,None]
        torso=torso*(1-alpha)+img[donor_y,donor_x].astype("f4")*alpha
        # Extensions across the shoulder and back come from actual logo-free jersey. A silhouette
        # border would otherwise stretch into an obvious repeated stripe on the moving upper arm.
        distance=ndi.distance_transform_edt(mask)
        tile=img[308:411,268:359].astype("f4")
        def reflect(coord,length):
            period=2*(length-1);q=coord%period
            return np.where(q<length,q,period-q).astype(int)
        extension=tile[reflect(Y+21,tile.shape[0]),reflect(X+Y//7,tile.shape[1])]
        edge=smooth(10.5,29,distance)[...,None]
        torso=torso*edge+extension*(1-edge)
        high=torso-cv2.GaussianBlur(torso,(0,0),1.20)
        cloth.append(np.clip(torso+.48*high,0,255).astype("f4"))
        # Collar wing masks retain real stitching and ribbed material while excluding its opening.
        if i==0:
            collar=np.zeros(mask.shape,"u1")
            left=np.array([[363,26],[355,62],[347,91],[327,113],[326,153],[346,150],[388,135],[403,140],[395,125],[374,92],[362,58]])
            cv2.fillPoly(collar,[left,np.array([[886-x,y] for x,y in left])],1)
        else:
            collar=np.zeros(mask.shape,"u1")
            cv2.fillPoly(collar,[np.array([[352,21],[521,21],[535,50],[545,63],[518,66],[362,67],[340,61]])],1)
        # Retain the actual blue pique on the collar. The mannequin's dark opening and the
        # deep shadow below the photographed flap belong to its old geometry.
        inside=(collar>0)&mask&(r>95)&(g>102)&(b>125)
        eroded=ndi.binary_erosion(inside,iterations=3)
        near=ndi.distance_transform_edt(~eroded,return_distances=False,return_indices=True)
        selected=img[tuple(near)].astype("f4")
        donor=img[110:139,339:357].astype("f4") if i==0 else img[33:53,365:426].astype("f4")
        tone=np.median(selected[eroded],axis=0)
        donor=np.clip(donor-np.median(donor,axis=(0,1))+tone,60,220)
        tiled=donor[reflect(Y,donor.shape[0]),reflect(X+Y//7,donor.shape[1])]
        alpha=smooth(1,6,ndi.distance_transform_edt(eroded))[...,None]
        collars.append(.62*(alpha*selected+(1-alpha)*tiled)+.38*tiled)
    return cloth,collars,buttons

def cuff_rgb(panel,theta,distance,sign):
    u=.5+.41*np.sin(theta);v=np.clip(distance/.012,0,1)
    # The lower photograph edge runs diagonally from the outer sleeve tip to the underarm.
    x=86+107*u
    y=358+58*u-17.5*v
    x=np.where(sign>0,886-x,x)
    return pulls(panel,x,y)

def body_color(v,xyz,faces,images):
    x,y,z=xyz.T;sy=np.interp(z,HEIGHT,PIXEL_Y)
    sy=np.clip(sy,30,850);scale=np.interp(z,HEIGHT,SCALE)
    px=447.3+y*scale
    radius=np.hypot(x-.010,y);facing=(x-.010)/np.maximum(.001,radius)
    front=smooth(-.42,.42,facing)
    # The two actual cuff boundaries lie on the skinned forearms even when the G1 gestures.
    rings=[b for b in bounds(v,faces) if .93<b[:,2].mean()<1.02]
    coords=xyz[:,:3]
    amounts=[];angles=[];signs=[]
    for ring in rings:
        center=ring.mean(0);d=cKDTree(ring).query(coords,k=1)[0]
        cuff=1-smooth(.0105,.0145,d)
        angle=np.arctan2(y-center[1],x-center[0])
        amounts.append((cuff,d));angles.append(angle);signs.append(np.sign(center[1]))
        sleeve=smooth(.09,.13,np.abs(y))*(1-smooth(.10,.16,d))
        local=(x-center[0])/np.maximum(.001,np.hypot(x-center[0],y-center[1]))
        use=sleeve*(y*signs[-1]>0)
        front=front*(1-use)+smooth(-.35,.35,local)*use
    colors=[]
    for i,im in enumerate(images):
        sample_x=px if i==0 else 443-y*scale
        color=pulls(im,sample_x,sy)
        for (cuff,d),theta,sgn in zip(amounts,angles,signs):
            band=cuff_rgb(im,theta,d,sgn if i==0 else -sgn)
            color=color*(1-cuff[:,None])+band*cuff[:,None]
        colors.append(color)
    return colors[0]*front[:,None]+colors[1]*(1-front[:,None])

def collar_color(xyz,panels):
    x,y,z=xyz.T
    front=smooth(-.027,.025,x)
    wx=444+y*1290;wy=149+(1.105-z)*1750
    a=pulls(panels[0],wx,wy)
    b=pulls(panels[1],443-y*1000,np.clip(57-(z-1.122)*930,29,64))
    return a*front[:,None]+b*(1-front[:,None])

def atlas(element,v,old_uv,faces,part,cloth,collar):
    size=(2048,1032) if part=="blue_shirt" else (1280,288)
    lo=old_uv.min(0);hi=old_uv.max(0);margin=np.array([4/size[0],4/size[1]])
    uv=margin+(old_uv-lo)/(hi-lo)*(1-2*margin)
    xyz,known=raster_space(v,uv,faces,*size)
    col=body_color(v,xyz,faces,cloth) if part=="blue_shirt" else collar_color(xyz,collar)
    result=np.zeros(known.shape+(3,),"u1");result[known]=np.clip(col,0,255).astype("u1")
    near=ndi.distance_transform_edt(~known,return_distances=False,return_indices=True)
    element.set("texcoord",nums(uv))
    return Image.fromarray(result[tuple(near)])

def attach_buttons(root,s,v,faces,target):
    uv=[];vs=[];tris=[];supports=[]
    for n,(cx,cy) in enumerate(BUTTONS):
        z=np.interp(cy,PIXEL_Y[::-1],HEIGHT[::-1])
        y=(cx-447.3)/np.interp(z,HEIGHT,SCALE)
        pts=v[faces];a=pts[:,0,1:];u=pts[:,1,1:]-a;b=pts[:,2,1:]-a;d=np.array([y,z])-a
        det=u[:,0]*b[:,1]-u[:,1]*b[:,0];det0=np.where(abs(det)>1e-9,det,1.)
        w1=(d[:,0]*b[:,1]-d[:,1]*b[:,0])/det0;w2=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/det0
        bary=np.column_stack((1-w1-w2,w1,w2));valid=(abs(det)>1e-9)&(bary.min(1)>=-.0005)
        if not valid.any():raise ValueError("Polo button falls off the fitted shirt.")
        xc=np.einsum("ij,ij->i",bary,pts[:,:,0]);fi=np.where(valid,xc,-1e4).argmax()
        center=np.array([xc[fi],y,z]);normal=np.cross(pts[fi,1]-pts[fi,0],pts[fi,2]-pts[fi,0])
        normal/=np.linalg.norm(normal);normal*=np.sign(normal[0])
        plane=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]);plane*=np.sign(plane[:,0,None])
        centroid=pts.mean(1)
        weight=np.exp(-np.sum((centroid[:,1:]-[y,z])**2,axis=1)/(.018**2))*(centroid[:,0]>center[0]-.014)
        avg=(weight[:,None]*plane).sum(0)
        normal=avg/np.maximum(1e-9,np.linalg.norm(avg))
        side=np.array([0,1.,0]);side-=np.dot(normal,side)*normal;side/=np.linalg.norm(side)
        up=np.cross(normal,side);start=len(vs);m=32
        for rad,depth in zip((.001,.37,.68,.86,1.,1.,.82,.001),(.00138,.00153,.00165,.00178,.00116,.00025,.0001,.0001)):
            for k in range(m):
                ca,sa=np.cos(k*2*np.pi/m)*rad,np.sin(k*2*np.pi/m)*rad
                vs.append(center+normal*(depth+.00065)+.00435*ca*side+.0045*sa*up)
                uv.append([(n+.5+ca*.298)/3,.5-sa*.324]);supports.append((faces[fi],bary[fi]))
        for j in range(7):
            for k in range(m):
                o=start+j*m+k;kk=start+j*m+(k+1)%m
                tris.extend(((o,o+m,kk),(kk,o+m,kk+m)))
    from character.instructor_clothing import numbers
    item=ET.SubElement(root,"skin",name="polo_buttons",group="1",vertex=numbers(vs),face=" ".join(str(int(i)) for i in np.asarray(tris).ravel()),
                       material="polo_buttons_fabric",texcoord=nums(uv))
    for bone in s.findall("bone"):
        base=np.zeros(len(v));base[np.fromstring(bone.get("vertid"),sep=" ",dtype=int)]=np.fromstring(bone.get("vertweight"),sep=" ")
        vals=np.array([np.dot(base[ids],w) for ids,w in supports]);keep=np.flatnonzero(vals>1.e-8)
        if len(keep):
            ET.SubElement(item,"bone",body=bone.get("body"),bindpos=bone.get("bindpos"),bindquat=bone.get("bindquat"),
                          vertid=" ".join(map(str,keep)),vertweight=nums(vals[keep]))

def fitted_collar(original,shirt):
    """Fold a continuous collar around the existing shirt neckline and its open triangular placket."""
    item,old,_,_=original
    _,v,_,faces=shirt
    triangles=v[faces]
    def surface_at(axes,point,outaxis):
        t=triangles[:,:,axes];a=t[:,0];u=t[:,1]-a;b=t[:,2]-a
        det=u[:,0]*b[:,1]-u[:,1]*b[:,0];safe=np.where(abs(det)>1e-10,det,1.);d=point-a
        g=(d[:,0]*b[:,1]-d[:,1]*b[:,0])/safe;h=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/safe
        good=(abs(det)>1e-10)&(g>=-.001)&(h>=-.001)&(g+h<=1.001)
        q=triangles[:,:,outaxis];z=q[:,0]+g*(q[:,1]-q[:,0])+h*(q[:,2]-q[:,0])
        return z[good].max() if good.any() else np.nan
    angles=np.linspace(.18,2*np.pi-.18,110);vs=[];tx=[];polys=[]
    us=np.array([0,.13,.23,.32,.43,.61,.80,.96,1.])
    for i,ang in enumerate(angles):
        a=min(ang,2*np.pi-ang);sn=np.sin(ang);cs=np.cos(ang);side=np.sign(sn)
        iy=.056*sn;ix=-.012+.055*cs
        zcrease=np.interp(a,[.18,.44,.78,1.12,2.,np.pi],[1.094,1.112,1.127,1.136,1.139,1.140])
        fxin=surface_at([1,2],np.array([iy,zcrease]),0)
        if np.isfinite(fxin):
            bend=.76*smooth(.37,.94,cs)
            ix=ix*(1-bend)+(fxin+.0005)*bend
        lateral=np.interp(a,[0,.18,.52,.76,1.02,1.40,1.63,2.15,np.pi],
                          [.010,.018,.057,.081,.088,.084,.080,.065,0])*side
        front_z=np.interp(a,[0,.18,.42,.61,.81,1.09,1.40,np.pi],
                              [1.094,1.094,1.083,1.0665,1.080,1.103,1.119,1.120])
        fx=surface_at([1,2],np.array([lateral,front_z]),0)
        if not np.isfinite(fx):fx=.082
        ox=-.013+.073*cs
        shoulder_z=surface_at([0,1],np.array([ox,lateral]),2)
        if not np.isfinite(shoulder_z):shoulder_z=1.119
        shoulder_z=np.clip(shoulder_z,1.114,1.128)
        rate=smooth(.12,.72,cs)
        outer=np.array([rate*(fx+.0018)+(1-rate)*ox,lateral,rate*front_z+(1-rate)*(shoulder_z+.0018)])
        peak=np.array([ix,iy,zcrease])
        for j,u in enumerate(us):
            if u<=.23:
                z=zcrease-(.23-u)/.23*.012
                loc=np.array([ix-.003*(.23-u)*cs,iy-.004*(.23-u)*sn,z])
            else:
                t=(u-.23)/.77
                loc=peak*(1-t)+outer*t
                loc+=np.array([cs*.0029,sn*.0029,.0026])*np.sin(np.pi*t)
            vs.append(loc);tx.append([i/(len(angles)-1),u])
    for i in range(len(angles)-1):
        for j in range(len(us)-1):
            a=i*len(us)+j;b=a+len(us)
            polys.extend(((a,b+1,b),(a,a+1,b+1)))
    vs=np.array(vs);tx=np.array(tx);polys=np.array(polys,dtype=int)
    n=len(vs);bot=vs.copy();bot[:,2]-=.0008
    # Give the folded textile a closed edge at the open front, rather than a single-sided floating sheet.
    rim=list(range(len(us)))+[i*len(us)+len(us)-1 for i in range(1,len(angles))]
    rim+=list(range(n-2,n-len(us)-1,-1))+[i*len(us) for i in range(len(angles)-2,0,-1)]
    edge=[]
    for a,b in zip(rim,rim[1:]+rim[:1]):edge.extend(((a,b,b+n),(a,b+n,a+n)))
    xyz=np.vstack((vs,bot));uv=np.vstack((tx,tx));ff=np.vstack((polys,polys[:,::-1]+n,np.array(edge)))
    # Transfer the existing collar's precise torso and shoulder influence field onto the folded cloth.
    dist,idx=cKDTree(old).query(xyz,k=6);coef=1/(dist+.0025)**2;coef/=coef.sum(1,keepdims=True)
    item.set("vertex",nums(xyz));item.set("face"," ".join(map(str,ff.ravel())))
    item.set("texcoord",nums(uv))
    for bone in item.findall("bone"):
        old_w=np.zeros(len(old));old_w[np.fromstring(bone.get("vertid"),sep=" ",dtype=int)]=np.fromstring(bone.get("vertweight"),sep=" ")
        w=np.sum(coef*old_w[idx],axis=1);ids=np.flatnonzero(w>1.e-9)
        bone.set("vertid"," ".join(map(str,ids)));bone.set("vertweight",nums(w[ids]))
    return item,xyz,uv,ff

def bake_polo(root,attrs,output,reference):
    cloth,collar,buttons=sources(reference);source=garments(root)
    source["blue_collar"]=fitted_collar(source["blue_collar"],source["blue_shirt"])
    for name,(s,v,uv,f) in source.items():
        atlas(s,v,uv,f,name,cloth,collar).save(output/(name+".png"),optimize=True)
    s,v,uv,f=source["blue_shirt"]
    attach_buttons(root,s,v,f,output)
    attrs.append("polo_buttons");buttons.save(output/"polo_buttons.png")
    info=dict(version=VERSION,reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
              shirt_uv_bake_pixels=[2048,1032],collar_uv_bake_pixels=[1280,288],photo_buttons=3,
              shirt_skin_vertices=len(v),shirt_skin_triangles=len(f),raised_button_skin_vertices=768)
    (output/"polo-material.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")

def capture(tag):
    REVIEW.mkdir(parents=True,exist_ok=True)
    import mujoco
    from character.avatar import display_model
    from character.avatar_rig import Rig
    run=ROOT/"runs/phrasing-review/professor-feedback"
    model=display_model(True,"animated",True);robot=display_model(False);data=mujoco.MjData(model)
    perf=np.load(run/"trajectory.npz");poses=perf["qpos"]
    rig=Rig(robot,model,poses,run/"voice.wav","gesture along with the spoken explanation",perf["avatar_detail"])
    opt=mujoco.MjvOption();opt.geomgroup[3]=0
    cam=mujoco.MjvCamera();cam.elevation=-2
    model.vis.global_.offwidth=max(640,model.vis.global_.offwidth);model.vis.global_.offheight=max(640,model.vis.global_.offheight)
    with mujoco.Renderer(model,width=640,height=640) as render:
        for label,angle,distance,z,time in (("front",0,1.03,1.003,None),("close",4,.515,1.053,None),
                                           ("back",179,.96,.990,None),("speaking",-21,1.08,1.010,160)):
            if time is None:mujoco.mj_resetData(model,data)
            else:rig.apply(data,time,poses[time])
            mujoco.mj_forward(model,data)
            torso=model.body("torso_link").id;basis=data.xmat[torso].reshape(3,3)
            heading=np.rad2deg(np.arctan2(basis[1,0],basis[0,0]))
            cam.azimuth=180+heading+angle;cam.distance=distance
            cam.lookat[:]=data.xpos[torso]+basis@np.array([.025,0,z-.847])
            render.update_scene(data,camera=cam,scene_option=opt)
            Image.fromarray(render.render()).save(REVIEW/(tag+"-"+label+".png"))

def compare():
    board=Image.new("RGB",(3*360,2*395),(32,38,40));draw=ImageDraw.Draw(board)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
    for row,tag in enumerate(("original","polo")):
        for col,setting in enumerate(("close","speaking","back")):
            im=Image.open(REVIEW/(tag+"-"+setting+".png")).resize((360,360),Image.Resampling.LANCZOS)
            x,y=col*360,row*395;board.paste(im,(x,y))
            draw.text((x+12,y+365),("Original" if row==0 else "Image-fitted polo")+"   /   "+setting,font=font,fill=(228,231,223))
    board.save(REVIEW/"polo-comparison.jpg",quality=94)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--capture",choices=["original","polo"]);p.add_argument("--compare",action="store_true")
    args=p.parse_args()
    if args.capture:capture(args.capture)
    if args.compare:compare()

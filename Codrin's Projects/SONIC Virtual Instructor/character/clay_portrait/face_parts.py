"""Model independent fitted eyes, brows, lip-facing anatomy and recessed intraoral components."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator, make_interp_spline
from scipy.spatial import cKDTree
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual import TextureVisuals

from character.clay_portrait.face_fit import OUT, UPPER, LOWER, BROWS, UPPER_LIP, LOWER_LIP, rowmesh, sample
from character.stylized.sculpt import smooth
from character.stylized.geometry import unit


def color(name,rgb,rough=.73):
    srgb=np.asarray(rgb)/255
    linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    return PBRMaterial(name=name,baseColorFactor=np.r_[linear,1.],roughnessFactor=rough,metallicFactor=0.,doubleSided=False)


def pigment(name,image,rough=.76):
    return PBRMaterial(name=name,baseColorTexture=image,roughnessFactor=rough,metallicFactor=0.,doubleSided=False)


def normal_tangents(v,f,n,uv):
    """Accumulate native chart tangent directions with per-corner angles; glTF stores downward image V."""
    tex=np.asarray(uv).copy();tex[:,1]=1-tex[:,1]
    p1=v[f[:,1]]-v[f[:,0]];p2=v[f[:,2]]-v[f[:,0]]
    t1=tex[f[:,1]]-tex[f[:,0]];t2=tex[f[:,2]]-tex[f[:,0]]
    det=t1[:,0]*t2[:,1]-t1[:,1]*t2[:,0]
    inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1.e-12)
    along=(p1*t2[:,1,None]-p2*t1[:,1,None])*inv[:,None]
    across=(p2*t1[:,0,None]-p1*t2[:,0,None])*inv[:,None]
    tangent=np.zeros_like(v);bitan=np.zeros_like(v)
    for corner in range(3):
        a=f[:,corner];b=f[:,(corner+1)%3];c=f[:,(corner+2)%3]
        angles=np.arccos(np.clip((unit(v[b]-v[a])*unit(v[c]-v[a])).sum(1),-1,1))
        np.add.at(tangent,a,unit(along)*angles[:,None]);np.add.at(bitan,a,unit(across)*angles[:,None])
    tangent-=n*np.einsum("ij,ij->i",tangent,n)[:,None]
    bad=np.linalg.norm(tangent,axis=1)<.0001
    if bad.any():
        axis=np.eye(3)[np.abs(n[bad]).argmin(1)]
        tangent[bad]=np.cross(axis,n[bad])
    tangent=unit(tangent)
    sign=np.where(np.einsum("ij,ij->i",np.cross(n,tangent),bitan)<0,-1.,1.)
    return np.column_stack((tangent,sign)).astype("f4")


def surface(scene,registry,name,verts,faces,mat,binding,uv=None,normals=None):
    v=np.asarray(verts);f=np.asarray(faces,dtype="i4")
    m=trimesh.Trimesh(v,f,vertex_normals=normals,process=False)
    rgba=TextureVisuals(uv=uv,material=mat);m.visual=rgba
    if mat.normalTexture is not None:
        m.vertex_attributes["_TANGENT"]=normal_tangents(v,f,np.asarray(m.vertex_normals),uv)
    scene.add_geometry(m,geom_name=name,node_name=name)
    registry.append({"name":name,"binding":binding,"material":mat.name,"vertices":len(v),"triangles":len(f)})


def grid(rows,cols):
    t=np.arange((rows-1)*cols).reshape(-1,cols)[:,:-1];a=t.ravel()
    return np.vstack((np.c_[a,a+1,a+cols],np.c_[a+1,a+1+cols,a+cols]))


def outward(v,f,direction):
    if np.median(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])@direction)<0:return f[:,[0,2,1]]
    return f


def ellipsoid(center,radii,stretch=None,res=3):
    m=trimesh.creation.icosphere(subdivisions=res);v=np.asarray(m.vertices)*np.asarray(radii)
    if stretch is not None:v=v@stretch.T
    return center+v,np.asarray(m.faces)


def lip_curves(mp,n=65):
    x=np.linspace(mp[78,0],mp[308,0],n)
    result={}
    for name,ids in (("lip_upper",UPPER_LIP),("lip_lower",LOWER_LIP),("lip_outer_upper",[61,40,37,0,267,270,291]),("lip_outer_lower",[61,91,84,17,314,321,291])):
        points=mp[ids];xx=x if name in ("lip_upper","lip_lower") else np.linspace(mp[61,0],mp[291,0],n)
        result[name]=np.column_stack((xx,PchipInterpolator(points[:,0],points[:,1:],axis=0)(xx)))
    return result


def close_lips(v,mp):
    targets=lip_curves(mp)
    x,y,z=v.T;top=targets["lip_upper"];bottom=targets["lip_lower"]
    interp=lambda curve,idx:np.interp(x,curve[:,0],curve[:,idx])
    hi=interp(top,1);lo=interp(bottom,1);mid=(hi+lo)*.5
    seam_z=(interp(top,2)+interp(bottom,2))*.5
    fade=smooth(-.001,.004,x-top[0,0])*smooth(-.001,.004,top[-1,0]-x)
    cutoff=np.exp(-((z-seam_z)/.0025)**4)*fade
    side=np.where(y>=mid,1.,-1.)
    # Independent inside lip walls create an actual oral aperture behind this closed rest seam.
    shift=np.maximum(0,(hi-lo)*.5-.000085)*-side
    restraint=np.exp(-((y-np.where(y>=mid,hi,lo))/.0014)**2)
    corrected=v.copy();corrected[:,1]+=shift*cutoff*restraint
    # The outer rolls are formed directly on the original upper and lower surface.
    upper=targets["lip_outer_upper"];lower=targets["lip_outer_lower"]
    scalp=smooth(seam_z-.0006,seam_z+.0017,z)
    blend=np.where(y>mid,np.clip((y-mid)/np.maximum(.001,interp(upper,1)-mid),0,1),
                   np.clip((mid-y)/np.maximum(.001,mid-interp(lower,1)),0,1))
    front=fade*scalp*(y<interp(upper,1)+.001)*(y>interp(lower,1)-.001)
    corrected[:,2]+=(.00050+.00013*(y<mid))*np.sin(np.pi*blend)*front
    # True source-mesh intersections for each facing lip are reported by the downstream register.
    for k,o in (("lip_upper",1.),("lip_lower",-1.)):
        c=targets[k];m=(top[:,1]+bottom[:,1])*.5
        # Both rest surfaces approach one another; the corner vertices are shared.
        c=c.copy();c[:,1]=m+o*.000085*np.sin(np.linspace(0,np.pi,len(c)))**.52;targets[k]=c
    return corrected,targets


class FaceSurface:
    def __init__(self,v,f,c):
        self.front=c;self.v=v;self.f=f
        tri,bar,depth=rowmesh(v,f,c);hit=tri>=0
        near=ndi.distance_transform_edt(~hit,return_distances=False,return_indices=True)
        self.dep=depth[tuple(near)]
    def from_depth(self,p,z):
        p=np.asarray(p).reshape(-1,2);u=(p-self.front.shift)/[self.front.scale,-self.front.scale]
        return np.c_[u,z]@self.front.R
    def at(self,p):
        p=np.asarray(p);shape=p.shape
        return self.from_depth(p.reshape(-1,2),sample(self.dep,p.reshape(-1,2))).reshape(*shape[:-1],3)


def limbal_texture(side,cam,center):
    rgb=cam.rgb;N=300;yy,xx=np.meshgrid(np.linspace(-1,1,N),np.linspace(-1,1,N),indexing="ij")
    rr=np.sqrt(xx*xx+yy*yy);aa=np.arctan2(yy,xx)
    rad=10.6 if side=="right" else 11.1
    # The lower illuminated annulus records this eye's actual hazel pigments, with no painted highlight.
    angle=np.linspace(0,2*np.pi,256,endpoint=False)
    rows=[]
    for r in [.46,.54,.64,.74,.84]:
        xy=np.column_stack((center[0]+rad*r*np.cos(angle),center[1]+rad*r*np.sin(angle)))
        col=sample(rgb,xy).astype(float);valid=(col.max(1)<196)&(col.min(1)>15)
        good=valid&(np.sin(angle)>.04);med=np.median(col[good],axis=0)
        col=np.where(valid[:,None],col,med)
        rows.append(col)
    angular=np.median(np.stack(rows),axis=0);angular=ndi.gaussian_filter1d(angular,2.2,axis=0,mode="wrap")
    med=np.median(angular,axis=0);strength=np.array([76,67,52])+(.30*(med-np.mean(med)))
    interp=((aa%(np.pi*2))*256/(2*np.pi)).astype(int)%256
    detail=(angular[interp]-med)*.38
    fibers=np.sin(aa*57+.9*np.sin(aa*11)+rr*7)+.67*np.sin(aa*94+1.7*np.sin(aa*5)-rr*10)
    cols=strength+detail+fibers[:,:,None]*np.array([3.5,3.65,2.1])
    ring=smooth(.77,.98,rr)[:,:,None];cols=cols*(1-.61*ring)
    golden=np.exp(-((rr-.54)/.16)**2);cols+=golden[:,:,None]*np.array([4,2,-.5])
    # Preserve the observed iris pigmentation. Hidden upper sectors borrow the lower annulus;
    # isolated source catchlights are replaced so the modeled glint can respond to the gaze.
    xy=np.stack((center[0]+xx*rad,center[1]+yy*rad),axis=-1)
    direct=sample(rgb,xy.reshape(-1,2),cv2.INTER_CUBIC).reshape(N,N,3).astype(float)
    backup=xy.copy();backup[:,:,1]=center[1]+np.abs(yy)*rad
    lower=sample(rgb,backup.reshape(-1,2),cv2.INTER_CUBIC).reshape(N,N,3).astype(float)
    verts=cam.points[UPPER[side]+LOWER[side][::-1],:2]
    valid=np.zeros(rgb.shape[:2],"u1");cv2.fillPoly(valid,[np.rint(verts).astype("i4")],1)
    allow=sample(valid,xy.reshape(-1,2),cv2.INTER_NEAREST).reshape(N,N).astype(bool)&(direct.max(2)<173)
    direct=np.where(allow[:,:,None],direct,lower)
    inside=smooth(.31,.41,rr)*(1-smooth(.81,.96,rr))
    intrinsic=.90*direct+np.array([1.,1.,-.6])
    cols=cols*(1-.73*inside[:,:,None])+intrinsic*(.73*inside[:,:,None])
    return Image.fromarray(np.clip(cols,0,255).astype("u1"))


def make_eyes(scene,registry,face,mp,prior,pivots,curves):
    R=face.front.R;raw=face.front.points
    for side in ("right","left"):
        sign=-1 if side=="right" else 1
        upper,lower=UPPER[side],LOWER[side]
        eye_id=prior["eye0"] if sign>0 else prior["eye1"]
        c=prior["v"][eye_id].mean(0).copy()
        c[2]-=.00015
        A=np.array([[.01430,0,0],[0,.01210,0],[-sign*.0036,0,.01175]])
        mat=color("Warm ocular porcelain "+side,[164,146,127],.48)
        sphere=trimesh.creation.icosphere(subdivisions=4)
        surface(scene,registry,"Sclera_"+side,c+np.asarray(sphere.vertices)@A.T,sphere.faces,mat,"eye_"+side)
        for kind in ("eye","upper","lower"):pivots[kind+"_"+side]=c.tolist()
        def sphere_at(pixel):
            pixel=np.asarray(pixel).reshape(-1,2);ortho=(pixel-face.front.shift)/[face.front.scale,-face.front.scale]
            plane=ortho@R[:2];inv=np.linalg.inv(A)
            ca=(plane-c)@inv.T;dir=R[2]@inv.T
            B=ca@dir;disc=B**2-(dir@dir)*((ca*ca).sum(1)-1)
            t=(-B+np.sqrt(np.maximum(disc,0)))/(dir@dir)
            return plane+t[:,None]*R[2],disc>0
        pupil_px=np.array([179.6,275.1] if sign<0 else [305.7,278.8])
        p,_=sphere_at(pupil_px[None]);axis=unit((p[0]-c)@np.linalg.inv(A).T)
        lateral=unit(np.cross([0,1,0],axis));up=unit(np.cross(axis,lateral))
        def cap(angle_max,shift,name,mat):
            n=80;nrows=14;theta=np.linspace(0,np.pi*2,n+1);radius=np.linspace(.00005,angle_max,nrows)
            dx=np.cos(theta)[None]*np.sin(radius)[:,None];dy=np.sin(theta)[None]*np.sin(radius)[:,None]
            direction=np.cos(radius)[:,None,None]*axis+dx[:,:,None]*lateral+dy[:,:,None]*up
            v=c+direction.reshape(-1,3)@A.T+direction.reshape(-1,3)*shift
            uv=np.stack((.5+.499*dx/np.sin(angle_max),.5+.499*dy/np.sin(angle_max)),axis=-1).reshape(-1,2)
            f=outward(v,grid(nrows,n+1),axis)
            surface(scene,registry,name+"_"+side,v,f,mat,"eye_"+side,uv if name=="Iris" else None)
        cap(.453,.000065,"Iris",pigment("Painted hazel iris "+side,limbal_texture(side,face.front,pupil_px),.46))
        cap(.192,.00010,"Pupil",color("Velvet pupil "+side,[17,15,12],.56))
        shine,_=sphere_at((pupil_px+[2.0,-3.00])[None]);shine=shine[0]+R[2]*.00027
        sv,sf=ellipsoid(shine,[.00038,.00059,.00024],res=2)
        surface(scene,registry,"Corneal_glint_"+side,sv,sf,color("Glazed focal glint "+side,[232,220,190],.27),"eye_"+side)
        from character.clay_portrait.face_material import color_panel
        skin_intrinsic,_=color_panel(face.front)
        for part,indices in (("upper",upper),("lower",lower)):
            p2=raw[indices,:2]
            order=np.argsort(p2[:,0]);x=np.linspace(p2[order[0],0],p2[order[-1],0],77)
            border=PchipInterpolator(p2[order,0],p2[order,1])(x)
            t=np.linspace(0,1,len(x));depend=np.sin(np.pi*t)**.57
            signy=-1 if part=="upper" else 1
            # Measured line and thickness extend into the same continuous orbital/conjunctival skin.
            rows=15;r=np.linspace(0,1,rows)[:,None];inset=2.8 if part=="upper" else 1.35
            breadth=20.0 if part=="upper" else 19.
            y=border+signy*(.06+depend*(-inset+(breadth+inset)*r))
            sx=np.broadcast_to(x[None],y.shape);xy=np.stack((sx,y),axis=-1)
            sk=face.at(xy)
            sp,ok=sphere_at(xy.reshape(-1,2));sp=sp.reshape(sk.shape);ok=ok.reshape(y.shape)
            a=np.einsum('...j,j->...',sk,R[2]);b=np.einsum('...j,j->...',sp,R[2])
            # The hot moving rim is independent from the globe across the entire aperture.
            u=np.linspace(0,1,len(x));fade=(1-smooth(.50,1.,r))*.80+.20
            skin_share=smooth(.65,1.,r)
            globe=np.where(ok,np.maximum(a+.00010,b+.00032),a+.00012)
            d=globe*(1-skin_share)+(a-.00042)*skin_share
            prominence=.00175 if part=="upper" else .00094
            d+=depend*(prominence*np.sin(np.pi*r)**1.43+.00027*(1-r))*fade
            # Recesses behind a source skin opening can change abruptly on individual pixels.
            # Smooth only the outer lid depth to keep its free line continuous.
            filtered=ndi.gaussian_filter(d,(.55,1.45),mode="nearest")
            d=.28*d+.72*filtered
            v=face.from_depth(xy,d.ravel())
            f=outward(v,grid(rows,len(x)),R[2])
            uv=np.stack((np.broadcast_to(u[None],y.shape),np.broadcast_to(1-r,y.shape)),axis=-1).reshape(-1,2)
            texw,texh=256,64
            texx=np.linspace(x[0],x[-1],texw);rim=PchipInterpolator(x,border)(texx)
            s,tv=np.meshgrid(texx,np.linspace(0,1,texh));tx=np.stack((s,rim[None]+signy*(3+12*tv)),axis=-1)
            observed=sample(face.front.rgb,tx.reshape(-1,2)).reshape(texh,texw,3).astype("f4")
            base=np.array([141,85,63] if part=="upper" else [156,96,76])
            a0=(observed-np.median(observed.reshape(-1,3),axis=0))*.64
            grad=np.exp(-(tv/.105)**2)[:,:,None]
            trim=base+a0-grad*np.array([47,42,31] if part=="upper" else [7,14,11])
            xy_outer=np.stack((s,rim[None]+signy*(1.+(breadth-1.)*tv)),axis=-1)
            edge_paint=sample(skin_intrinsic,xy_outer.reshape(-1,2)).reshape(texh,texw,3)
            join=smooth(.51,.92,tv)[:,:,None]
            trim=trim*(1-join)+edge_paint*join
            material=pigment("Modeled "+part+" lid "+side,Image.fromarray(np.uint8(trim.clip(0,255))),.71)
            surface(scene,registry,"Lid_"+part+"_"+side,v,f,material,part+"_"+side,uv)
            curves["eye_"+part+"_"+side]=v[:len(x)]
        # A warm, recessed medial canthus bridges the optical surface to the nose-side skin.
        inner=mp[133 if sign<0 else 362].copy();inner[0]+=sign*.00075;inner[2]+=.00015
        v,f=ellipsoid(inner,[.00165,.00072,.00050],res=2)
        surface(scene,registry,"Canthus_"+side,v,f,color("Medial canthus "+side,[162,102,86],.47),"head")


def make_brows(scene,registry,face,pivots):
    cam=face.front;rr=cam.R[2]
    for side,(upper,lower) in BROWS.items():
        pu=cam.points[upper,:2];pd=cam.points[lower,:2]
        pu=pu[np.argsort(pu[:,0])];pd=pd[np.argsort(pd[:,0])]
        t=np.linspace(0,1,108);rows=23;u=np.linspace(0,1,rows)[:,None]
        xu=np.interp(t,np.linspace(0,1,len(pu)),pu[:,0]);xd=np.interp(t,np.linspace(0,1,len(pd)),pd[:,0])
        top=PchipInterpolator(pu[:,0],pu[:,1])(xu);bot=PchipInterpolator(pd[:,0],pd[:,1])(xd)
        mid=(top+bot)*.5; taper=np.sin(np.pi*t)**.52
        top=mid-(mid-top)*1.39*taper;bot=mid+(bot-mid)*1.28*taper
        # Feather the outer tail and give its sober gray clay ridges a lateral lay.
        x=xu[None]*(1-u)+xd[None]*u;y=top[None]*(1-u)+bot[None]*u
        xy=np.stack((x,y),axis=-1);base=face.at(xy);sign=1 if side=="left" else -1
        fiber=(.5+.5*np.cos((23*t[None]+sign*(2.0*u-1.)*(.43+.41*np.sin(t[None]*5))+.32*np.sin(t[None]*29)+.18*np.sin(t[None]*47+u))*2*np.pi))**4
        volume=(.00008+(.00138+.00039*fiber)*(np.sin(np.pi*u)**.61)*taper[None])
        vertex=base+rr*volume[:,:,None];N=len(t);v=vertex.reshape(-1,3);f=outward(v,grid(rows,N),rr)
        uv=np.stack((np.broadcast_to(t[None],x.shape),np.broadcast_to(1-u,x.shape)),axis=-1).reshape(-1,2)
        obs=sample(cam.rgb,xy.reshape(-1,2)).reshape(*x.shape,3).astype("f4");m=np.median(obs.reshape(-1,3),axis=0)
        rgb=np.array([132,110,92])+(obs-m)*.73+((fiber-.37)*8)[:,:,None]
        im=Image.fromarray(rgb.clip(0,255).astype("u1")).resize((320,80),Image.Resampling.BICUBIC)
        surface(scene,registry,"Brow_"+side,v,f,pigment("Sculpted ash brow "+side,im,.80),"brow_"+side,uv)
        pivots["brow_"+side]=vertex[rows//2,N//2].tolist()


def make_mouth(scene,registry,curves):
    up=curves["lip_upper"];dn=curves["lip_lower"]
    xc=(up[0,0]+up[-1,0])*.5;hw=(up[-1,0]-up[0,0])*.5
    n=81;t=np.linspace(-1.17,1.17,n);xx=xc+t*hw;x=np.interp(xx,up[:,0],up[:,0])
    floor=np.interp(x,dn[:,0],dn[:,1]);front=np.interp(x,up[:,0],up[:,2]);z=front-.010
    rows=23;sy=np.linspace(-1.,1.,rows)[:,None];hscale=np.maximum(.09,(1-np.minimum(t*t,.99))**.60)
    y=floor[None]+(-.006+.019*sy)*hscale;zz=z[None]-.0085*(1-sy**2)*hscale
    a=np.stack((np.broadcast_to(xx,y.shape),y,zz),axis=-1).reshape(-1,3)
    f=outward(a,grid(rows,n),np.array([0,0,1]))
    surface(scene,registry,"Mouth_lining",a,f,color("Recessed oral clay",[78,33,33],.87),"head")
    for lower in (False,True):
        verts=[];faces=[];offs=0
        widths=[.0037,.0047,.0055,.0067,.0069,.0056,.0048,.0038] if not lower else [.0038,.0041,.0044,.0047,.0048,.0045,.0042,.0037]
        centers=np.cumsum(widths)-np.asarray(widths)/2;centers-=sum(widths)/2
        for i,(dx,ww) in enumerate(zip(centers,widths)):
            x0=xc+dx;h=np.interp(x0,up[:,0],up[:,1]);depth=np.interp(x0,up[:,0],up[:,2])
            side=abs(dx)/hw;ph=-.70*dx/hw
            m=trimesh.creation.icosphere(subdivisions=3);vv=np.array(m.vertices)
            vv=np.sign(vv)*np.abs(vv)**.58
            th=(.00335+.00055*(1-side)) if not lower else .0029
            vv*=np.array([ww*.54,th,.00155]);vv[:,0]*=(1+.060*vv[:,1]/th)
            R=np.array([[np.cos(ph),0,np.sin(ph)],[0,1,0],[-np.sin(ph),0,np.cos(ph)]])
            middle=h+(.00260+.00036*side if not lower else -.0078+.00012*side)
            vv=vv@R.T+[x0,middle,depth-(.0046+.0014*side+.0015*lower)]
            verts.append(vv);faces.append(m.faces+offs);offs+=len(vv)
        surface(scene,registry,("Lower" if lower else "Upper")+"_teeth",np.vstack(verts),np.vstack(faces),
                color("Matte warm ivory "+str(lower),[207,190,161] if lower else [222,207,182],.48),"jaw" if lower else "head")
    m=trimesh.creation.icosphere(subdivisions=3);u=np.asarray(m.vertices)
    center=np.array([xc,float(np.median(up[:,1]))-.0095,float(np.max(up[:,2]))-.014])
    vv=center+u*np.array([.0168,.0037,.010]);vv[:,1]-=.00052*np.exp(-(u[:,0]/.12)**2)*np.maximum(0,u[:,1])
    surface(scene,registry,"Tongue",vv,m.faces,color("Tongue clay",[155,89,84],.65),"jaw")


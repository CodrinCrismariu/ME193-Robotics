"""Compare the shipped neutral meshes in reference and held-out cameras, in the same framing."""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit import BASE,VIEWS,View,fit,similarity
from flame_fit import calculate
from flame_surface import raster
from build import sample,project

SCALE=.0092
SHIFT=np.array([.040,0,.129])
# Both versions get a camera from exactly the same rigid registration features.
CAMERA_IDS=[33,133,362,263,168,6,197,195,5,4]
ROWS=[("interview-17.15","Interview   |   fitted reference"),("lecture","Stevens lecture   |   fitted reference"),
      ("manifold","Tufts Now, opposite profile   |   fitted reference"),
      ("interview-04.99","Interview at 4.99 s   |   withheld frame"),("winter","Tufts alumni feature   |   withheld photograph")]
W,H=296,256
BG=np.uint8([42,49,52])


def register(view,model,ids):
    keep=np.isin(ids,CAMERA_IDS)
    pts=model[keep];observed=view.points[ids[keep]]
    r,s,t=similarity(pts,observed)
    def residual(v):
        m=Rotation.from_rotvec(v[:3]).as_matrix()
        return (np.exp(v[3])*pts@m[:2].T+v[4:6]-observed[:,:2]).ravel()
    ans=least_squares(residual,[*Rotation.from_matrix(r.T).as_rotvec(),np.log(s),*t[:2]],
                      loss="soft_l1",f_scale=.9,max_nfev=45).x
    view.cam=Rotation.from_rotvec(ans[:3]).as_matrix();view.scale=np.exp(ans[3]);view.shift=ans[4:6]
    errors=np.linalg.norm(view.project(model)[~keep]-view.points[ids[~keep],:2],axis=1)
    return float(np.median(errors)/np.linalg.norm(view.points[33,:2]-view.points[263,:2]))


def crop(view):
    p=view.points[:,:2]*[1,-1];eye=(p[33]+p[263])/2
    step=np.linalg.norm(p[263]-p[33])
    left=eye[0]-step*1.55;top=eye[1]-step*1.37
    return left,top,step*3.1/W


def colored_mesh(folder,view,roi):
    pack=np.load(folder/"head-rig.npz")
    xyz=((pack["vertex"]-SHIFT)/SCALE)[:,[1,2,0]].astype("f4")
    tri=pack["tri"].reshape(-1,3).astype("i4")
    xy=project(view,xyz);left,top,sc=roi
    xy=(xy-np.array([left,top]))/sc
    dep=(xyz@view.cam[2]).astype("f4")
    fid,bary,_=raster((2*xy).astype("f4"),tri,dep,2*W,2*H)
    valid=fid>=0
    uv=np.einsum("pk,pkc->pc",bary[valid],pack["uv"].reshape(-1,2)[tri[fid[valid]]])
    texture=cv2.cvtColor(cv2.imread(str(folder/"head-color.png")),cv2.COLOR_BGR2RGB)
    tx=np.c_[uv[:,0]*(texture.shape[1]-1),(1-uv[:,1])*(texture.shape[0]-1)]
    rgb=np.tile(BG,(2*H,2*W,1))
    rgb[valid]=np.uint8(np.clip(sample(texture,tx,cv2.INTER_CUBIC),0,255))
    return cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA),cv2.resize(valid.astype("f4"),(W,H),interpolation=cv2.INTER_AREA)>.5


def original(view,roi):
    y,x=np.indices((H,W),dtype="f4")
    l,t,s=roi
    return cv2.remap(view.rgb,l+(x+.5)*s,t+(y+.5)*s,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def font(size,bold=False):
    for p in (Path("C:/Windows/Fonts")/("segoeuib.ttf" if bold else "segoeui.ttf"),Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if p.exists():return ImageFont.truetype(str(p),size)
    return ImageFont.load_default()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--baseline",type=Path,default=BASE/"private/v1")
    ap.add_argument("--candidate",type=Path,default=BASE/"private/candidate")
    ap.add_argument("--out",type=Path,default=BASE.parents[1]/"runs/phrasing-review/likeness");a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    oldpoints,_,_,_,_=fit();flame,cams,primary,report=calculate()
    ids=flame.mp;base=oldpoints[ids];new=flame.embed(flame.local(primary))
    meta={r["name"]:r for r in json.loads((VIEWS/"views.json").read_text())}
    oldfit=json.loads((a.baseline/"fit.json").read_text())["fit_views"]
    assert all(n not in oldfit and n not in report["fit"] for n,_ in ROWS[-2:])
    hdr=76;rowh=H+30
    sheet=Image.new("RGB",(W*3+8,hdr+rowh*len(ROWS)+43),(244,244,239));d=ImageDraw.Draw(sheet)
    d.text((9,5),"Chris Rogers  /  multiview likeness comparison",font=font(22,True),fill=(28,41,45))
    for i,lab in enumerate(["Photographic reference","Earlier surface","Revised anatomical mesh"]):
        d.text((i*(W+4)+8,43),lab,font=font(16,True),fill=(28,41,45))
    results={}
    for j,(name,label) in enumerate(ROWS):
        view=View(meta[name]);roi=crop(view);y=hdr+j*rowh
        d.text((9,y+3),label,font=font(14),fill=(28,41,45));y+=27
        sheet.paste(Image.fromarray(original(view,roi)),(0,y))
        row={}
        for i,(pts,folder,tag) in enumerate([(base,a.baseline,"earlier"),(new,a.candidate,"revised")],1):
            error=register(view,pts,ids)
            rendered,mask=colored_mesh(folder,view,roi)
            l,t,sc=roi
            yy,xx=np.indices((H,W),dtype="f4")
            visible=cv2.remap(np.isin(view.labels,[1,3]).astype("uint8"),l+(xx+.5)*sc,t+(yy+.5)*sc,cv2.INTER_NEAREST)>0
            iod=np.linalg.norm(view.points[33,:2]-view.points[263,:2])
            use=t+(yy+.5)*sc<-view.points[152,1]-.12*iod
            overlap=np.sum(mask&visible&use)/max(1,np.sum((mask|visible)&use))
            row[tag]=dict(neutral_landmark_error=error,upper_head_silhouette_iou=float(overlap))
            sheet.paste(Image.fromarray(rendered),(i*(W+4),y))
        results[name]=row
    d.text((9,sheet.height-34),"Neutral geometry in each photo's camera. The professor is speaking or smiling in the withheld images.",font=font(14),fill=(48,59,61))
    sheet.save(a.out/"comparison.png")
    (a.out/"comparison.json").write_text(json.dumps({"camera_landmarks":CAMERA_IDS,"metric":"Median disjoint neutral facial landmark projection error divided by outer eye-corner distance; both versions use the same camera landmarks. The face remains neutral in each render. Silhouette IoU compares rendered head occupancy to segmented real face/hair above the chin, with the lowest 0.12 eye-width excluded.","observations":results},indent=2))
    print(a.out/"comparison.png",results,flush=True)

if __name__=="__main__":main()

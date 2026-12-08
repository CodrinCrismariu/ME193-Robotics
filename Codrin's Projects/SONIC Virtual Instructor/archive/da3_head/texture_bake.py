"""Bake full-resolution original artwork onto the exact DA3-Base surface using its nine measured cameras."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from da3_head.fetch import ROOT
from da3_head.fuse import project
from stylized.clay_fit import sample
from stylized.clay_surface import raster
from stylized.clay_views import CANDIDATE

BASE = ROOT / "assets/likeness/private/da3-head/base"
DEST = BASE / "fixed-uv"
EYES = {
    "left_eye": [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466],
    "right_eye": [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246],
}
OUTER_MOUTH = [61,40,37,0,267,270,291,321,314,17,84,91]


def smooth(lo, hi, values):
    x = np.clip((values - lo) / (hi - lo), 0, 1)
    return x*x*(3 - 2*x)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def hash_file(path):
    with path.open("rb") as opened:
        return hashlib.file_digest(opened, "sha256").hexdigest()


@dataclass
class Camera:
    name: str
    e: np.ndarray
    k: np.ndarray
    rgb: np.ndarray
    low: np.ndarray
    signed: np.ndarray
    zbuf: np.ndarray
    source_points: np.ndarray
    correction: np.ndarray | None = None
    profile_weight: np.ndarray | None = None

    def coords(self, positions):
        xy, z = project(positions, self.e, self.k)
        return xy.astype("f4"), z.astype("f4")

    def corrected(self, xy):
        if self.correction is None:
            return xy
        h, w = self.signed.shape
        return xy + sample(self.correction, xy * np.array([127/(w-1), 127/(h-1)], dtype="f4"))

    def visible(self, xy, z):
        front = sample(self.zbuf, xy, cv2.INTER_NEAREST)
        return (front > 0) * (1 - smooth(.0017, .0060, z - front))


PROFILE_PIXELS = {
    # Original 480 x 819 panels. These 2D source-image measurements locate the one visible
    # eyelid and mouth corner where a near-90-degree profile breaks automatic face detection.
    "clay-reverse-2": {
        263:(151,288), 362:(121,289), 386:(130,276), 374:(130,292),
        4:(18,353), 327:(88,361), 425:(112,367), 291:(135,415),
        13:(83,419), 152:(84,500),
    },
    "clay-right-2": {
        33:(319,282), 133:(347,280), 159:(337,269), 145:(338,285),
        4:(452,345), 98:(383,357), 205:(365,363), 61:(344,408),
        13:(396,411), 152:(390,485),
    },
}


def align_profile_contour(camera, geometry_mask, source_mask, screen_left, surface_landmarks):
    """Move the illustrated nose/philtrum/chin silhouette to the measured surface contour for material lookup."""
    h, w = geometry_mask.shape
    row = np.arange(h)
    def bounds(mask):
        filled = mask.any(axis=1)
        edge = np.argmax(mask, axis=1) if screen_left else w-1-np.argmax(mask[:,::-1], axis=1)
        return ndi.gaussian_filter1d(np.interp(row, row[filled], edge[filled]), 1.7)
    geo, obs = bounds(geometry_mask), bounds(source_mask)
    zone=(row>h*.36)&(row<h*.50)
    def nose_y(edge):
        value=edge if screen_left else -edge
        return float(row[zone & (value<=value[zone].min()+1.35)].mean())
    nose_hit,nose_art=nose_y(geo),nose_y(obs)
    gx,gy=np.meshgrid(np.linspace(0,w-1,128),np.linspace(0,h-1,128))
    border=np.interp(gy.ravel(),row,geo).reshape(gy.shape)
    depth=(gx-border) if screen_left else (border-gx)
    region=smooth(.19*h,.31*h,gy)*(1-smooth(.63*h,.68*h,gy))
    near=np.exp(-(np.maximum(0,depth)/(.24*w))**2)
    influence=(near*region).astype("f4")
    dy=(nose_art-nose_hit)*np.exp(-((gy-nose_hit)/(.17*h))**2)
    dx=np.interp((gy+dy).ravel(),row,obs).reshape(gy.shape)-border
    desired=np.stack((np.clip(dx,-18,18),dy),axis=-1).astype("f4")
    old=camera.correction if camera.correction is not None else np.zeros_like(desired)
    camera.correction=old*(1-influence[...,None])+desired*influence[...,None]
    camera.profile_weight=influence
    controls=PROFILE_PIXELS[camera.name]
    ids=list(controls);xy,_=camera.coords(surface_landmarks[ids])
    source=np.asarray([controls[i] for i in ids],dtype="f4")
    gaps=source-camera.corrected(xy)
    # Pin samples on the observed face outline, the back of the skull and exterior image.
    # Only the local source-color lookup changes; the 3D landmark/triangle anchors are fixed.
    along=np.array([.22,.28,.32,.36,.455,.48,.55,.57,.64])*h
    at_edge=np.column_stack((np.interp(along,row,geo),along))
    pins=np.vstack((at_edge,[[0,0],[w,0],[0,h],[w,h],[w*.5,h*.16],[w*.5,h*.74],[w*.52,h*.43],
                            [w*.67 if screen_left else w*.33,h*.38]]))
    support=np.vstack((xy,pins));deltas=np.vstack((gaps,np.zeros((len(pins),2))))
    map_to_camera=RBFInterpolator(support/w,deltas,smoothing=.000018,kernel="thin_plate_spline")
    local=map_to_camera(np.c_[gx.ravel(),gy.ravel()]/w).reshape(128,128,2)
    camera.correction+=np.clip(local,-48,48).astype("f4")
    final=source-camera.corrected(xy)
    return {"source_nose_row":nose_art,"mesh_nose_row":nose_hit,"measured_profile_feature_controls":ids,
            "profile_feature_rmse_before":float(np.sqrt(np.mean(gaps*gaps))),"profile_feature_rmse_after":float(np.sqrt(np.mean(final*final))),
            "median_contour_gap_before_pixels":float(np.median(np.abs(obs[zone]-geo[zone])))}


def make_camera_data(data, v, f, align_profiles=False):
    cameras = []
    front_pins = None
    pin_faces = None
    pin_bary = None
    records = []
    for i, name in enumerate(data["names"]):
        name = str(name)
        src = np.load(CANDIDATE / "views" / (name + ".npz"))
        rgb = src["rgb"]
        h, w = rgb.shape[:2]
        keep = (src["labels"] > 0) & (np.indices((h,w))[0] < .724*h)
        nearest = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True)
        clean = np.ascontiguousarray(rgb[tuple(nearest)])
        signed = (ndi.distance_transform_edt(keep)-ndi.distance_transform_edt(~keep)).astype("f4")
        affine = np.vstack((data["pixel_from_sheet"][i], [0,0,1]))
        k = (np.linalg.inv(affine) @ data["K"][i]).astype("f4")
        e = data["E"][i]
        pix, z = project(v, e, k)
        ids, bary, neg_z = raster(pix.astype("f4"), f, (-z).astype("f4"), w, h)
        zbuf = np.where(ids>=0, -neg_z, 0).astype("f4")
        cam = Camera(name, e, k, clean, cv2.GaussianBlur(clean.astype("f4"), (0,0), 5.0), signed,
                     zbuf, src["points"][:,:2].astype("f4"))
        num = 0; rmse0 = None; rmse1 = None
        if i == 0:
            if len(cam.source_points) != 468:
                raise ValueError("Expected 468 frontal design landmarks")
            ix = np.rint(cam.source_points).astype(int)
            x = ix[:,0].clip(0,w-1); y = ix[:,1].clip(0,h-1)
            misses = ids[y,x] < 0
            if misses.any():
                hit = ndi.distance_transform_edt(ids<0, return_distances=False, return_indices=True)
                yy, xx = hit[:,y[misses],x[misses]]
                y[misses] = yy; x[misses] = xx
            pin_faces = ids[y,x]
            raw = bary[y,x].astype("f8") / z[f[pin_faces]]
            pin_bary = (raw/raw.sum(axis=1,keepdims=True)).astype("f4")
            front_pins = np.einsum("nk,nkj->nj", pin_bary, v[f[pin_faces]]).astype("f4")
        elif len(cam.source_points) == 468:
            points, depth = cam.coords(front_pins)
            visible = cam.visible(points, depth) > .75
            # The site labels for far-side eyelids are unreliable in a profile. Keep frontal surface hits with plausible residuals.
            errors = cam.source_points - points
            lengths = np.linalg.norm(errors,axis=1)
            valid = visible & (lengths < min(48, max(13, np.quantile(lengths[visible], .90)))) if visible.any() else visible
            select = np.flatnonzero(valid)[::2]
            if len(select) >= 18:
                anchors = np.array([[0,0],[w,0],[0,h],[w,h],[w*.5,0],[0,h*.45],[w,h*.45],[w*.5,h*.85]])
                known = np.vstack((points[select],anchors))
                shifts = np.vstack((errors[select],np.zeros((len(anchors),2))))
                warp = RBFInterpolator(known/w, shifts, smoothing=.00015, kernel="thin_plate_spline")
                gx, gy = np.meshgrid(np.linspace(0,w-1,128),np.linspace(0,h-1,128))
                cam.correction = np.clip(warp(np.c_[gx.ravel(),gy.ravel()]/w).reshape(128,128,2),-34,34).astype("f4")
                num = len(select)
                rmse0 = float(np.sqrt(np.mean(errors[select]**2)))
                rmse1 = float(np.sqrt(np.mean((cam.corrected(points[select])-cam.source_points[select])**2)))
        profile_stats=None
        if align_profiles and name in {"clay-reverse-2","clay-right-2"}:
            profile_stats=align_profile_contour(cam,ids>=0,keep,name=="clay-reverse-2",front_pins)
        records.append({"profile_alignment":profile_stats,"input":name,"original_pixels":[w,h],"input_observed_lm":len(cam.source_points),
                        "visible_registration_controls":num,"rmse_before":rmse0,"rmse_after":rmse1})
        cameras.append(cam)
    return cameras, front_pins, pin_faces, pin_bary, records


def region_masks(front):
    lm = np.rint(front.source_points).astype("i4"); shape = front.signed.shape
    def polygon(indices, expand, blur):
        mask = np.zeros(shape,"u1")
        p = lm[indices] if indices is not None else cv2.convexHull(lm)
        cv2.fillPoly(mask,[p],255)
        if expand:
            diameter=2*expand+1
            mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter)))
        return cv2.GaussianBlur(mask.astype("f4")/255,(0,0),blur)
    face=polygon(None,3,10)
    eye_regions={name:polygon(ring,0,1.3) for name,ring in EYES.items()}
    detail=np.maximum.reduce([polygon(ring,10,6) for ring in [*EYES.values(),OUTER_MOUTH]])
    return face,detail,eye_regions


def blend(points, normal, fallback, cameras, center, protection):
    length=len(points);radial=unit(points-center);up=smooth(.28,.86,radial[:,1])
    face,detail,_=protection
    low_total=fallback.astype("f4")*.0006;weight=np.full(length,.0006,"f4")
    fine_total=np.zeros_like(low_total);fine_w=np.zeros(length,"f4")
    max_w=np.zeros(length,"f4");dominant=np.zeros(length,"u1")
    front_color=None;face_lock=None;front_detail=None;side_priority=np.zeros(length,"f4")
    for i,cam in enumerate(cameras):
        xy,z=cam.coords(points);uv=cam.corrected(xy);visibility=cam.visible(xy,z)
        origin=-cam.e[:3,:3].T@cam.e[:3,3]
        view=unit(origin-points)
        facing=np.maximum(0,np.einsum("ij,ij->i",normal,view))
        broad=np.maximum(0,np.einsum("ij,ij->i",radial,view))
        angle=.77*facing+.23*broad
        silhouette=sample(cam.signed,uv)
        w=angle**5.5*visibility*smooth(-2.5,5.0,silhouette)
        if i==0:
            w*=1+6.2*smooth(.03,.86,radial[:,2])*(1-.79*up)
        if cam.profile_weight is not None:
            h,wid=cam.signed.shape
            face_side=sample(cam.profile_weight,xy*np.array([127/(wid-1),127/(h-1)],"f4"))
            priority=face_side*smooth(.22,.82,facing)*visibility*smooth(-1,3,silhouette)
            w*=1+26*priority
            side_priority=np.maximum(side_priority,priority)
        if "crown" in cam.name:
            w*=.08+3.25*up**1.65
        base=sample(cam.low,uv);color=sample(cam.rgb,uv,cv2.INTER_CUBIC).astype("f4")
        low_total+=w[:,None]*base;weight+=w
        detail_weight=w*w;fine_total+=(color-base)*detail_weight[:,None];fine_w+=detail_weight
        best=w>max_w;max_w[best]=w[best];dominant[best]=i+1
        if i==0:
            front_color=color
            # An image-anchored facial region protects the single frontal pair of pupils and mouth from ghosting.
            front_detail=sample(detail,uv)
            primary=np.maximum(.96*sample(face,uv),front_detail)
            face_lock=(primary*visibility*smooth(-.03,.40,facing+.16*broad)*
                       smooth(-.06,.33,radial[:,2])*smooth(-4,2,silhouette))
    result=low_total/weight[:,None]+fine_total/np.maximum(fine_w[:,None],1e-8)
    face_lock*=1-.95*side_priority*(1-.86*front_detail)
    result=result*(1-face_lock[:,None])+front_color*face_lock[:,None]
    return np.clip(result,0,255).astype("u1"),dominant


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--size",type=int,default=3072)
    p.add_argument("--blender",type=Path,default=ROOT/"assets/tools/blender-4.5.3-windows-x64/blender.exe")
    p.add_argument("--profile-aligned",action="store_true",help="Register the two recorded facial outlines before baking")
    a=p.parse_args()
    dest=DEST/"profile-aligned" if a.profile_aligned else DEST
    dest.mkdir(exist_ok=True,parents=True)
    canonical=BASE/"da3-aligned.glb";sha=hash_file(canonical)
    mesh=trimesh.load_mesh(BASE/"da3-aligned-native.ply",process=False)
    v=np.array(mesh.vertices,"f4");f=np.array(mesh.faces,"i4");n=np.array(mesh.vertex_normals,"f4")
    orig=mesh.visual.vertex_colors[:,:3].astype("f4")
    np.savez_compressed(DEST/"surface-for-uv.npz",vertices=v,faces=f)
    uv_path=DEST/"corner-unwrapping.npz"
    if not uv_path.exists():
        subprocess.run([str(a.blender),"-b","--factory-startup","-t","2","-P",str(Path(__file__).with_name("unwrap_texture.py")),
                        "--",str(DEST)],check=True)
    with np.load(uv_path) as unwrapped:
        if not np.array_equal(unwrapped["faces"],f):
            raise ValueError("The UV chart triangles differ from the original mesh")
        face_uv=unwrapped["face_uv"]
    cameras,pins,pin_faces,pin_bary,records=make_camera_data(np.load(BASE/"inputs-448.npz"),v,f,a.profile_aligned)
    center=(v.max(0)+v.min(0))*.5
    protections=region_masks(cameras[0])
    print("source cameras",[(r["input"],r["visible_registration_controls"]) for r in records],flush=True)
    packed=np.stack((f.ravel(),np.rint(face_uv[...,0].ravel()*1e7),np.rint(face_uv[...,1].ravel()*1e7)),axis=1).astype("i8")
    unique,inv=np.unique(packed,axis=0,return_inverse=True)
    original=unique[:,0].astype("i4");uv=unique[:,1:].astype("f4")/1e7;seam_faces=inv.reshape(-1,3).astype("i4")
    size=a.size;tp=(uv*[size-1,1-size]+[0,size-1]).astype("f4")
    ids,bary,_=raster(tp,seam_faces,np.ones(len(uv),"f4"),size,size)
    yy,xx=np.where(ids>=0);image=np.zeros((size,size,3),"u1");counts=np.zeros(len(cameras)+1,"i8")
    for start in range(0,len(yy),100000):
        yc=yy[start:start+100000];xc=xx[start:start+100000];t=f[ids[yc,xc]];b=bary[yc,xc]
        def lerp(x):return np.einsum("nk,nkj->nj",b,x[t])
        rgb,which=blend(lerp(v),unit(lerp(n)),lerp(orig),cameras,center,protections)
        image[yc,xc]=rgb;counts+=np.bincount(which,minlength=len(cameras)+1)
    print("covered atlas texels",int(counts.sum()),flush=True)
    near=ndi.distance_transform_edt(ids<0,return_distances=False,return_indices=True)
    atlas=Image.fromarray(image[tuple(near)],"RGB");atlas.save(dest/"clay-source-color.png")
    out=trimesh.Trimesh(v[original],seam_faces,process=False,vertex_normals=n[original],
        visual=TextureVisuals(uv=uv,material=PBRMaterial(baseColorTexture=atlas,baseColorFactor=[255]*4,
            metallicFactor=0.0,roughnessFactor=.95,doubleSided=False)))
    output=dest/"da3-base-textured.glb";out.export(output)
    vertex_colors,_=blend(v,n,orig,cameras,center,protections)
    front=cameras[0];px,z=front.coords(v);visible=front.visible(px,z)
    eye_masks={name:visible*sample(img,px) for name,img in protections[2].items()}
    np.savez_compressed(dest/"surface-registration.npz",vertices_gltf=v,faces=f,original_vertex=original,
                        seam_faces=seam_faces,uv=uv,face_uv=face_uv,color_rgb=vertex_colors,
                        mp_landmarks_gltf=pins,landmark_face_indices=pin_faces,landmark_face_barycentric=pin_bary,**eye_masks)
    imported=trimesh.load_mesh(output,process=False)
    max_d=float(np.abs(imported.vertices[imported.faces]-v[f]).max())
    max_uv=float(np.abs(imported.visual.uv[imported.faces]-face_uv).max())
    assert max_d==0 and max_uv<3e-7 and np.array_equal(original[imported.faces],f) and hash_file(canonical)==sha
    assert mesh.is_winding_consistent and mesh.volume>0 and abs(imported.volume-mesh.volume)<1e-9
    assert np.array_equal(np.asarray(imported.visual.material.baseColorTexture.convert("RGB")),np.asarray(atlas))
    assert np.allclose(pins,np.einsum("nk,nkj->nj",pin_bary,v[f[pin_faces]]),atol=1e-7)
    summary={"profile_contours_registered":a.profile_aligned,"canonical_sha256":sha,"textured_sha256":hash_file(output),"source_views":records,"withheld_used":False,
             "texture_size":size,"covered_uv_texels":int(counts.sum()),"texels_by_dominant_source":counts.tolist(),
             "original_vertices":len(v),"uv_seam_vertex_entries":len(original),"triangles":len(f),
             "maximum_triangle_corner_position_delta":max_d,"maximum_uv_corner_delta":max_uv,
             "safe_existing_geometry":True,"signed_volume":float(imported.volume),"surface_face_landmarks":len(pins)}
    (dest/"bake-validation.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(summary,flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(2):main()


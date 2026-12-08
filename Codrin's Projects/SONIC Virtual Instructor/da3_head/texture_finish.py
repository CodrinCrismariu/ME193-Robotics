"""Combine frontal and lateral source registrations once in UV space on the verified, unchanged DA3 mesh."""
import json
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from da3_head.fuse import project
from da3_head.texture_bake import BASE,DEST,hash_file,smooth,unit
from stylized.clay_surface import raster


def main():
    folder=DEST/"final";folder.mkdir(exist_ok=True)
    profile=DEST/"profile-aligned"
    primary=np.array(Image.open(DEST/"clay-source-color.png").convert("RGB"))
    lateral=np.array(Image.open(profile/"clay-source-color.png").convert("RGB"))
    data=np.load(BASE/"inputs-448.npz");e,k=data["E"][0],data["K"][0]
    src=trimesh.load_mesh(BASE/"da3-aligned-native.ply",process=False)
    v=np.asarray(src.vertices,"f4");f=np.asarray(src.faces,"i4");n=np.asarray(src.vertex_normals,"f4")
    with np.load(DEST/"surface-registration.npz") as a:register={name:a[name] for name in a.files}
    with np.load(profile/"surface-registration.npz") as b:
        assert np.array_equal(register["faces"],b["faces"])
        assert np.array_equal(register["uv"],b["uv"])
        vertex_secondary=b["color_rgb"]
    original=register["original_vertex"];uv=register["uv"];faces=register["seam_faces"]
    assert np.array_equal(original[faces],f) and np.array_equal(v,register["vertices_gltf"])
    size=primary.shape[0];assert primary.shape==lateral.shape==(size,size,3)
    xy,z=project(v,e,k);screen=data["rgb"].shape[1]
    _,_,depth=raster(xy.astype("f4"),f,(-z).astype("f4"),screen,screen)
    center=-e[:3,:3].T@e[:3,3]

    def angle_weight(positions,normals):
        pix,z=project(positions,e,k)
        ix=np.rint(pix[:,0]).astype("i4").clip(0,screen-1)
        iy=np.rint(pix[:,1]).astype("i4").clip(0,screen-1)
        hit=-depth[iy,ix]
        vis=(hit<10)*(1-smooth(.0017,.006,z-hit))
        front=np.einsum("ij,ij->i",normals,unit(center-positions))
        side=np.maximum(abs(normals[:,0]),1-vis)
        # Preserve sharp forward-facing painted features. Use the side registration on
        # the oblique, grazing and front-occluded surfaces that actually wrap around the head.
        return (1-smooth(.17,.72,front))*smooth(.12,.76,side)

    tp=(uv*[size-1,1-size]+[0,size-1]).astype("f4")
    ids,bary,_=raster(tp,faces,np.ones(len(uv),"f4"),size,size)
    yy,xx=np.where(ids>=0);paint=np.zeros_like(primary);sum_w=0.
    for start in range(0,len(yy),120000):
        y=yy[start:start+120000];x=xx[start:start+120000]
        tri=f[ids[y,x]];b=bary[y,x]
        xyz=np.einsum("nk,nkj->nj",b,v[tri])
        normal=unit(np.einsum("nk,nkj->nj",b,n[tri]))
        weight=angle_weight(xyz,normal)[:,None];sum_w+=float(weight.sum())
        paint[y,x]=np.rint(primary[y,x]*(1-weight)+lateral[y,x]*weight).astype("u1")
    nearest=ndi.distance_transform_edt(ids<0,return_distances=False,return_indices=True)
    atlas=Image.fromarray(paint[tuple(nearest)],"RGB");atlas.save(folder/"clay-source-color.png")
    w=angle_weight(v,n)[:,None]
    register["color_rgb"]=np.rint(register["color_rgb"]*(1-w)+vertex_secondary*w).astype("u1")
    np.savez_compressed(folder/"surface-registration.npz",**register)
    mesh=trimesh.Trimesh(v[original],faces,process=False,vertex_normals=n[original],visual=TextureVisuals(
        uv=uv,material=PBRMaterial(baseColorTexture=atlas,baseColorFactor=[255]*4,metallicFactor=0,roughnessFactor=.95,doubleSided=False)))
    output=folder/"da3-base-textured.glb";mesh.export(output)
    loaded=trimesh.load_mesh(output,process=False)
    delta=float(np.abs(loaded.vertices[loaded.faces]-v[f]).max())
    udelta=float(np.abs(loaded.visual.uv[loaded.faces]-register["face_uv"]).max())
    assert delta==0 and udelta<3e-7 and np.array_equal(original[loaded.faces],f)
    assert np.array_equal(np.asarray(atlas),np.asarray(loaded.visual.material.baseColorTexture.convert("RGB")))
    assert abs(src.volume-loaded.volume)<1e-9 and src.is_watertight and src.is_winding_consistent and src.volume>0
    meta=json.loads((profile/"bake-validation.json").read_text())
    assert hash_file(BASE/"da3-aligned.glb")==meta["canonical_sha256"]
    meta.update({"method":"Fixed orientation-based UV bake of the frontal and two profile-specific registrations",
                 "textured_sha256":hash_file(output),"frontal_candidate_sha256":hash_file(DEST/"da3-base-textured.glb"),
                 "profile_candidate_sha256":hash_file(profile/"da3-base-textured.glb"),
                 "mean_profile_registration_weight_across_covered_texels":sum_w/len(yy),
                 "maximum_triangle_corner_position_delta":delta,"maximum_uv_corner_delta":udelta})
    (folder/"bake-validation.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(output,meta["textured_sha256"],len(v),len(f),delta,udelta,flush=True)


if __name__=="__main__":
    with threadpool_limits(2):main()


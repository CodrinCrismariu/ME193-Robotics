"""Check the exact neutral face package, including the 65 real upper/lower mouth correspondences."""
import hashlib
import json
import struct
from io import BytesIO
import numpy as np
from PIL import Image
from character.clay_portrait.face_fit import OUT


def run():
    binary=(OUT/"face.glb").read_bytes()
    ls=struct.unpack_from("<I",binary,12)[0];doc=json.loads(binary[20:20+ls]);data=binary[28+ls:]
    def bv(i):
        view=doc["bufferViews"][i];offset=view.get("byteOffset",0)
        return memoryview(data)[offset:offset+view["byteLength"]]
    def attr(i):
        a=doc["accessors"][i];dt={5126:"<f4",5125:"<u4",5123:"<u2",5121:"u1"}[a["componentType"]]
        cols={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[a["type"]]
        return np.frombuffer(bv(a["bufferView"]),dtype=dt,count=cols*a["count"],offset=a.get("byteOffset",0)).reshape(-1,cols)
    parts=json.loads((OUT/"parts.json").read_text())
    meshes={m["name"]:m["primitives"][0] for m in doc["meshes"]}
    assert set(meshes)=={a["name"] for a in parts["parts"]}
    reg=np.load(OUT/"face-registration.npz");skin=meshes["Skin"];at=skin["attributes"]
    v=attr(at["POSITION"]);f=attr(skin["indices"]).reshape(-1,3);w=reg["weights"]
    assert np.array_equal(f,reg["skin_faces"]) and np.array_equal(v,reg["skin_positions"].astype("f4"))
    assert np.isfinite(w).all() and np.all(w>=0) and abs(w.sum(1)-1).max()<1.e-5
    n=attr(at["NORMAL"]);t=attr(at["TANGENT"]);dot=np.einsum("ij,ij->i",n,t[:,:3])
    assert np.max(abs(dot))<.002 and set(np.unique(t[:,3])).issubset({-1,1})
    mat=doc["materials"][skin["material"]];diff=mat["pbrMetallicRoughness"]["baseColorTexture"];norm=mat["normalTexture"]
    for handle,filename in ((diff,"skin-color.png"),(norm,"skin-normal.png")):
        img=doc["images"][doc["textures"][handle["index"]]["source"]]
        im=np.asarray(Image.open(BytesIO(bv(img["bufferView"]))).convert("RGB"))
        assert np.array_equal(im,np.asarray(Image.open(OUT/filename).convert("RGB")))
    lookup={a["name"]:a["binding"] for a in parts["parts"]}
    for side in ("left","right"):
        for name in ("Iris","Pupil","Sclera","Corneal_glint"):
            assert lookup[name+"_"+side]=="eye_"+side
        assert lookup["Lid_upper_"+side]=="upper_"+side and lookup["Lid_lower_"+side]=="lower_"+side
    assert lookup["Lower_teeth"]==lookup["Tongue"]=="jaw" and lookup["Upper_teeth"]=="head"
    curve=[]
    for name in ("lip_upper","lip_lower"):
        fi=reg[name+"_face_ids"];bc=reg[name+"_barycentric"]
        point=np.einsum("ij,ijk->ik",bc,v[f[fi]])
        assert len(point)==65 and np.max(abs(point-reg[name]))<.000001
        curve.append(point)
    delta=curve[0]-curve[1];median=float(1000*np.median(np.linalg.norm(delta[6:-6],axis=1)))
    assert .02<median<.50 and np.all(reg["lip_upper_face_ids"]!=reg["lip_lower_face_ids"])
    output={"file":"face.glb","sha256":hashlib.sha256(binary).hexdigest(),"bytes":len(binary),"separate_meshes":len(meshes),
        "raw_skin_triangles":len(f),"raw_skin_uv_seam_vertices":len(v),"all_parts_triangles":sum(doc["accessors"][p["indices"]]["count"]//3 for p in meshes.values()),
        "matched_rim_samples_on_each_lip":65,"neutral_center_53_pairs_median_mm":median,
        "original_fixed_color_and_normal_pixels_identical":True,"normal_texture_strength":norm.get("scale",1.),
        "max_abs_tangent_dot_normal":float(np.abs(dot).max()),"weights_sum_error":float(abs(w.sum(1)-1).max()),
        "checked_frame":"native metres, +Y up, +Z forward; actual source GLB accessors"}
    (OUT/"face-validation.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(output,flush=True)


if __name__=="__main__":run()


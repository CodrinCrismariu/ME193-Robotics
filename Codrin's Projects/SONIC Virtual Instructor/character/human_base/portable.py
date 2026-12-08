"""Build an orbitable glTF of the evaluated native artist model, optionally with its measured performance."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from character.export_instructor import BinaryScene, tangent_basis


# Blender x right / z up / -y forward, glTF x right / y up / z forward.
AXIS=np.array([[1,0,0],[0,0,1],[0,-1,0]],"f4")


class Professor:
    def __init__(self,capture,target,animate):
        self.cache=capture
        self.info=json.loads((capture/"capture.json").read_text(encoding="utf8"))
        self.maps=Path(self.info["materials_folder"])
        if not self.maps.is_absolute():self.maps=capture/self.maps
        self.target=target
        self.animate=animate
        self.scene=BinaryScene()
        d=self.scene.doc;d.pop("skins");d.pop("animations")
        d["asset"]["generator"]="ME193 | evaluated Vincent character"
        d["asset"]["copyright"]="Based on Vincent © Blender Foundation / Blender Cloud, CC BY 4.0"
        d["asset"]["extras"]=dict(source="https://studio.blender.org/characters/vincent/v1/",
            license="https://creativecommons.org/licenses/by/4.0/",
            changes="Native instructor face sculpt, painted clay materials, wardrobe, and performance adaptation.")
        d["scenes"][0]["name"]="Professor";d["nodes"][0]["name"]="Professor"
        self.images={};self.materials={};self.errors={}
        if animate:
            self.animation=dict(name=self.info.get("action") or "Professor teaching performance",channels=[],samplers=[])
            d["animations"]=[self.animation]
            seconds=(np.asarray(self.info["frames"])-self.info["frames"][0])/self.info["fps"]
            self.time=self.scene.accessor(seconds,"SCALAR",bounds=True)

    def texture(self,file):
        if file not in self.images:
            index=len(self.scene.doc["images"]);contents=(self.maps/file).read_bytes()
            if file.endswith("-vincent_eyeball-color.png"):
                # Vincent's production corneal shader darkens the brown optical layer.
                # Translate the fitted iris-only channel response with the original
                # procedural fibres, sclera, pupils and independent left/right UVs intact.
                rgb=np.asarray(Image.open(BytesIO(contents)).convert("RGB"),"f4")
                saturation=(rgb[:,:,0]-rgb[:,:,2])/np.maximum(rgb[:,:,0],1.)
                t=np.clip((saturation-.13)/.19,0.,1.)
                influence=(t*t*(3.-2.*t))[:,:,None]
                corrected=rgb*(1.-influence*np.array([.24,.38,.49],"f4"))
                buf=BytesIO();Image.fromarray(np.rint(corrected).clip(0,255).astype("u1")).save(buf,format="PNG")
                contents=buf.getvalue()
            self.scene.doc["images"].append(dict(name=Path(file).stem,mimeType="image/png",bufferView=self.scene.view(contents)))
            self.scene.doc["textures"].append(dict(sampler=0,source=index));self.images[file]=index
        return dict(index=self.images[file])

    def material(self,item):
        key=json.dumps(item,sort_keys=True)
        if key in self.materials:return self.materials[key]
        pbr=dict(metallicFactor=item["metallic"],roughnessFactor=item["roughness"])
        m=dict(name=item["name"],pbrMetallicRoughness=pbr,doubleSided=False)
        if "color_map" in item:pbr["baseColorTexture"]=self.texture(item["color_map"])
        else:pbr["baseColorFactor"]=item["color"]
        if "normal_map" in item:m["normalTexture"]=self.texture(item["normal_map"])
        if item["name"]=="vincent_eyeball":
            # The donor's translucent corneal shell is separate. Preserve the baked
            # procedural iris underneath a small specular response from the orbital surface.
            pbr["roughnessFactor"]=.24
            m["extensions"]={"KHR_materials_specular":{"specularFactor":.24}}
            self.scene.doc["extensionsUsed"]=["KHR_materials_specular"]
        ix=len(self.scene.doc["materials"]);self.scene.doc["materials"].append(m);self.materials[key]=ix
        return ix

    def channel(self,node,path,values,type):
        ix=len(self.animation["samplers"])
        acc=self.scene.accessor(values,type)
        self.animation["samplers"].append(dict(input=self.time,output=acc,interpolation="LINEAR"))
        self.animation["channels"].append(dict(sampler=ix,target=dict(node=node,path=path)))

    def segment(self,label,source,frame_data,face_ids,material):
        origin=source["tri"][face_ids].ravel();loops=source["loop"][face_ids].ravel()
        samples,unique_id=np.unique(origin,return_inverse=True)
        uv=source["uv"][loops].copy();uv[:,1]=1-uv[:,1]
        original_normals=source["normal"][loops]
        # glTF indexes each UV and normal together with its vertex. Keep native corner discontinuities.
        key=np.column_stack((unique_id,np.rint(uv*1.e6).astype("i4"),np.rint(original_normals*1.e5).astype("i4")))
        _,first,inverse=np.unique(key,axis=0,return_index=True,return_inverse=True)
        ids=unique_id[first]
        tri=inverse.reshape(-1,3)
        base=source["base"][samples].astype("f4")
        center=base.mean(0,dtype=np.float64).astype("f4")
        positions=(base[ids]-center)@AXIS.T
        normals=original_normals[first]@AXIS.T; uv=uv[first]
        basis=[]
        if frame_data is not None:
            from character.human_base.portable_motion import decompose,normal_modes
            native=frame_data[:,samples,:]
            translations,rotation,weights,basis,errors=decompose(native)
            self.errors[label]=errors
            if len(basis):
                normal_fit=normal_modes(native,unique_id.reshape(-1,3),rotation,weights)
                # Blender, Filament and some importers constrain morph controls to [0,1].
                # Shift the reference and scale each axis once so signed PCA travels transfer exactly.
                minimum=weights.min(0);extent=np.maximum(np.ptp(weights,axis=0),1.e-9)
                positions+=(np.einsum("r,rni->ni",minimum,basis)[ids])@AXIS.T
                normals+=(np.einsum("r,rni->ni",minimum,normal_fit)[ids])@AXIS.T
                normal_length=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-7)
                normals/=normal_length
                basis*=extent[:,None,None];normal_fit*=extent[:,None,None]
                weights=np.clip((weights-minimum)/extent,0.,1.)
        acc=self.scene.accessor
        attrs=dict(POSITION=acc(positions,"VEC3",target=34962,bounds=True),NORMAL=acc(normals,"VEC3",target=34962),
                   TEXCOORD_0=acc(uv,"VEC2",target=34962))
        if "normalTexture" in self.scene.doc["materials"][material]:
            attrs["TANGENT"]=acc(tangent_basis(positions,tri,uv,normals),"VEC4",target=34962)
        primitive=dict(attributes=attrs,indices=acc(tri.ravel(),"SCALAR","<u4" if len(ids)>65535 else "<u2",34963),material=material)
        mesh=dict(name=label,primitives=[primitive])
        node=dict(name=label,mesh=len(self.scene.doc["meshes"]),translation=(center@AXIS.T).tolist())
        i=len(self.scene.doc["nodes"]);self.scene.doc["nodes"].append(node);self.scene.doc["nodes"][0]["children"].append(i)
        self.scene.doc["meshes"].append(mesh)
        if frame_data is None:
            return samples[ids], loops[first]
        if np.ptp(translations,axis=0).max()>1.e-5:
            self.channel(i,"translation",translations@AXIS.T,"VEC3")
        rot=Rotation.from_matrix(AXIS@rotation@AXIS.T).as_quat()
        for j in range(1,len(rot)):
            if np.dot(rot[j],rot[j-1])<0:rot[j]*=-1
        if np.ptp(rot,axis=0).max()>1.e-5:self.channel(i,"rotation",rot,"VEC4")
        if len(basis):
            targets=[]
            for b,dn in zip(basis,normal_fit):
                local=b[ids]@AXIS.T
                targets.append(dict(POSITION=acc(local,"VEC3",target=34962,bounds=True),
                                    NORMAL=acc((dn[ids]@AXIS.T)/normal_length,"VEC3",target=34962)))
            primitive["targets"]=targets
            mesh["weights"]=weights[0].tolist()
            mesh["extras"]={"targetNames":["Measured deformation %02d"%(j+1) for j in range(len(targets))]}
            self.channel(i,"weights",weights.ravel(),"SCALAR")
        print(label,len(positions),errors["modes"],errors["rms_mm"],flush=True)

    def build(self):
        for name,part in self.info["sources"].items():
            with np.load(self.cache/(name+".npz")) as store:
                surface={k:store[k] for k in store.files}
            frames=np.load(self.cache/(name+"-frames.npy"),mmap_mode="r") if self.animate else None
            for slot,material in part["materials"].items():
                mask=np.flatnonzero(surface["material"]==int(slot))
                index=self.material(material);label=name+" / "+material["name"]
                self.segment(label,surface,frames,mask,index)
        if self.animate and not self.animation["channels"]:raise ValueError("The source had no motion")
        self.target.parent.mkdir(parents=True,exist_ok=True)
        self.scene.save(self.target)
        report={"source":self.info["file"],"source_sha256":self.info["source_sha256"],"meshes":len(self.scene.doc["meshes"]),
                "images":len(self.images),"animated":self.animate,"frames":len(self.info["frames"]),
                "duration_s":(len(self.info["frames"])-1)/self.info["fps"],"deformation_error":self.errors}
        self.target.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("capture",type=Path);p.add_argument("output",type=Path);p.add_argument("--animate",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=3):
        Professor(a.capture,a.output,a.animate).build()


if __name__=="__main__":main()

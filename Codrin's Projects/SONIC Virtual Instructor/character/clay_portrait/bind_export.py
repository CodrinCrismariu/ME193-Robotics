"""Embed the authored geometry and original PBR pigment of the speaking clay portrait."""
from copy import deepcopy
import numpy as np
from character.clay_portrait.bind import RIG, rig_info

def portable_skin(scene,model,skin,bind):
    name=model.skin(skin).name
    record=rig_info()
    part=next(p for p in record["parts"] if p["name"]==name)
    names=record["bone_names"]
    with np.load(RIG/(name+".npz"),allow_pickle=False) as src:
        head=bind[model.body("instructor_head").id]
        points=src["vertices"]@head[:3,:3].T+head[:3,3]
        normals=src["normals"]@head[:3,:3].T if "normals" in src else None
        weights=src["weights"];columns=np.argsort(-weights,axis=1,kind="stable")
        count=np.count_nonzero(weights>0,axis=1).max()
        columns=columns[:,:count];w=np.take_along_axis(weights,columns,axis=1)
        bodies=np.array([model.body(n).id-1 for n in names])
        ids=np.where(w>0,bodies[columns],0);padding=((0,0),(0,(-count)%4))
        mat=deepcopy(part["appearance"]);mat["name"]=name+"_material"
        pbr=mat.setdefault("pbrMetallicRoughness",{})
        tex=part["source_texture"]
        if tex:
            if tex not in scene.native_textures:
                data=(RIG/tex).read_bytes()
                ix=len(scene.doc["textures"])
                scene.doc["textures"].append(dict(source=len(scene.doc["images"]),sampler=0))
                scene.doc["images"].append(dict(name=part["source_node"]+" pigment",mimeType=part["texture_mime"],
                                                bufferView=scene.view(data)))
                scene.native_textures[tex]=ix
            ix=scene.native_textures[tex]
            pbr["baseColorTexture"]=dict(index=ix)
        from character.clay_portrait.surface_material import apply_detail
        apply_detail(scene,mat,part["source_node"])
        for ext in mat.get("extensions",{}):
            used=scene.doc.setdefault("extensionsUsed",[])
            if ext not in used:used.append(ext)
        target=len(scene.doc["materials"]);scene.doc["materials"].append(mat)
        return scene.geometry(name,points,src["faces"],src["uv"] if "uv" in src else None,
              np.pad(ids,padding),np.pad(w,padding),target,normals=normals,
              colors=src["colors"] if "colors" in src else None)

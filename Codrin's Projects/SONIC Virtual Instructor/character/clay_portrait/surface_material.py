"""Embed non-colour relief and roughness images in the portable glTF materials."""
from pathlib import Path

PRIVATE=Path(__file__).resolve().parents[2]/"assets/likeness/private/clay-portrait"


def embedded(scene,path):
    tag=str(path)
    if tag not in scene.native_textures:
        imp=len(scene.doc["images"])
        scene.doc["images"].append(dict(name=path.stem,mimeType="image/png",bufferView=scene.view(path.read_bytes())))
        scene.native_textures[tag]=len(scene.doc["textures"])
        scene.doc["textures"].append(dict(source=imp,sampler=0))
    return scene.native_textures[tag]


def apply_detail(scene,material,part):
    if part=="clay_polo_fabric":
        folder=PRIVATE/"wardrobe"
        material["normalTexture"]=dict(index=embedded(scene,folder/"knit-normal.png"),scale=.76)
        pbr=material["pbrMetallicRoughness"]
        pbr.update(metallicRoughnessTexture=dict(index=embedded(scene,folder/"knit-roughness.png")),
                   metallicFactor=0,roughnessFactor=1.)
        material.setdefault("extensions",{})["KHR_materials_sheen"]={"sheenColorFactor":[.055,.063,.079],"sheenRoughnessFactor":.79}
        if "KHR_materials_sheen" not in scene.doc.setdefault("extensionsUsed",[]):
            scene.doc["extensionsUsed"].append("KHR_materials_sheen")
    elif part=="Skin":
        relief=PRIVATE/"face/skin-normal.png"
        if relief.is_file():
            material["normalTexture"]=dict(index=embedded(scene,relief),scale=.80)


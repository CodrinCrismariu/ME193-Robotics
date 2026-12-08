"""Paint the intact Vincent rig's existing skin, swept hair, irises and tailored clothing as a clay character."""
from pathlib import Path
import bpy

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/"assets/likeness/private/human-base/vincent"


def swatch(rgb):
    def channel(v):
        x=v/255.
        return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
    return tuple(channel(a) for a in rgb)+(1.,)


def image_node(tree,file,role,name):
    im=bpy.data.images.load(str(file.resolve()),check_existing=True)
    # An edited native copy may already contain the previous packed version of this chart.
    if im.packed_file:
        im.unpack(method="REMOVE")
        im.filepath=str(file.resolve())
        im.reload()
    im.colorspace_settings.name=role
    node=tree.nodes.new("ShaderNodeTexImage");node.image=im;node.label=name
    return node


def clay(name,color,roughness,rough_height=None):
    # Reuse the donor material data block so both resolution levels and all existing facial parts update.
    mat=bpy.data.materials[name];tree=mat.node_tree
    tree.nodes.clear()
    output=tree.nodes.new("ShaderNodeOutputMaterial");output.location=(580,100)
    sh=tree.nodes.new("ShaderNodeBsdfPrincipled");sh.location=(260,100);sh.label="Hand-painted modeling clay"
    sh.inputs["Roughness"].default_value=roughness;sh.inputs["Specular IOR Level"].default_value=.31
    sh.inputs["IOR"].default_value=1.46
    albedo=image_node(tree,ART/color,'sRGB',"Vincent • repainted UV chart")
    albedo.location=(-710,190);tree.links.new(albedo.outputs["Color"],sh.inputs["Base Color"])
    tree.links.new(sh.outputs["BSDF"],output.inputs["Surface"])
    if rough_height:
        gr=image_node(tree,ART/rough_height,'Non-Color',"Registered clay age detail")
        gr.location=(-700,-110)
        bump=tree.nodes.new("ShaderNodeBump");bump.location=(15,-60)
        bump.inputs["Strength"].default_value=.80;bump.inputs["Distance"].default_value=.00115
        tree.links.new(gr.outputs["Color"],bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"],sh.inputs["Normal"])
        # Short scattering radius gives the clay a little warmth around the nose, ears and fingers.
        sh.inputs["Subsurface Weight"].default_value=.032
        sh.inputs["Subsurface Radius"].default_value=(.66,.32,.18)
        sh.inputs["Subsurface Scale"].default_value=.0022
    else:
        value=tree.nodes.new("ShaderNodeRGBToBW");value.location=(-390,45)
        tree.links.new(albedo.outputs["Color"],value.inputs["Color"])
        bump=tree.nodes.new("ShaderNodeBump");bump.location=(15,-65)
        bump.inputs["Strength"].default_value=.44;bump.inputs["Distance"].default_value=.00094
        tree.links.new(value.outputs["Val"],bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"],sh.inputs["Normal"])
    tree.nodes.active=albedo
    mat.diffuse_color=swatch((181,126,93) if rough_height else (151,143,132))


def clothing():
    # The original UV-mapped woven fabric, rolled cuffs, seams, sheen, and button geometry remain editable.
    dark=(72,93,118);light=(96,120,148)
    shirt=bpy.data.materials["vincent_shirt"];nodes=shirt.node_tree.nodes
    for index,color in [(6,dark),(7,light)]:
        nodes["Mix.001"].inputs[index].default_value=swatch(color)
    checker=nodes.get("Checker Texture")
    if checker:
        checker.inputs["Color1"].default_value=swatch((82,104,131))
        checker.inputs["Color2"].default_value=swatch((96,116,140))
    nodes["Mix.002"].inputs[0].default_value=.075
    nodes["Mix.003"].inputs[0].default_value=.07
    shirt.diffuse_color=swatch(light)
    seam=bpy.data.materials["vincent_shirt.001"]
    seam.diffuse_color=swatch(light)
    seam.node_tree.nodes["Diffuse BSDF"].inputs["Color"].default_value=swatch(light)
    buttons=bpy.data.materials["vincent_buttons"];n=buttons.node_tree.nodes["Mix"]
    n.inputs[6].default_value=swatch((117,94,69))
    n.inputs[7].default_value=swatch((209,192,155))
    buttons.diffuse_color=swatch((171,147,110))


def eyes():
    # Recolour the existing artist's pupil, limbal contour, radial fibres and corneal surface in place.
    m=bpy.data.materials["vincent_eyeball"]
    ramps=m.node_tree.nodes["ColorRamp"].color_ramp
    colors=[(227,218,197),(66,58,44),(131,110,71),(82,71,49),(20,18,16)]
    for v,c in zip(ramps.elements,colors):v.color=swatch(c)
    for name in ("vincent_iris.001",):
        m=bpy.data.materials.get(name)
        if m:
            m.node_tree.nodes["Diffuse BSDF"].inputs["Color"].default_value=swatch((124,94,53))
            m.diffuse_color=swatch((124,94,53))
    # Keep the eyewear present as a reversible donor accessory.
    for o in bpy.data.objects:
        if o.type=="MESH" and "eyeglasses" in o.name.lower():
            o.hide_render=True;o.hide_viewport=True


def apply():
    clay("vincent_skin","professor-skin.png",.72,"professor-clay-height.png")
    clay("vincent_hair","professor-silver.png",.79)
    # Vincent's eyebrow islands use a lighter part of his source atlas. Repaint them separately
    # from the scalp so their original relief and expressive contour read at normal portrait distance.
    brow=bpy.data.materials.get("Vincent • silver brown brows")
    if not brow:
        brow=bpy.data.materials["vincent_hair"].copy();brow.name="Vincent • silver brown brows"
    clay(brow.name,"professor-brows.png",.84)
    brow.diffuse_color=swatch((105,91,77))
    for o in bpy.data.objects:
        if o.type=="MESH" and "vincent_head" in o.name:
            for slot in o.material_slots:
                if slot.material and slot.material.name=="vincent_hair":slot.material=brow
    clothing();eyes()
    text=bpy.data.texts.get("Character credit and editing") or bpy.data.texts.new("Character credit and editing")
    text.clear();text.write("Professor character study\n\nBased on Vincent by the Blender Foundation / Blender Cloud. Original https://studio.blender.org/characters/vincent/v1/ . Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/ .\n\nEdits in this project reshape the native face and swept hair, repaint the original UVs and cloth, and retarget the instructor performance. Vincent's original body, shirt, hands, eyes, teeth, embedded rig, weights and corrective shape-key set are retained. His glasses are hidden in this variation and can be enabled in the Outliner.\n\nThe clay artwork supplied the appearance reference. The instructor's generated dialogue and authorized synthetic voice are project-specific.\n")
    bpy.context.scene["Original character"]="Vincent · Blender Foundation / Blender Cloud · CC BY 4.0"
    bpy.context.scene["Credit URL"]="https://studio.blender.org/characters/vincent/v1/"


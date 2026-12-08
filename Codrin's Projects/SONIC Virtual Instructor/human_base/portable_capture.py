"""Capture native evaluated Vincent meshes and bake procedural color while the source file stays unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import bpy
import numpy as np


NAMES = ("body", "head", "hair", "eyeball_L", "eyeball_R",
         "button_01", "button_02", "button_03", "button_04")


def array(collection, prop, dims, dtype):
    data = np.empty(len(collection)*dims, dtype)
    collection.foreach_get(prop, data)
    return data.reshape(-1, dims) if dims != 1 else data


def coords(mesh, matrix):
    original = array(mesh.vertices, "co", 3, "f4")
    m = np.asarray(matrix, "f4")
    return original @ m[:3,:3].T + m[:3,3]


def original_image(node, output):
    im = node.image
    name = Path(im.name).stem
    target = output / (name + ".png")
    if im.packed_file and bytes(im.packed_file.data[:8]) == b"\x89PNG\r\n\x1a\n":
        target.write_bytes(im.packed_file.data)
    else:
        im.save_render(str(target))
    return target.name


def color_socket(mat):
    tree = mat.node_tree
    if not tree:
        return None
    native = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if native:
        return native.inputs["Base Color"]
    diffuse = next((n for n in tree.nodes if n.type == "BSDF_DIFFUSE"), None)
    return diffuse.inputs["Color"] if diffuse else None


def material_values(mat):
    shader = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat.node_tree else None
    rough = float(shader.inputs["Roughness"].default_value) if shader else .70
    metal = float(shader.inputs["Metallic"].default_value) if shader else 0.
    if "eyeball" in mat.name: rough = .24
    if "buckle" in mat.name: metal,rough = .65,.33
    return {"name":mat.name,"roughness":rough,"metallic":metal}


def setup_bake():
    scene=bpy.context.scene
    scene.render.engine="CYCLES";scene.cycles.samples=1
    scene.render.threads_mode="FIXED";scene.render.threads=3
    scene.render.bake.margin=8
    scene.render.bake.use_selected_to_active=False
    bpy.ops.object.select_all(action="DESELECT")


def atlas_uv(mesh):
    native=mesh.uv_layers.active
    uv=array(native.data,"uv",2,"f4") if native else np.zeros((len(mesh.loops),2),"f4")
    result=uv.copy()
    for idx,mat in enumerate(mesh.materials):
        if not mat:continue
        base=color_socket(mat)
        source=base.links[0].from_node if base and base.is_linked else None
        if not source or (source.type=="TEX_IMAGE" and not source.inputs["Vector"].is_linked):continue
        loops=np.asarray([i for poly in mesh.polygons if poly.material_index==idx for i in poly.loop_indices],dtype="i4")
        if not len(loops):continue
        chart=uv[loops]
        if np.min(np.ptp(chart,axis=0))<1.e-5:
            vertices=array(mesh.loops,"vertex_index",1,"i4")[loops]
            xyz=array(mesh.vertices,"co",3,"f4")[vertices]
            # Front/back share a consistent pigment on the small, round buttons.
            axes=np.argsort(np.ptp(xyz,axis=0))[-2:]
            chart=xyz[:,axes]
        lower=chart.min(0);extent=np.ptp(chart,axis=0)
        result[loops]=.025+.95*(chart-lower)/np.maximum(extent,1.e-7)
    return result


def bake_for_object(obj, mesh, output, material_dir):
    """Read the original diffuse graph into UV maps on an evaluated duplicate."""
    temp=bpy.data.objects.new("Portable bake "+obj.name,mesh.copy())
    bpy.context.scene.collection.objects.link(temp);temp.matrix_world=obj.matrix_world.copy()
    temp.select_set(True);bpy.context.view_layer.objects.active=temp
    report={};targets={};normal_targets={};copies=[];scratch=[]
    original_uv=temp.data.uv_layers.active.name if temp.data.uv_layers.active else ""
    chart=temp.data.uv_layers.new(name="Portable baking chart")
    chart.data.foreach_set("uv",np.ascontiguousarray(atlas_uv(mesh)).ravel())
    original=list(mesh.materials)
    visible={p.material_index for p in mesh.polygons}
    for index,mat in enumerate(original):
        if not mat:continue
        derived=mat.copy();copies.append(derived);temp.data.materials[index]=derived
        if not derived.use_nodes:derived.use_nodes=True
        tree=derived.node_tree
        if index not in visible:
            blank=tree.nodes.new("ShaderNodeTexImage");im=bpy.data.images.new(derived.name+" unused",8,8);blank.image=im
            tree.nodes.active=blank;scratch.append(im)
            continue
        base=color_socket(derived)
        info=material_values(mat)
        direct=base.links[0].from_node if base and base.is_linked else None
        image_direct=direct and direct.type=="TEX_IMAGE" and not direct.inputs["Vector"].is_linked
        height=next((n for n in tree.nodes if n.type=="BUMP"),None)
        needs_normal=bool(height and mat.name in ("vincent_skin","vincent_hair") and obj.name in ("GEO-vincent_head","GEO-vincent_hair"))
        label=obj.name.removeprefix("GEO-vincent_")+"-"+mat.name
        if image_direct:
            info["color_map"]=original_image(direct,material_dir)
        elif base and base.is_linked:
            resolution=1024 if obj.name.endswith("body") else 512 if "eyeball" in obj.name else 256
            img=bpy.data.images.new(label+"-color",resolution,resolution,alpha=False)
            targets[index]=img;scratch.append(img);info["color_map"]=label+"-color.png"
        else:
            info["color"]=[float(x) for x in (base.default_value if base else mat.diffuse_color)]
        report[index]=info
        if needs_normal:
            normal=bpy.data.images.new(label+"-normal",1024,1024,alpha=False)
            normal.colorspace_settings.name="Non-Color";scratch.append(normal);normal_targets[index]=normal;info["normal_map"]=label+"-normal.png"
        if index not in targets:
            dummy=bpy.data.images.new(label+"-discard",16,16,alpha=False);scratch.append(dummy)
        target=tree.nodes.new("ShaderNodeTexImage");target.name="Portable UV target";target.image=targets.get(index) or dummy
        tree.nodes.active=target
        if original_uv:
            explicit=tree.nodes.new("ShaderNodeUVMap");explicit.uv_map=original_uv
            for node in list(tree.nodes):
                if node.type=="TEX_COORD":
                    for link in list(node.outputs["UV"].links):tree.links.new(explicit.outputs[0],link.to_socket)
                if node.type=="TEX_IMAGE" and node!=target and not node.inputs["Vector"].is_linked:
                    tree.links.new(explicit.outputs[0],node.inputs["Vector"])
    if targets:
        restore=[]
        for index,info in report.items():
            tree=temp.data.materials[index].node_tree;base=color_socket(temp.data.materials[index])
            out=next(n for n in tree.nodes if n.type=="OUTPUT_MATERIAL" and n.is_active_output)
            surface=out.inputs["Surface"];saved=surface.links[0].from_socket if surface.is_linked else None
            emit=tree.nodes.new("ShaderNodeEmission")
            if base and base.is_linked:tree.links.new(base.links[0].from_socket,emit.inputs["Color"])
            elif base:emit.inputs["Color"].default_value=base.default_value
            tree.links.new(emit.outputs[0],surface);restore.append((tree,surface,saved,emit))
        bpy.ops.object.bake(type="EMIT",margin=8,use_clear=True,uv_layer=chart.name)
        for index,img in targets.items():
            img.filepath_raw=str(material_dir/report[index]["color_map"]);img.file_format="PNG";img.save()
        for tree,dest,saved,emit in restore:
            tree.nodes.remove(emit)
            if saved:tree.links.new(saved,dest)
    if normal_targets:
        for index,img in normal_targets.items():
            temp.data.materials[index].node_tree.nodes["Portable UV target"].image=img
        bpy.ops.object.bake(type="NORMAL",margin=10,use_clear=True,normal_space="TANGENT",uv_layer=chart.name)
        for index,img in normal_targets.items():
            img.filepath_raw=str(material_dir/report[index]["normal_map"]);img.file_format="PNG";img.save()
    data=temp.data;bpy.data.objects.remove(temp,do_unlink=True);bpy.data.meshes.remove(data)
    for mat in copies:bpy.data.materials.remove(mat)
    for img in scratch:bpy.data.images.remove(img)
    print("Bake",obj.name,[(i,d["name"],d.get("color_map")) for i,d in report.items()],flush=True)
    return report


def topology(mesh, world):
    mesh.calc_loop_triangles()
    tri=array(mesh.loop_triangles,"vertices",3,"i4")
    order=array(mesh.loop_triangles,"loops",3,"i4")
    slots=array(mesh.loop_triangles,"material_index",1,"i4")
    uv=atlas_uv(mesh)
    normals=array(mesh.corner_normals,"vector",3,"f4")
    normals=normals @ np.linalg.inv(np.asarray(world)[:3,:3])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-9)
    return dict(tri=tri,loop=order,material=slots,uv=uv,normal=normals.astype("f4"))


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("target",type=Path);ap.add_argument("--animate",action="store_true")
    ap.add_argument("--reuse-materials",type=Path);ap.add_argument("--size",type=int,default=2)
    a=ap.parse_args(sys.argv[sys.argv.index("--")+1:]);out=a.target.resolve();out.mkdir(parents=True,exist_ok=True)
    materials=out/"maps";materials.mkdir(exist_ok=True);s=bpy.context.scene
    source=Path(bpy.data.filepath)
    manifest=dict(file=source.name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),fps=s.render.fps/s.render.fps_base,
                  sources={},materials_folder=str((a.reuse_materials.parent/"maps").resolve()) if a.reuse_materials else "maps")
    rig = bpy.data.objects["RIG-Vincent"]
    if rig.animation_data and rig.animation_data.action:
        manifest["action"] = rig.animation_data.action.name
    objects={n:bpy.data.objects["GEO-vincent_"+n] for n in NAMES}
    # Level one on the continuous body still carries 25k evaluated vertices, including articulated fingers.
    for n,ob in objects.items():
        if ob.animation_data:
            for driver in ob.animation_data.drivers:
                if 'modifiers[' in driver.data_path and driver.data_path.endswith(".levels"):
                    driver.mute=True
        for modifier in ob.modifiers:
            if modifier.show_render:modifier.show_viewport=True
            if modifier.type=="SUBSURF":
                modifier.levels=min(a.size,1 if n.startswith(("body","button","eyeball")) else 2)
    setup_bake()
    frames=list(range(s.frame_start,s.frame_end+1)) if a.animate else [int(s.frame_current)]
    s.frame_set(frames[0]);dep=bpy.context.evaluated_depsgraph_get()
    caches={};prior=json.loads(a.reuse_materials.read_text()) if a.reuse_materials else None
    for name,ob in objects.items():
        e=ob.evaluated_get(dep);native=e.to_mesh(preserve_all_data_layers=True,depsgraph=dep)
        points=coords(native,e.matrix_world)
        profile=topology(native,e.matrix_world)
        np.savez_compressed(out/(name+".npz"),base=points,**profile)
        mats=prior["sources"][name]["materials"] if prior else bake_for_object(ob,native,out,materials)
        manifest["sources"][name]={"materials":mats,"vertices":len(points),"triangles":len(profile["tri"])}
        if a.animate:
            caches[name]=np.lib.format.open_memmap(out/(name+"-frames.npy"),mode="w+",dtype="f4",shape=(len(frames),len(points),3))
        e.to_mesh_clear()
    if a.animate:
        for i,frame in enumerate(frames):
            s.frame_set(frame);dep=bpy.context.evaluated_depsgraph_get()
            for n,obj in objects.items():
                ev=obj.evaluated_get(dep);caches[n][i]=coords(ev.data,ev.matrix_world)
            if i%30==0:print("Native performance frame",frame,flush=True)
        for m in caches.values():m.flush()
    manifest["frames"]=frames
    (out/"capture.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":main()

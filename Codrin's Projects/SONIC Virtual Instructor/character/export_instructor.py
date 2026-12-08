"""Export the locally fitted instructor and a recorded SONIC take as an animated glTF 2.0 binary."""
import argparse
import hashlib
import io
import json
import struct
import tempfile
import wave
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from character.avatar import display_model, update_speech_mouth
from character.avatar_rig import Rig
from motion.sonic import FPS, ROOT
from voice.speech import mouth_envelope

# glTF characters face +Z with +Y up. MuJoCo's G1 faces +X with +Z up.
AXES = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
CONVERT = np.eye(4)
CONVERT[:3, :3] = AXES


def transform(pos, quat):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    matrix[:3, 3] = pos
    return matrix


def vertex_normals(xyz, tri):
    # Smooth across UV seams. The atlas duplicates vertices at those boundaries.
    _, ids = np.unique(xyz.round(6), axis=0, return_inverse=True)
    face = np.cross(xyz[tri[:, 1]]-xyz[tri[:, 0]], xyz[tri[:, 2]]-xyz[tri[:, 0]])
    accumulated = np.zeros((ids.max()+1, 3))
    for corner in range(3):
        np.add.at(accumulated, ids[tri[:, corner]], face)
    n = accumulated[ids]
    lengths = np.linalg.norm(n, axis=1)
    n[lengths < 1e-12] = [0., 1., 0.]
    return n / np.linalg.norm(n, axis=1)[:, None]


def tangent_basis(xyz, tri, uv, normal):
    e1=xyz[tri[:,1]]-xyz[tri[:,0]];e2=xyz[tri[:,2]]-xyz[tri[:,0]]
    u1=uv[tri[:,1]]-uv[tri[:,0]];u2=uv[tri[:,2]]-uv[tri[:,0]]
    det=u1[:,0]*u2[:,1]-u1[:,1]*u2[:,0]
    inv=np.divide(np.linalg.norm(np.cross(e1,e2),axis=1),det,out=np.zeros(len(det)),where=abs(det)>1.e-12)
    tangent=(e1*u2[:,1,None]-e2*u1[:,1,None])*inv[:,None]
    bitangent=(e2*u1[:,0,None]-e1*u2[:,0,None])*inv[:,None]
    tx=np.zeros_like(xyz);ty=np.zeros_like(xyz)
    for col in range(3):
        np.add.at(tx,tri[:,col],tangent);np.add.at(ty,tri[:,col],bitangent)
    tx-=normal*(normal*tx).sum(1)[:,None]
    tiny=np.linalg.norm(tx,axis=1)<1.e-10
    if np.any(tiny):
        axes=np.eye(3)[np.argmin(abs(normal[tiny]),axis=1)]
        tx[tiny]=np.cross(axes,normal[tiny])
    tx/=np.maximum(1.e-12,np.linalg.norm(tx,axis=1,keepdims=True))
    sign=np.where(np.einsum("ij,ij->i",np.cross(normal,tx),ty)<0,-1.,1.)
    return np.c_[tx,sign]


class BinaryScene:
    def __init__(self):
        self.data = bytearray()
        self.native_textures = {}
        self.doc = dict(asset=dict(version="2.0", generator="ME193 virtual instructor"),
                        scene=0, scenes=[dict(name="Simulated instructor", nodes=[0])],
                        nodes=[dict(name="Virtual instructor", children=[])], meshes=[], skins=[],
                        textures=[], materials=[], images=[], animations=[], accessors=[], bufferViews=[],
                        samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])

    def view(self, data, target=None):
        self.data.extend(bytes((-len(self.data)) % 4))
        out = dict(buffer=0, byteOffset=len(self.data), byteLength=len(data))
        self.data.extend(data)
        if target is not None:
            out["target"] = target
        index = len(self.doc["bufferViews"])
        self.doc["bufferViews"].append(out)
        return index

    def accessor(self, value, shape, dtype="<f4", target=None, bounds=False):
        array = np.ascontiguousarray(value, dtype=np.dtype(dtype))
        component = {("f", 4): 5126, ("u", 2): 5123, ("u", 4): 5125, ("u", 1): 5121}[
            array.dtype.kind, array.dtype.itemsize]
        out = dict(bufferView=self.view(array.tobytes(), target), componentType=component,
                   count=len(array), type=shape)
        if bounds:
            rows = array.reshape(len(array), -1)
            out.update(min=rows.min(0).tolist(), max=rows.max(0).tolist())
        index = len(self.doc["accessors"])
        self.doc["accessors"].append(out)
        return index

    def geometry(self, name, xyz, tri, uv, ids, weights, material, retract=False, normals=None, colors=None):
        xyz = xyz @ AXES.T
        if normals is None:
            normals=vertex_normals(xyz,tri)
        else:
            normals=normals@AXES.T
            size=np.linalg.norm(normals,axis=1);bad=size<1.e-6
            if np.any(bad):normals[bad]=vertex_normals(xyz,tri)[bad]
            normals=normals/np.linalg.norm(normals,axis=1,keepdims=True)
        attributes = dict(POSITION=self.accessor(xyz, "VEC3", target=34962, bounds=True),
                          NORMAL=self.accessor(normals, "VEC3", target=34962))
        if colors is not None:
            attributes["COLOR_0"] = self.accessor(colors, "VEC4", target=34962)
        if uv is not None:
            attributes["TEXCOORD_0"] = self.accessor(uv, "VEC2", target=34962)
            if "normalTexture" in self.doc["materials"][material]:
                attributes["TANGENT"] = self.accessor(tangent_basis(xyz,tri,uv,normals),"VEC4",target=34962)
        for start in range(0, ids.shape[1], 4):
            i = start//4
            attributes[f"JOINTS_{i}"] = self.accessor(ids[:, start:start+4], "VEC4", "<u2", 34962)
            attributes[f"WEIGHTS_{i}"] = self.accessor(weights[:, start:start+4], "VEC4", target=34962)
        face_type = "<u2" if len(xyz) <= 65535 else "<u4"
        prim = dict(attributes=attributes, indices=self.accessor(tri.ravel(), "SCALAR", face_type, 34963),
                    material=material)
        mesh = dict(name=name, primitives=[prim])
        if retract:
            # MuJoCo fades the photographed mouth interior as the jaw closes.
            # A core glTF morph removes its projected area behind the closed lips.
            delta = np.mean(xyz, axis=0) - xyz
            prim["targets"] = [dict(POSITION=self.accessor(delta, "VEC3", target=34962, bounds=True))]
            mesh.update(weights=[1.], extras=dict(targetNames=["Closed lips"]))
        idx = len(self.doc["nodes"])
        self.doc["nodes"].append(dict(name=name, mesh=len(self.doc["meshes"]), skin=0))
        self.doc["scenes"][0]["nodes"].append(idx)
        self.doc["meshes"].append(mesh)
        return idx

    def save(self, dest):
        self.doc["buffers"] = [dict(byteLength=len(self.data))]
        header = json.dumps(self.doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        header += b" " * ((-len(header)) % 4)
        self.data.extend(bytes((-len(self.data)) % 4))
        meta = struct.pack("<I4s", len(header), b"JSON") + header
        binary = struct.pack("<I4s", len(self.data), b"BIN\0") + self.data
        payload = struct.pack("<4sII", b"glTF", 2, 12+len(meta)+len(binary)) + meta + binary
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.stem+"-", suffix=".glb.part",
                                         delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(payload)
            except BaseException:
                handle.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)


def material(scene, model, mat_id, rgba, name):
    # MuJoCo's default gray is a sentinel for inheriting the named material.
    color = np.asarray(rgba)
    key = name
    if mat_id >= 0:
        key = model.material(mat_id).name
        if np.allclose(color, [.5, .5, .5, 1.]):
            color = model.mat_rgba[mat_id]
        elif not np.allclose(color, model.mat_rgba[mat_id]):
            key += " " + str(tuple(round(float(c), 4) for c in color))
    for i, existing in enumerate(scene.doc["materials"]):
        if existing["name"] == key:
            return i
    tex_id = int(model.mat_texid[mat_id, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]) if mat_id >= 0 else -1
    native_material=model.material(mat_id).name if mat_id>=0 else ""
    photo = ((native_material in ("instructor_skin","instructor_oral")
              and mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"photographic_head_appearance")>=0)
             or (native_material.startswith("external_clay_")
                 and mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"external_projected_appearance")>=0))
    # A neutral-lit MuJoCo swatch writes the authored RGB directly to display
    # bytes. glTF baseColorFactor is linear, including when tinting a texture.
    # Its sRGB baseColorTexture is decoded by the glTF reader independently.
    factor = np.asarray(color, dtype=float).copy()
    factor[:3] = np.where(factor[:3] <= .04045, factor[:3]/12.92, ((factor[:3]+.055)/1.055)**2.4)
    pbr = dict(baseColorFactor=factor.tolist(), metallicFactor=0., roughnessFactor=.91)
    mat = dict(name=key, pbrMetallicRoughness=pbr, doubleSided=True)
    if color[3] < .999:
        mat["alphaMode"] = "BLEND"
    extension = None
    if photo:
        # Its source-camera lighting is already baked into the full-color
        # texture. A second PBR light changes both skin tone and hair contrast.
        extension="KHR_materials_unlit"
        mat["extensions"]={extension:{}}
    elif mat_id >= 0:
        rough = float(model.mat_roughness[mat_id])
        metal = float(model.mat_metallic[mat_id])
        # The native renderer uses a 0..128 Phong exponent when no PBR value
        # is supplied. Preserve its highlight width on the eye, brows and hair.
        exponent = 128.*float(model.mat_shininess[mat_id])
        pbr["roughnessFactor"] = rough if rough >= 0 else (2./(2.+exponent))**.25
        pbr["metallicFactor"] = max(0., metal)
        reflectance = float(np.clip(2.*model.mat_specular[mat_id], 0., 1.))
        extension="KHR_materials_specular"
        mat["extensions"] = {extension: {"specularFactor": reflectance}}
    if extension and extension not in scene.doc.setdefault("extensionsUsed", []):
        scene.doc["extensionsUsed"].append(extension)
    if tex_id >= 0:
        if tex_id not in scene.native_textures:
            start = int(model.tex_adr[tex_id])
            h, w, c = map(int, (model.tex_height[tex_id], model.tex_width[tex_id], model.tex_nchannel[tex_id]))
            pixels = model.tex_data[start:start+h*w*c].reshape(h, w, c)
            image = io.BytesIO()
            Image.fromarray(pixels if c > 1 else pixels[..., 0]).save(image, format="PNG")
            number = len(scene.doc["textures"])
            scene.doc["textures"].append(dict(source=len(scene.doc["images"]), sampler=0))
            scene.doc["images"].append(dict(name=model.texture(tex_id).name, mimeType="image/png",
                                            bufferView=scene.view(image.getvalue())))
            scene.native_textures[tex_id] = number
        number = scene.native_textures[tex_id]
        pbr["baseColorTexture"] = dict(index=number)
        emission = float(model.mat_emission[mat_id])
        if emission and not photo:
            mat.update(emissiveTexture=dict(index=number), emissiveFactor=[emission]*3)
    if native_material == "clay_polo_fabric":
        from character.clay_portrait.surface_material import apply_detail
        apply_detail(scene, mat, native_material)
    i = len(scene.doc["materials"])
    scene.doc["materials"].append(mat)
    return i


def gltf_skeleton(scene, model, rest):
    bind = np.array([transform(rest.xpos[i], rest.xquat[i]) for i in range(model.nbody)])
    gltf_bind = CONVERT @ bind @ CONVERT.T
    for i in range(1, model.nbody):
        parent = int(model.body_parentid[i])
        local = np.linalg.inv(gltf_bind[parent]) @ gltf_bind[i]
        node = dict(name=model.body(i).name, translation=local[:3, 3].tolist(),
                    rotation=Rotation.from_matrix(local[:3, :3]).as_quat().tolist(), children=[])
        scene.doc["nodes"].append(node)
        scene.doc["nodes"][parent]["children"].append(i)
    inverse = np.swapaxes(np.linalg.inv(gltf_bind[1:]), 1, 2)
    scene.doc["skins"].append(dict(name="Instructor skeleton", skeleton=1, joints=list(range(1, model.nbody)),
                                  inverseBindMatrices=scene.accessor(inverse, "MAT4")))
    return bind


def native_skin(scene, model, skin, bind):
    if model.skin(skin).name.startswith("portrait_"):
        from character.clay_portrait.bind_export import portable_skin
        return portable_skin(scene,model,skin,bind)
    a = int(model.skin_vertadr[skin])
    n = int(model.skin_vertnum[skin])
    xyz = model.skin_vert[a:a+n]
    a = int(model.skin_faceadr[skin])
    tri = model.skin_face[a:a+model.skin_facenum[skin]]
    a = int(model.skin_texcoordadr[skin])
    # These are the compiled MuJoCo UVs paired with the compiled image row order.
    uv = model.skin_texcoord[a:a+n] if a >= 0 else None
    first_bone = int(model.skin_boneadr[skin])
    count = int(model.skin_bonenum[skin])
    influences = np.zeros((n, count), dtype=np.float32)
    body_ids, transforms = [], []
    for col in range(count):
        bone = first_bone + col
        joint = int(model.skin_bonebodyid[bone])
        body_ids.append(joint-1)
        binding = transform(model.skin_bonebindpos[bone], model.skin_bonebindquat[bone])
        transforms.append(bind[joint] @ np.linalg.inv(binding))
        first = int(model.skin_bonevertadr[bone])
        s = slice(first, first+model.skin_bonevertnum[bone])
        influences[model.skin_bonevertid[s], col] = model.skin_bonevertweight[s]
    # Clothing is fitted in the robot's rest-world frame, the head in its local
    # bind frame. Rebase both using their actual native bone bind transforms.
    if np.max(abs(np.asarray(transforms)-transforms[0])) > 2e-5:
        raise ValueError("Native skin uses inconsistent local bind spaces: " + model.skin(skin).name)
    frame = transforms[0]
    xyz = xyz @ frame[:3, :3].T + frame[:3, 3]
    sums = influences.sum(axis=1)
    if np.any(sums <= 0):
        raise ValueError("Unbound vertices in " + model.skin(skin).name)
    influences /= sums[:, None]
    nmax = int((influences > 0).sum(axis=1).max())
    columns = np.argsort(-influences, axis=1, kind="stable")[:, :nmax]
    weights = np.take_along_axis(influences, columns, axis=1)
    ids = np.where(weights > 0, np.asarray(body_ids)[columns], 0)
    pad = (0, (-nmax) % 4)
    name = model.skin(skin).name
    mat = material(scene, model, int(model.skin_matid[skin]), model.skin_rgba[skin], name)
    return scene.geometry(name, xyz, tri, uv, np.pad(ids, ((0, 0), pad)), np.pad(weights, ((0, 0), pad)), mat)


def rounded_vertices(size, capsule):
    """A closed surface of revolution for MuJoCo's ellipsoids and z-axis capsules."""
    rings = 12
    segs = 20
    radius = size[0]
    zscale = radius if capsule else size[2]
    half = size[1] if capsule else 0.
    along = np.linspace(0, np.pi, rings+1)
    profile = []
    for i, phi in enumerate(along):
        z = zscale*np.cos(phi)
        xy = np.sin(phi)*np.array([radius, radius if capsule else size[1]])
        if capsule and i==rings//2:
            profile.extend(((xy, half), (xy, -half)))
        else:
            profile.append((xy, z+(half if i < rings//2 else -half)))
    rings = []
    vertices = []
    for i, (xy, z) in enumerate(profile):
        count = 1 if i in (0, len(profile)-1) else segs
        ring = []
        for angle in np.arange(count)*2*np.pi/count:
            ring.append(len(vertices))
            vertices.append([xy[0]*np.cos(angle), xy[1]*np.sin(angle), z])
        rings.append(ring)
    triangles = []
    for top, bottom in zip(rings, rings[1:]):
        for j in range(segs):
            k = (j+1) % segs
            if len(top)==1:
                triangles.append([top[0], bottom[j], bottom[k]])
            elif len(bottom)==1:
                triangles.append([top[j], bottom[0], top[k]])
            else:
                triangles.extend(([top[j], bottom[j], top[k]], [top[k], bottom[j], bottom[k]]))
    return np.asarray(vertices), np.asarray(triangles)


def rigid_surface(model, i):
    kind = model.geom_type[i]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[i])
        a = int(model.mesh_faceadr[mesh])
        faces = model.mesh_face[a:a+model.mesh_facenum[mesh]]
        ustart = int(model.mesh_texcoordadr[mesh])
        if ustart >= 0:
            face_uv = model.mesh_facetexcoord[a:a+model.mesh_facenum[mesh]]
            corners = np.stack((faces, face_uv), axis=-1).reshape(-1, 2)
            pairs, inverse = np.unique(corners, axis=0, return_inverse=True)
            return (model.mesh_vert[model.mesh_vertadr[mesh]+pairs[:, 0]], inverse.reshape(-1, 3),
                    model.mesh_texcoord[ustart+pairs[:, 1]])
        vstart = int(model.mesh_vertadr[mesh])
        return model.mesh_vert[vstart:vstart+model.mesh_vertnum[mesh]], faces, None
    if kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE):
        size = model.geom_size[i]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            size = np.repeat(size[0], 3)
        xyz, tri = rounded_vertices(size, kind==mujoco.mjtGeom.mjGEOM_CAPSULE)
        return xyz, tri, None
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        xyz = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                        [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*model.geom_size[i]
        faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,4],[1,5,4],
                          [1,2,5],[2,6,5],[2,3,6],[3,7,6],[3,0,7],[0,4,7]])
        return xyz, faces, None
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radius, half = model.geom_size[i, :2]
        theta = np.arange(32)*2*np.pi/32
        circle = radius*np.c_[np.cos(theta), np.sin(theta)]
        xyz = np.vstack((np.c_[circle, np.full(32, -half)], np.c_[circle, np.full(32, half)],
                         [0, 0, -half], [0, 0, half]))
        faces = []
        for j in range(32):
            k=(j+1)%32
            faces.extend(([64,k,j],[65,32+j,32+k],[j,k,32+j],[k,32+k,32+j]))
        return xyz, np.asarray(faces), None
    raise ValueError(f"Unsupported visible geom {model.geom(int(i)).name}, type {kind}")


def rigid_geometry(scene, model, rest):
    grouped = {}
    mouth_node = None
    for i in np.flatnonzero(model.geom_group==1):
        i = int(i)
        joint = int(model.geom_bodyid[i])
        xyz, tri, uv = rigid_surface(model, i)
        xyz = xyz @ rest.geom_xmat[i].reshape(3, 3).T + rest.geom_xpos[i]
        ids = np.zeros((len(xyz), 4), dtype=int)
        ids[:, 0] = joint - 1
        weights = np.zeros_like(ids, dtype=float)
        weights[:, 0] = 1.
        geom = model.geom(i).name
        body = model.body(joint).name
        mat_id = int(model.geom_matid[i])
        texture = model.material(mat_id).name if mat_id >= 0 else ""
        hand = body in ("left_wrist_yaw_link", "right_wrist_yaw_link") or any(
            body.startswith("instructor_"+side+"_"+digit)
            for side in ("left","right") for digit in ("thumb","index","middle","ring","little"))
        feature = "Articulated hands" if hand else (texture or geom or body)
        # Only the photographic oral insert fades. The animated sculpt's eyes,
        # brows, teeth and other rigid surfaces keep their own native materials.
        retract = geom == "avatar_mouth" and texture=="instructor_oral"
        if retract:
            feature = "Photographed mouth interior"
        color = tuple(float(c) for c in model.geom_rgba[i])
        key = (feature, mat_id, color, uv is not None, retract)
        grouped.setdefault(key, []).append((xyz, tri, uv, ids, weights))
    for (name, mat_id, color, has_uv, retract), pieces in grouped.items():
        off = np.r_[0, np.cumsum([len(h[0]) for h in pieces])][:-1]
        # Geoms can use the same label and different solid colors.
        solid = name+" "+str(tuple(round(c, 3) for c in color[:3]))
        mat = material(scene, model, mat_id, color, solid)
        node = scene.geometry(name, np.vstack([h[0] for h in pieces]),
                              np.vstack([h[1]+start for h, start in zip(pieces, off)]),
                              np.vstack([h[2] for h in pieces]) if has_uv else None,
                              np.vstack([h[3] for h in pieces]), np.vstack([h[4] for h in pieces]),
                              mat, retract)
        if retract:
            mouth_node = node
    return mouth_node


def animate(scene, model, rig, poses, voice, mouth_node, facial_performance):
    fps = 25
    ticks = np.arange(0, len(poses), FPS//fps)
    if ticks[-1] != len(poses)-1:
        ticks = np.r_[ticks, len(poses)-1]
    times = ticks/FPS
    sound = mouth_envelope(voice, fps)
    data = mujoco.MjData(model)
    locs, rots, closure = [], [], []
    parents = model.body_parentid[1:]
    if facial_performance is not None:
        from character.stylized.facial_channels import apply_performance
    for frame, tick in enumerate(ticks):
        rig.apply(data, tick, poses[tick])
        strength = float(sound[frame]) if frame < len(sound) else 0.
        update_speech_mouth(model, data, strength)
        if facial_performance is not None:
            apply_performance(model, data, facial_performance, times[frame])
        mujoco.mj_kinematics(model, data)
        world = data.xmat.reshape(-1, 3, 3)
        pt = world[parents].transpose(0, 2, 1)
        local_pos = np.einsum("nij,nj->ni", pt, data.xpos[1:]-data.xpos[parents])
        local_rot = pt @ world[1:]
        locs.append(local_pos @ AXES.T)
        rots.append(Rotation.from_matrix(AXES @ local_rot @ AXES.T).as_quat())
        if mouth_node is not None:
            closure.append(1.-float(model.geom_rgba[model.geom("avatar_mouth").id, 3]))
    locs, rots = np.asarray(locs), np.asarray(rots)
    # q and -q represent the same attitude; choose continuous signs for interpolation.
    flip = np.sum(rots[1:]*rots[:-1], axis=2)<0
    rots[1:] *= np.cumprod(np.where(flip, -1, 1), axis=0)[..., None]
    clock = scene.accessor(times, "SCALAR", bounds=True)
    anim = dict(name="Spoken explanation", samplers=[], channels=[])

    def channel(node, path, values, shape):
        sampler = len(anim["samplers"])
        anim["samplers"].append(dict(input=clock, output=scene.accessor(values, shape), interpolation="LINEAR"))
        anim["channels"].append(dict(sampler=sampler, target=dict(node=node, path=path)))
    for body in range(1, model.nbody):
        j = body-1
        # A fixed non-rest joint still needs its offset in the animation.
        n = scene.doc["nodes"][body]
        if np.max(abs(locs[:, j]-n["translation"])) > 1e-6:
            channel(body, "translation", locs[:, j], "VEC3")
        if np.max(1-np.abs(rots[:, j] @ np.asarray(n["rotation"]))) > 1e-10:
            channel(body, "rotation", rots[:, j], "VEC4")
    if mouth_node is not None:
        channel(mouth_node, "weights", closure, "SCALAR")
    scene.doc["animations"].append(anim)
    return len(ticks), times[-1]


def export(take, output=None, style="realistic"):
    take = Path(take)
    out = Path(output) if output else take.parent/"options"/style/"instructor.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    facial_performance = None
    with np.load(take/"trajectory.npz", allow_pickle=False) as archive:
        poses = archive["qpos"]
        detail = archive["avatar_detail"] if "avatar_detail" in archive else None
        if int(archive["fps"]) != FPS:
            raise ValueError("The exported take must use the native 50 Hz SONIC trajectory.")
        if style == "animated":
            from character.stylized.facial_channels import read_performance
            facial_performance = read_performance(archive)
    metadata = json.loads((take/"result.json").read_text(encoding="utf-8"))
    audio = take/"voice.wav"
    model = display_model(True, style=style)
    if not any(model.skin_group[i] == 1 for i in range(model.nskin)):
        raise ValueError(f"Generate the fitted {style} likeness before exporting the instructor.")
    rest = mujoco.MjData(model)
    mujoco.mj_forward(model, rest)
    scene = BinaryScene()
    bind = gltf_skeleton(scene, model, rest)
    for skin in range(model.nskin):
        if model.skin_group[skin] == 1:
            native_skin(scene, model, skin, bind)
    mouth_node = rigid_geometry(scene, model, rest)
    rig = Rig(display_model(False), model, poses, audio, metadata["motion"], detail)
    count, seconds = animate(scene, model, rig, poses, audio, mouth_node, facial_performance)
    for n in scene.doc["nodes"]:
        if n.get("children")==[]:
            del n["children"]
    # Core glTF animates the jaw but has no portable soundtrack channel. Keep
    # the original PCM in the GLB as application data for extraction or editing.
    waveform = audio.read_bytes()
    with wave.open(str(audio), "rb") as wav:
        speech = dict(mimeType="audio/wav", bufferView=scene.view(waveform),
                      sampleRateHz=wav.getframerate(), channels=wav.getnchannels(),
                      sha256=hashlib.sha256(waveform).hexdigest())
    external=None
    if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"external_generator_geometry")>=0:
        from character.external_likeness.mount import candidate
        external=json.loads((candidate()/"external.json").read_text(encoding="utf-8"))
    credits=[]
    portrait=None
    if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"multipart_clay_portrait")>=0:
        from character.clay_portrait.bind import rig_info
        portrait=rig_info()
        credits.append(dict(component="Modeled eyes, lids, mouth, ears and individually sculpted hair locks",
                            creator="ME193 virtual instructor project",title=portrait["component"],
                            sourceSha256=portrait["geometry_sources"]))
    if external:
        name=external["generator"]
        generated=dict(component="Visible head geometry",title=name,originalMesh=external["original_mesh"],
                       sha256=external["source_sha256"])
        if name.lower()=="triposr":
            generated.update(creator="TripoSR authors, Stability AI and Tripo AI",url="https://github.com/VAST-AI-Research/TripoSR")
        elif name.lower().startswith("world labs"):
            author="World Labs Atlas Viewfinder with local projective depth fusion" if "depth" in name.lower() else "World Labs Atlas Studio"
            generated.update(creator=author,url="https://worldlabs.ai/atlas")
        elif name.lower().startswith("hunyuan"):
            generated.update(creator="Tencent Hunyuan",url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2")
        credits.append(generated)
        if external["appearance"]=="approved-views":
            credits.append(dict(component="Head color texture",creator="Course project",
                                title="Nine registered AI-generated clay illustrations, including crown and rear views"))
        else:
            credits.append(dict(component="Head color",title=f"Original colors from {name}"))
    credits.extend([
        dict(component=("Landmark registration and facial skin-weight reference" if external else "Fitted and adapted head geometry"),
             title="FLAME 2023 Open",creator="Max Planck Institute for Intelligent Systems",
             url="https://flame.is.tue.mpg.de/",license="https://creativecommons.org/licenses/by/4.0/"),
        dict(component="Interview, voice reference and appearance", creator="The LEGO Foundation and Tufts CEEO",
             url="https://www.linkedin.com/posts/tuftsceeo_tufts-university-department-of-mechanical-activity-7312458106267979776-Eov8"),
        dict(component="Faculty portrait", creator="Tufts University",
             url="https://ceeo.tufts.edu/people/faculty/chris-rogers"),
        dict(component="Lecture photography", creator="Jeffrey Vock and Stevens Institute of Technology",
             url="https://www.stevens.edu/news/learning-with-legos-deans-special-lecture"),
        dict(component="Adapted clothing and skin geometry", creator="MakeHuman, Data Collection AB, Joel Palmius and Jonas Hauquier",
             url="https://github.com/makehumancommunity/makehuman/tree/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data"),
        dict(component="Generated speech motion", title="SemTalk", url="https://github.com/Xiangyue-Zhang/SemTalk"),
        dict(component="G1 motion tracking", title="SONIC", url="https://nvlabs.github.io/GEAR-SONIC/")])
    scene.doc["asset"]["extras"] = dict(performer="Virtual instructor", style=style, synthetic=True, speech=speech,
                                        text=metadata["reply"], sampleRateHz=25, clipSeconds=float(seconds),
                                        credits=credits)
    if external:
        scene.doc["asset"]["extras"]["generatedHead"]={k:external[k] for k in
            ("generator","original_mesh","source_sha256","geometry","appearance","triangles")}
    if portrait:
        scene.doc["asset"]["extras"]["clayPortrait"]=dict(description=portrait["component"],
            sourceSha256=portrait["geometry_sources"],parts=len(portrait["parts"]),
            triangles=sum(part["triangles"] for part in portrait["parts"]))
    scene.save(out)
    print(f"{out} | {model.nbody-1} bones, {len(scene.doc['meshes'])} meshes, "
          f"{len(scene.doc['images'])} embedded textures, {count} samples over {seconds:.2f} seconds.")
    return out


def extract_audio(glb, output):
    raw = Path(glb).read_bytes()
    magic, version, size = struct.unpack_from("<4sII", raw)
    if magic != b"glTF" or version != 2 or size != len(raw):
        raise ValueError("Expected a complete glTF 2 binary.")
    length, chunk = struct.unpack_from("<I4s", raw, 12)
    if chunk != b"JSON":
        raise ValueError("Expected the GLB JSON chunk.")
    doc = json.loads(raw[20:20+length])
    start = 28 + length
    track = doc["asset"]["extras"]["speech"]
    view = doc["bufferViews"][track["bufferView"]]
    start += view.get("byteOffset", 0)
    audio = raw[start:start+view["byteLength"]]
    if hashlib.sha256(audio).hexdigest() != track["sha256"]:
        raise ValueError("The embedded soundtrack failed verification.")
    Path(output).write_bytes(audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", nargs="?", type=Path, default=ROOT/"runs/phrasing-review/professor-feedback")
    parser.add_argument("--style", choices=("realistic","animated"), default="realistic")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extract-audio", type=Path, metavar="GLB")
    args = parser.parse_args()
    if args.extract_audio is not None:
        extract_audio(args.extract_audio, args.output or args.extract_audio.with_suffix(".wav"))
    else:
        export(args.take, args.output, args.style)

"""Fit MakeHuman garments to the G1 and bind their continuous surfaces to its measured links."""
from pathlib import Path
from xml.etree import ElementTree as ET
import hashlib
import json

import mujoco
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "apparel"
OUTPUT = ASSETS / "fitted"
BODY_AXES = np.array([[0,0,1], [1,0,0], [0,1,0]])


def numbers(values):
    return " ".join(f"{v:.6g}" for v in np.asarray(values).ravel())


def read_obj(path):
    vertices, uv, faces, group = [], [], [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            vertices.append([float(k) for k in p[1:4]])
        elif p[0] == "vt":
            uv.append([float(k) for k in p[1:3]])
        elif p[0] == "g":
            group = p[1]
        elif p[0] == "f" and (path.name != "human.obj" or group == "body"):
            corners = [tuple(int(n)-1 for n in field.split("/")[:2]) for field in p[1:]]
            faces.extend([[corners[0], corners[j], corners[j+1]] for j in range(1,len(corners)-1)])
    return np.array(vertices), np.array(uv), np.array(faces)


def fit_proxy(name, vertices, xyz):
    """MakeHuman barycentric fitting with the hm08 per-axis offset scales."""
    scales = np.ones(3)
    remaining, fitted = len(xyz), []
    reading = False
    for line in (ASSETS / (name + ".mhclo")).read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        if p[0] in ("x_scale", "y_scale", "z_scale"):
            axis = "xyz".index(p[0][0])
            scales[axis] = abs(vertices[int(p[1]),axis] - vertices[int(p[2]),axis]) / float(p[3])
        elif p[0] == "verts":
            reading = True
        elif reading and p[0].isdigit():
            if len(p) == 1:
                fitted.append(vertices[int(p[0])])
            else:
                ids = [int(i) for i in p[:3]]
                fitted.append(np.array(p[3:6],float) @ vertices[ids] + scales * np.array(p[6:9],float))
            if len(fitted) == remaining:
                break
    if len(fitted) != remaining:
        raise ValueError("Missing garment attachment points: " + name)
    return np.asarray(fitted)


def unit(x):
    return x / np.linalg.norm(x)


def anatomical_map(point, end, target, target_end, width):
    direction = unit(end-point)
    other = unit(target_end-target)
    rotation = Rotation.align_vectors(other[None], direction[None])[0].as_matrix()
    longitudinal = np.linalg.norm(target_end-target) / np.linalg.norm(end-point)
    stretch = width * np.eye(3) + (longitudinal-width)*np.outer(direction,direction)
    linear = rotation @ stretch
    return linear, target - linear @ point


class Bind:
    def __init__(self, human):
        robot = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robot/scene.xml"))
        data = mujoco.MjData(robot)
        mujoco.mj_forward(robot,data)
        self.robot, self.rest = robot, data
        rig = json.loads((ASSETS / "rig.json").read_text())
        def source(name):
            j = rig["bones"][name]["head"]
            return human[rig["joints"][j]].mean(axis=0) @ BODY_AXES.T
        def target(name):
            return data.xpos[robot.body(name).id].copy()
        self.names, self.transforms, self.parts = [], [], {}
        def add(target_name, mapping):
            self.names.append(target_name)
            self.transforms.append(mapping)
        # The root, waist and collar keep the robot's proportions while retaining the shirt's modeled contours.
        # Preserve the vertical silhouette without adding a bend already present in the human neutral spine.
        trunk = (np.diag([.086,.087,.073]), np.array([-.018,0,1.132]) - np.diag([.086,.087,.073]) @ source("neck01"))
        add("pelvis",trunk)
        add("torso_link",trunk)
        for sign, side, suffix in ((1,"left","L"),(-1,"right","R")):
            def h(n):
                return source(n+"."+suffix)
            def g(n):
                return target(side+"_"+n+"_link")
            shoulder, elbow, wrist = h("upperarm01"), h("lowerarm01"), h("wrist")
            self.parts[side] = (shoulder,elbow,wrist)
            anchor = g("shoulder_roll")
            add(side+"_shoulder_yaw_link", anatomical_map(shoulder,elbow,anchor,g("elbow"),.082))
            add(side+"_elbow_link", anatomical_map(elbow,wrist,g("elbow"),g("wrist_yaw")+[.027,0,0],.079))
            add(side+"_wrist_yaw_link", anatomical_map(elbow,wrist,g("elbow"),g("wrist_yaw")+[.027,0,0],.079))
            hip, knee, ankle = h("upperleg01"), h("lowerleg01"), h("foot")
            hip_robot = g("hip_roll")+[0,0,.025]
            add(side+"_hip_yaw_link", anatomical_map(hip,knee,hip_robot,g("knee"),.081))
            add(side+"_knee_link", anatomical_map(knee,ankle,g("knee"),g("ankle_roll"),.079))
            shoe_scale = np.diag([.084,.078,.076])
            add(side+"_ankle_roll_link", (shoe_scale,g("ankle_roll")+[-.008,0,.024]-shoe_scale@ankle))
        raw = json.loads((ASSETS / "default_weights.mhw").read_text())["weights"]
        self.weights = np.zeros((len(human),len(self.names)))
        for bone, pairs in raw.items():
            side = "left" if bone.endswith(".L") else "right"
            family = bone.split(".")[0]
            if family.startswith("upperarm"):
                dest = side+"_shoulder_yaw_link"
            elif family.startswith("lowerarm"):
                dest = side+"_elbow_link"
            elif family.startswith(("wrist","finger","metacarpal")):
                dest = side+"_wrist_yaw_link"
            elif family.startswith("upperleg"):
                dest = side+"_hip_yaw_link"
            elif family.startswith("lowerleg"):
                dest = side+"_knee_link"
            elif family.startswith(("foot","toe")):
                dest = side+"_ankle_roll_link"
            elif family in ("root","spine05","spine04","pelvis"):
                dest = "pelvis"
            else:
                dest = "torso_link"
            values = np.asarray(pairs)
            self.weights[values[:,0].astype(int),self.names.index(dest)] += values[:,1]

    def skin(self, root, name, vertices, uv, faces, weights, material=None):
        if not len(faces):
            raise ValueError("No surfaces selected for " + name)
        unique, inverse = np.unique(faces.reshape(-1,2),axis=0,return_inverse=True)
        ids, tids = unique.T
        pts = vertices[ids] @ BODY_AXES.T
        w = weights[ids].copy()
        w[w<.004] = 0.
        w /= w.sum(axis=1, keepdims=True)
        rest = sum((pts @ a.T + b)*w[:,i,None] for i,(a,b) in enumerate(self.transforms))
        attrs = dict(name=name, group="1", vertex=numbers(rest), face=" ".join(map(str,inverse.flatten())))
        if material:
            texture_uv = uv[tids].copy()
            texture_uv[:,1] = 1 - texture_uv[:,1]
            attrs.update(material=material, texcoord=numbers(texture_uv))
        else:
            attrs.update(rgba=".71 .46 .35 1")
        element = ET.SubElement(root,"skin",attrs)
        for i, bone in enumerate(self.names):
            use = np.flatnonzero(w[:,i])
            if len(use):
                idx = self.robot.body(bone).id
                ET.SubElement(element,"bone",body=bone,bindpos=numbers(self.rest.xpos[idx]),bindquat=numbers(self.rest.xquat[idx]),
                              vertid=" ".join(map(str,use)),vertweight=numbers(w[use,i]))


def prepare():
    from concurrent.futures import ThreadPoolExecutor
    import requests
    manifest = json.loads((ROOT / "setup/apparel-assets.json").read_text())
    ASSETS.mkdir(parents=True,exist_ok=True)
    def fetch(row):
        path = ASSETS / row["file"]
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]:
            return
        response = requests.get(row["url"], timeout=(15,90))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest()!=row["sha256"]:
            raise ValueError("Unverified apparel asset " + row["file"])
        path.write_bytes(response.content)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,manifest))
    OUTPUT.mkdir(exist_ok=True)
    human, human_uv, skin_faces = read_obj(ASSETS / "human.obj")
    binding = Bind(human)
    usable = np.unique(skin_faces[:,:,0])
    usable = usable[binding.weights[usable].sum(axis=1) > .25]
    tree = cKDTree(human[usable])
    deform = ET.Element("deformable")
    attrs = []
    polo_reference=ASSETS/"polo-reference.png"
    for name in ("male_casualsuit01", "male_casualsuit06", "shoes02"):
        original,uv,faces = read_obj(ASSETS/(name+".obj"))
        fitted = fit_proxy(name,human,original)
        dist, nearest = tree.query(fitted,k=4)
        weight = 1/(dist+.015)**2
        transferred = (binding.weights[usable[nearest]]*weight[:,:,None]).sum(axis=1)/weight.sum(axis=1,keepdims=True)
        seams, corner_ids = np.unique(faces.reshape(-1,2), axis=0, return_inverse=True)
        tri = corner_ids.reshape(-1,3)
        graph = coo_matrix((np.ones(tri.size),(tri.ravel(),np.roll(tri,-1,axis=1).ravel())),shape=(len(seams),len(seams)))
        labels = connected_components(graph, directed=False)[1]
        face_labels = labels[tri[:,0]]
        selected = []
        for component in np.unique(face_labels):
            coordinates = original[seams[labels==component,0]]
            lo,hi = coordinates.min(0),coordinates.max(0)
            if name=="shoes02":
                part = "office_shoes"
            elif name=="male_casualsuit06" and lo[1] > -.1:
                part = "blue_shirt"
            elif name=="male_casualsuit01" and lo[1] < -3:
                part = "denim"
            elif name=="male_casualsuit01" and lo[1] > 5.9:
                part = "blue_collar"
            else:
                continue
            selected.append((part,component))
        for part in sorted({p for p,_ in selected}):
            subset = faces[np.isin(face_labels,[c for p,c in selected if p==part])]
            binding.skin(deform,part,fitted,uv,subset,transferred,part+"_fabric")
            tex = Image.open(ASSETS/(name+"_diffuse.png")).convert("RGB")
            tex.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            if part.startswith("blue"):
                gray = np.asarray(tex.convert("L"),float)
                if part=="blue_shirt":
                    # Replace the two stock shirt prints in the source UV sheet with continuous fabric tones.
                    for left,top,right,bottom in ((100,59,152,88),(226,61,326,105)):
                        x0,x1 = (int(i*gray.shape[1]/512) for i in (left,right))
                        y0,y1 = (int(i*gray.shape[0]/512) for i in (top,bottom))
                        t = np.linspace(0,1,y1-y0)[:,None]
                        gray[y0:y1,x0:x1] = (1-t)*gray[y0-1,x0:x1] + t*gray[y1,x0:x1]
                samples = uv[subset[:,:,1].ravel()] % 1
                ix = np.rint(samples[:,0] * (gray.shape[1]-1)).astype(int)
                iy = np.rint((1-samples[:,1]) * (gray.shape[0]-1)).astype(int)
                middle = np.median(gray[iy,ix])
                shade = np.clip((gray+8)/(middle+8),.25,1.8)**.80
                color = np.array([112.,146.,177.]) if part=="blue_shirt" else np.array([105.,137.,163.])
                tex = Image.fromarray((shade[:,:,None]*color).clip(0,255).astype("uint8"))
            if not (part.startswith("blue") and polo_reference.is_file()):
                tex.save(OUTPUT/(part+".png"),optimize=True)
            attrs.append(part)
    # Only the exposed arms come from the anatomical body surface. The head, hands and neck are articulated separately.
    arm_mask = np.zeros(len(human),bool)
    points = human @ BODY_AXES.T
    for side, (shoulder,elbow,wrist) in binding.parts.items():
        upper, fore = elbow-shoulder, wrist-elbow
        t1 = ((points-shoulder)@upper) / (upper@upper)
        t2 = ((points-elbow)@fore) / (fore@fore)
        nr = [binding.names.index(side+"_"+n+"_link") for n in ("shoulder_yaw","elbow","wrist_yaw")]
        arm_mask |= (binding.weights[:,nr].sum(1)>.50) & (t1>.25) & (t2<1.07)
    binding.skin(deform,"forearm_skin",human,human_uv,skin_faces[arm_mask[skin_faces[:,:,0]].all(axis=1)],binding.weights)
    # Cover the space revealed when the head rotates. The lower ring rests under
    # the polo and the narrow top stays inside the moving character's own neck.
    rings = [(1.075, -.006, .079, .108), (1.104, -.008, .062, .078),
             (1.129, -.008, .048, .057), (1.151, -.006, .038, .042),
             (1.181, -.004, .027, .032)]
    angles = np.linspace(0, 2*np.pi, 40, endpoint=False)
    vertices = np.vstack([np.column_stack([x + rx*np.cos(angles), ry*np.sin(angles),
                                           np.full(len(angles), z)]) for z, x, rx, ry in rings])
    triangles = []
    for level in range(len(rings)-1):
        for i in range(len(angles)):
            j = (i+1) % len(angles)
            lower, upper = level*len(angles), (level+1)*len(angles)
            triangles.extend(((lower+i, lower+j, upper+j), (lower+i, upper+j, upper+i)))
    throat = ET.SubElement(deform, "skin", name="throat_and_collar", group="1",
                           rgba=".54 .355 .28 1", vertex=numbers(vertices),
                           face=" ".join(str(index) for face in triangles for index in face))
    torso = binding.robot.body("torso_link").id
    ET.SubElement(throat, "bone", body="torso_link", bindpos=numbers(binding.rest.xpos[torso]),
                  bindquat=numbers(binding.rest.xquat[torso]),
                  vertid=" ".join(map(str,range(len(vertices)))), vertweight=" ".join(["1"]*len(vertices)))
    if polo_reference.is_file():
        from tempfile import TemporaryDirectory
        from character.apparel_texture import bake_polo
        with TemporaryDirectory(dir=OUTPUT,prefix=".polo-") as temp:
            stage=Path(temp)
            bake_polo(deform,attrs,stage,polo_reference)
            for image in stage.iterdir():
                image.replace(OUTPUT/image.name)
    (OUTPUT/"materials.json").write_text(json.dumps(attrs),encoding="utf-8")
    ET.ElementTree(deform).write(OUTPUT/"wardrobe.xml",encoding="utf-8")


def dress(root, bodies, wardrobe=None):
    def needs_build():
        if not (OUTPUT/"wardrobe.xml").is_file():
            return True
        ref=ASSETS/"polo-reference.png"
        if not ref.is_file():
            return False
        from character.apparel_texture import VERSION
        stamp=OUTPUT/"polo-material.json"
        if not stamp.is_file():
            return True
        desc=json.loads(stamp.read_text(encoding="utf-8"))
        return (desc.get("version")!=VERSION or
                desc.get("reference_sha256")!=hashlib.sha256(ref.read_bytes()).hexdigest())
    if wardrobe is None and needs_build():
        from filelock import FileLock
        with FileLock(str(ASSETS/"build.lock")):
            if needs_build():
                prepare()
    folder=Path(wardrobe) if wardrobe is not None else OUTPUT
    for body, element in bodies.items():
        if body not in ("pelvis", "torso_link") and not any(body.startswith(s+"_") for s in ("left","right")):
            continue
        for geom in list(element.findall("geom")):
            if geom.get("group") != "1" or geom.get("name"):
                continue
            if body=="torso_link" and geom.get("pos") and float(geom.get("pos").split()[-1]) >= .27:
                continue
            if "wrist" not in body:
                element.remove(geom)
    assets = root.find("asset")
    for name in json.loads((folder/"materials.json").read_text()):
        ET.SubElement(assets,"texture",name=name+"_texture",type="2d",file=str(folder/(name+".png")))
        ET.SubElement(assets,"material",name=name+"_fabric",texture=name+"_texture",specular=".04",shininess=".06")
    section = root.find("deformable")
    if section is None:
        root.append(ET.parse(folder/"wardrobe.xml").getroot())
    else:
        section.extend(ET.parse(folder/"wardrobe.xml").getroot())
    if wardrobe is not None and (folder/"hands.xml").is_file():
        from character.clay_portrait.hands import mount as mount_hands
        mount_hands(root,bodies,folder)


if __name__=="__main__":
    prepare()


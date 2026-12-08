"""Filter Kimodo G1 teaching demonstrations and encode them into native SONIC targets."""
import argparse
import json
from collections import Counter, defaultdict
import numpy as np
import pyarrow.parquet as pq
import mujoco
import onnx
from onnx.numpy_helper import to_array
from torch import nn
import torch
from tokenizers import Tokenizer

from training.curriculum import MOTIONS
from motion.sonic import ASSETS, ROOT, REST, FPS, body_metrics, g1_observations, session

FRAMES = 200
STRIDE = 4
MIRROR = np.r_[np.arange(6,12),np.arange(6),np.arange(12,15),np.arange(22,29),np.arange(15,22)]
SIGN = np.array(([1,-1,-1,1,1,-1]*2)+[-1,-1,1]+[1,-1,-1,1,-1,1,-1]*2)


class BatchEncoder:
    """Vectorize just the public mode-0 branch. Check it against the original ONNX session."""
    def __init__(self):
        graph = onnx.load(ASSETS/"model_encoder.onnx").graph
        values = {w.name:to_array(w) for w in graph.initializer}
        blocks = []
        for i in (0,2,4,6,8):
            prefix = f"module.encoders.g1.module.{i}"
            weight = torch.from_numpy(values[prefix+".weight"].copy())
            layer = nn.Linear(weight.shape[1],weight.shape[0])
            layer.weight.data.copy_(weight)
            layer.bias.data.copy_(torch.from_numpy(values[prefix+".bias"].copy()))
            blocks.append(layer)
            if i < 8:
                blocks.append(nn.SiLU())
        self.net = nn.Sequential(*blocks).eval()
        constants = {n.name:to_array(n.attribute[0].t).flatten()[0].item() for n in graph.node
                     if n.name in ("/quantizer/Constant_1","/quantizer/Constant_2","/quantizer/Constant_3","/quantizer/Constant_4")}
        self.params = [constants[f"/quantizer/Constant_{i}"] for i in range(1,5)]
        self.reference = session("model_encoder")

    @torch.inference_mode()
    def __call__(self, obs):
        x = np.concatenate((obs[:,4:584].reshape(-1,10,58),obs[:,601:661].reshape(-1,10,6)),axis=-1)
        z = self.net(torch.from_numpy(x.reshape(-1,640).copy()))
        bias,scale,offset,den = self.params
        return (torch.round(torch.tanh(z+bias)*scale-offset)/den).numpy()

    def verify(self, obs):
        ref = np.concatenate([self.reference.run(None,{"obs_dict":row[None]})[0] for row in obs])
        calculated = self(obs)
        agreement = np.mean(np.isclose(ref,calculated,atol=1.e-6))
        if agreement < .999 or np.max(abs(ref-calculated)) > 1/16+1.e-5:
            raise RuntimeError(f"Encoder verification failed: {agreement:.5f}")
        return float(agreement)


def reflected(q):
    out = q.copy()
    out[:,1] *= -1
    out[:,[4,6]] *= -1
    out[:,7:] = q[:,7:][:,MIRROR]*SIGN
    return out


def quality(label,q,model):
    # Compute scores only for dataset curation. Runtime sampling has no gesture lookup.
    metrics = body_metrics(model,q[::5])
    z, xyz, local = metrics["height"],metrics["points"],metrics["local"]
    if not np.isfinite(q).all() or z.min() < .46:
        return None
    lw = xyz[:,4,2]-xyz[:,2,2]
    rw = xyz[:,5,2]-xyz[:,3,2]
    if label=="wave_right":
        score = np.quantile(rw,.8) - max(0,np.quantile(lw,.8))
        return (label,score) if score > .015 else None
    if label=="arms_up":
        score = np.quantile(np.minimum(lw,rw),.8)
        return (label,score) if score>0 else None
    if label=="bow":
        score = metrics["pitch"].max()-metrics["pitch"][0]
        return (label,score) if score > .18 else None
    if label=="turn":
        delta = metrics["yaw"][-1]-metrics["yaw"][0]
        return ("turn_left" if delta>0 else "turn_right",abs(delta)) if abs(delta)>.5 else None
    if label=="spread":
        score = np.quantile(local[:,4,1]-local[:,5,1],.8)
        return (label,score) if score>.44 else None
    score = np.quantile(z,.90)-np.quantile(z,.10)
    return (label,score) if score>.09 else None


def sampled(q, phase):
    """Interpolate a reference trajectory; keep the quaternion on the unit sphere."""
    grid = np.arange(len(q))
    out = np.stack([np.interp(phase, grid, axis) for axis in q.T], axis=-1)
    out[:,3:7] /= np.linalg.norm(out[:,3:7],axis=1,keepdims=True)
    return out


def repeat_recorded_sweep(q, model):
    """Retime the observed elevated-hand sweep to include two visible reversals."""
    pts=body_metrics(model,q)["points"]
    height=pts[:,5,2]-pts[:,3,2]
    high=int(np.argmax(height))
    rises=np.flatnonzero(height[:high] > .015)
    if not len(rises) or high-int(rises[0])<8:
        return q
    low=int(rises[0])
    # Shape-preserving interpolation through observed frames. All joint positions
    # come from this same demonstration, including its return to rest.
    from scipy.interpolate import PchipInterpolator
    knots=[0,30,56,80,104,128,152,199]
    times=[0,low,high,low,high,low,high,len(q)-1]
    return sampled(q,PchipInterpolator(knots,times)(np.arange(FRAMES)))



def held_pose(joints, rng):
    # A neutral-to-pose transition for captures that begin in their target posture.
    # This is dataset construction; only the learned denoiser is shipped to inference.
    time = np.linspace(0, 1, FRAMES)
    ease = np.clip(np.minimum((time-.08)/rng.uniform(.19,.30), (.95-time)/rng.uniform(.20,.32)),0,1)
    ease = (ease**2*(3-2*ease))[:,None]
    neutral = np.r_[0,0,.78,1,0,0,0,REST]
    q = np.tile(neutral,(FRAMES,1))
    q[:,7:] += ease*(joints-REST)
    return q


def build(shards, per_motion):
    from hashlib import sha256
    model = mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    rng = np.random.default_rng(193)
    groups = defaultdict(list)
    fingerprints = set()
    counts = Counter()
    tasks = {0:"arms_up", 17:"arms_up", 1:"bow", 4:"squat", 16:"squat", 11:"spread", 20:"turn", 24:"wave_right"}
    mirrors = {"wave_right":"wave_left","turn_left":"turn_right","turn_right":"turn_left"}
    for path in sorted((ASSETS/"kimodo/data/chunk-000").glob("file-*.parquet"))[:shards]:
        t = pq.read_table(path,columns=["episode_index","frame_index","task_index","observation.state"])
        ids = t["episode_index"].to_numpy()
        frames = t["frame_index"].to_numpy()
        tasks_col = t["task_index"].to_numpy()
        poses = t["observation.state"].combine_chunks().flatten().to_numpy().reshape(-1,65)[:,:36]
        edges = np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]
        for a,b in zip(edges[:-1],edges[1:]):
            task = int(tasks_col[a])
            if task not in tasks or b-a!=199 or frames[a]!=0 or frames[b-1]!=198:
                continue
            q = poses[a:b].copy()
            fingerprint = sha256(np.round(q,3).tobytes()).digest()
            if fingerprint in fingerprints:
                counts["repeated"] += 1
                continue
            fingerprints.add(fingerprint)
            label = tasks[task]
            if label in ("spread","squat"):
                mm = body_metrics(model,q)
                if label=="spread":
                    # The published T pose is arms-down. A different recorded clip actually
                    # contains a two-arm extension. Extract the sampled arm configuration.
                    pts = mm["local"]
                    span = pts[:,4,1]-pts[:,5,1]
                    frame = span.argmax()
                    if span[frame] < .73:
                        continue
                    target = REST.copy()
                    target[15:] = q[frame,22:]
                else:
                    frame = np.argmin(mm["height"])
                    if mm["height"][frame]>.62:
                        continue
                    target = q[frame,7:]
                q = held_pose(target,rng)
                score = 1
            else:
                match = quality(label,q,model)
                if match is None:
                    counts["failed_fk"] += 1
                    continue
                label,score = match
                if label=="wave_right":
                    q=repeat_recorded_sweep(q,model)
            source = int(ids[a])
            groups[label].append((source,q,task))
            if label in mirrors:
                groups[mirrors[label]].append((source,reflected(q),task))
    # The published SONIC squat contains a full down/up cycle. Mix source families.
    sq = json.loads((ASSETS/"reference_squat.json").read_text())
    seq = np.c_[sq["root_pos"],sq["root_quat"],sq["joint_pos"]]
    deepest = int(np.argmin(seq[:,2]))
    start = max(0,deepest-100)
    end = min(len(seq)-1,deepest+106)
    for i in range(per_motion//3):
        q = sampled(seq,np.linspace(start+rng.integers(-5,6),end+rng.integers(-5,6),FRAMES))
        groups["squat"].append((-10001,q,99))
    for i in range(per_motion):
        # Small variations of a balanced standing reference.
        perturbed = REST+rng.normal(0,.012,REST.shape)
        groups["still"].append((-101-i,held_pose(perturbed,rng),100))
    missing=set(MOTIONS)-set(groups)
    if missing:
        raise ValueError(f"Missing usable behaviors {missing}")
    encoder = BatchEncoder()
    features,labels,source_ids,source_tasks,checks=[],[],[],[],[]
    classes=list(MOTIONS)
    sample_frames = np.arange(0,FRAMES,STRIDE)
    for label in classes:
        items=groups[label]
        rng.shuffle(items)
        for source,q,task in items[:per_motion]:
            # Small continuous time, phase and upper-body amplitude variation.
            rate = rng.uniform(.92,1.08)
            phase = np.clip((np.arange(FRAMES)-rng.uniform(-3,7))*rate,0,len(q)-1)
            q = sampled(q,phase)
            q[:,22:] = REST[15:] + (q[:,22:]-REST[15:])*rng.uniform(.94,1.04)
            obs=g1_observations(q[:,7:],q[:,3:7],sample_frames)
            if len(checks) <= len(set(labels)):
                checks.append(encoder.verify(obs[::8]))
            features.append(encoder(obs))
            labels.append(classes.index(label))
            source_ids.append(source)
            source_tasks.append(task)
        print(label,len(items),"available",labels.count(classes.index(label)),"encoded",flush=True)
    tok=Tokenizer.from_file(str(ROOT/"data/tokenizer.json"))
    text=np.zeros((len(classes),16,40),np.int32)
    for i,label in enumerate(classes):
        variants,caption,_=MOTIONS[label]
        sentences=[caption,*variants.split("|")]
        for j in range(text.shape[1]):
            ids=tok.encode(sentences[j%len(sentences)].casefold()).ids
            text[i,j,:len(ids)] = ids
    np.savez_compressed(ROOT/"data/motion.npz",tokens=np.array(features,np.float16),labels=labels,
                        source_ids=source_ids,source_tasks=source_tasks,text=text)
    manifest={"kimodo_revision":"3d5beac50fd7e740b9274a7c3b02a452195a9527","sha256_rounded_unique":len(fingerprints),
              "filters":dict(counts),"counts":dict(Counter(classes[i] for i in labels)),
              "source_tasks":dict(Counter(map(str,source_tasks))),"frames":FRAMES,"stride":STRIDE,"fps":FPS,
              "native_encoder_agreement_min":min(checks),"labels":classes,"per_motion":per_motion,"seed":193}
    (ROOT/"data/motion_summary.json").write_text(json.dumps(manifest,indent=2))
    print(manifest,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards",type=int,default=3)
    ap.add_argument("--per-motion",type=int,default=80)
    opt=ap.parse_args()
    torch.set_num_threads(5)
    build(opt.shards,opt.per_motion)


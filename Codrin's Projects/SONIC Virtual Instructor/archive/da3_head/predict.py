"""Run the original nine-view DA3-Small transformer locally on CPU and save dense depth/confidence and camera outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from omegaconf import OmegaConf
from safetensors.torch import load_file
import torch

from da3_head.fetch import DOWNLOAD, HF_MODEL, MODEL_REV, MODEL_SHA, OUT, SOURCE, SOURCE_REV, WEIGHTS


def normalized_cameras(extrinsics):
    # Match the published API's first-camera and median-baseline normalization before feeding the camera encoder.
    poses = extrinsics @ torch.linalg.inv(extrinsics[:, :1])
    distance = torch.linalg.inv(poses)[..., :3, 3].norm(dim=-1).median().clamp_min(0.1)
    poses[..., :3, 3] /= distance
    return poses


def similarity(src, dst):
    x=src-src.mean(0); y=dst-dst.mean(0)
    u, s, vt=np.linalg.svd(y.T@x); ref=np.eye(3); ref[2,2]=np.linalg.det(u@vt)
    r=u@ref@vt; scale=np.sum(s * np.diag(ref)) / np.sum(x*x)
    t=dst.mean(0)-scale*(r@src.mean(0))
    return scale, r, t


def camera_positions(extrinsics):
    rot=extrinsics[:, :3, :3]; t=extrinsics[:, :3, 3]
    return -np.einsum("nij,ni->nj", rot, t)


def run(mode, model, x, ex, k, size, prep):
    t0=time.monotonic()
    with torch.inference_mode():
        content=model(x, extrinsics=normalized_cameras(ex) if mode=="conditioned" else None,
                      intrinsics=k if mode=="conditioned" else None,
                      export_feat_layers=[], infer_gs=False, ref_view_strategy="first")
    out={name:value.detach().float().cpu().numpy()[0] for name,value in content.items() if isinstance(value,torch.Tensor)}
    print(mode,[(a,v.shape) for a,v in out.items()], "seconds",round(time.monotonic()-t0,1),flush=True)
    pred_e=out["extrinsics"]; pred_k=out["intrinsics"]; d=out["depth"]
    expected=camera_positions(prep["E"]);predicted=camera_positions(pred_e)
    scale,R,t=similarity(predicted,expected)
    aligned=(predicted @ R.T) * scale + t
    rmse=float(np.sqrt(np.mean(np.sum((aligned-expected)**2,axis=1))))
    real_z=[];predicted_orbit=[]
    for E,condE,m in zip(pred_e,prep["E"],prep["masks"]):
        assumed=-condE[2,:3]; extrap=R@(-E[2,:3]);real_z.append(np.degrees(np.arccos(np.clip(assumed@extrap,-1,1))))
        predicted_orbit.append(np.rad2deg(np.arctan2(extrap[0],extrap[2])))
    out["raw_to_registered_scale"]=scale;out["raw_to_registered_R"]=R;out["raw_to_registered_t"]=t
    out["depth_registered_units"]=(d*scale).astype("f4")
    np.savez_compressed(OUT/f"{mode}-{size}.npz",**out)
    report=dict(model=HF_MODEL,model_revision=MODEL_REV,checkpoint_sha256=MODEL_SHA,
                source_revision=SOURCE_REV,tensor_shape=list(x.shape),cpu_threads=torch.get_num_threads(),
                depth_confidence_keys=list(content),mode=mode,model_forward_seconds=round(time.monotonic()-t0,2),
                camera_fit_center_rmse_assumed_units=rmse,registered_head_height_estimate=.29,
                camera_view_angle_errors_degrees=np.round(real_z,2).tolist(),
                predicted_orbits_aligned_degrees=np.round(predicted_orbit,2).tolist(),raw_depth_scale=float(scale),
                confidence_median_inside=[float(np.median(c[m])) for c,m in zip(out["depth_conf"], prep["masks"])],
                median_surface_depth_in_registered_units=[float(np.median(z[m])) for z,m in zip(d*scale,prep["masks"])])
    (OUT/f"{mode}-prediction.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--size",type=int,default=336)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--mode",choices=("conditioned","free","both"),default="both");a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(193)
    sys.path[:0]=[str(DOWNLOAD/"python"), str(SOURCE/"src")]
    from depth_anything_3.cfg import create_object
    prep=np.load(OUT/f"inputs-{a.size}.npz")
    tensor=torch.from_numpy(prep["rgb"]).float().permute(0,3,1,2)/255
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
    x=((tensor-mean)/std)[None].contiguous();ex=torch.from_numpy(prep["E"])[None];k=torch.from_numpy(prep["K"])[None]
    config=json.loads((WEIGHTS/"config.json").read_text())["config"]
    model=create_object(OmegaConf.create(config))
    state={key.removeprefix("model."):value for key,value in load_file(WEIGHTS/"model.safetensors",device="cpu").items()}
    # Safetensors stores one copy of each shared parameter. The released dual head ties
    # the LayerNorm across its four output levels. Rebind only aliases verified by storage identity.
    expected=model.state_dict()
    exported_by_storage={expected[name].data_ptr():name for name in state}
    for name,param in expected.items():
        if name not in state:
            state[name]=state[exported_by_storage[param.data_ptr()]]
    model.load_state_dict(state,strict=True);model.eval();del state
    print(f"Loaded official weights, {sum(p.numel() for p in model.parameters()):,} parameters",flush=True)
    for mode in (("conditioned","free") if a.mode=="both" else (a.mode,)):
        run(mode,model,x,ex,k,a.size,prep)


if __name__=="__main__":main()


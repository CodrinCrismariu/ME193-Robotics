"""Retarget aligned BEAT2 recordings and encode them as word-, speech- and SONIC-frame triples."""
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from fetch_speech import OUT, REV
from prepare_motion import BatchEncoder
from retarget_speech import Retarget
from sonic import ASSETS, ROOT, FPS, g1_observations
from speech_features import RATE, Meaning, acoustic, waveform, word_grid


def main():
    torch.set_num_threads(5)
    manifest=json.loads((OUT/"manifest.json").read_text())
    model=mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    retarget=Retarget(model)
    encoder=BatchEncoder()
    meaning=Meaning()
    processed=[]
    cache=ROOT/"data/cospeech_clips"
    cache.mkdir(parents=True,exist_ok=True)
    for entry in manifest:
        ident=entry["id"]
        dest=cache/(ident+".npz")
        if not dest.exists():
            with np.load(OUT/"pose"/(ident+".npz"),allow_pickle=False) as raw:
                pose=raw["poses"]
                fps=float(np.asarray(raw["mocap_frame_rate"]).reshape(-1)[0])
            wav=waveform(OUT/"audio"/(ident+".wav"))
            words=word_grid(OUT/"words"/(ident+".TextGrid"))
            duration=min(len(pose)/fps,len(wav)/16000)
            times=np.arange(0,duration-.1,1/RATE)
            if len(times)<55 or not words:
                continue
            indices=(times*fps).round().astype(int).clip(0,len(pose)-1)
            q,errors=retarget(pose[indices,:66])
            if not np.isfinite(q).all():
                raise ValueError(f"Nonfinite reference for {ident}")
            grid=np.arange(len(times)*4)/FPS
            full=np.stack([np.interp(grid,times,col) for col in q.T],axis=1)
            obs=g1_observations(full,np.tile([1,0,0,0],(len(grid),1)),np.arange(0,len(grid),4))
            native=np.concatenate([encoder(obs[j:j+256]) for j in range(0,len(obs),256)])
            if not processed:
                encoder.verify(obs[:4])
            sem=meaning.frames(words,times)
            auditory=acoustic(wav,times,words)
            target=np.c_[native,q[:,12:]]
            np.savez(dest,features=np.c_[sem,auditory].astype(np.float16),target=target.astype(np.float16),
                     errors=np.array(errors),words=len(words))
        with np.load(dest) as clip:
            record={**entry,"frames":len(clip["target"]),"median_bone_angle_errors_deg":clip["errors"].tolist(),
                    "words":int(clip["words"])}
        processed.append(record)
        if len(processed)%12==0:
            print(f"{len(processed)}/{len(manifest)} clips, {sum(x['frames'] for x in processed)/RATE/60:.1f} minutes",flush=True)
    feats,targets,ends=[],[],[]
    for entry in processed:
        with np.load(cache/(entry["id"]+".npz")) as clip:
            feats.append(clip["features"])
            targets.append(clip["target"])
        ends.append(sum(x.shape[0] for x in targets))
    np.savez(ROOT/"data/cospeech.npz",features=np.concatenate(feats),target=np.concatenate(targets),ends=ends,
             train=np.array([e["split"]=="train" for e in processed]))
    report={"repo":"haiyangliu0/BEAT2","revision":REV,"feature_rate":RATE,"clips":processed,
            "train_minutes":sum(x["frames"] for x in processed if x["split"]=="train")/RATE/60,
            "val_minutes":sum(x["frames"] for x in processed if x["split"]=="val")/RATE/60}
    (ROOT/"data/cospeech_summary.json").write_text(json.dumps(report,indent=2))
    print("Total minutes",report["train_minutes"],report["val_minutes"],flush=True)


if __name__=="__main__":
    main()


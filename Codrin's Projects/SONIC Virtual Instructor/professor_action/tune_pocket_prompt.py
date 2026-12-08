"""Fit only a Pocket reference prompt to vetted Qwen speech."""
from argparse import ArgumentParser
from functools import partial
import hashlib
import json
from math import gcd
from pathlib import Path
import random

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F

from pocket_tts import TTSModel, export_model_state
from pocket_tts.data.audio_utils import end_on_pause
from pocket_tts.models.flow_lm import lsd_decode
from pocket_tts.models.text_chunking import prepare_text_prompt
from pocket_tts.modules.stateful_module import init_states


def waveform(path, rate, device):
    pcm, src_rate = sf.read(path, dtype="float32", always_2d=True)
    if pcm.shape[1] != 1:
        raise ValueError("Expected a mono reference or teaching recording")
    if src_rate != rate:
        divisor = gcd(src_rate, rate)
        pcm = resample_poly(pcm, rate//divisor, src_rate//divisor, axis=0)
    return torch.from_numpy(pcm.T.copy()).unsqueeze(0).to(device)


def pitch_track(audio,rate,frames,frame_rate):
    import parselmouth

    signal=parselmouth.Sound(audio[0,0].cpu().numpy(),sampling_frequency=rate)
    pitch=signal.to_pitch(time_step=.01,pitch_floor=65,pitch_ceiling=420)
    frequency=pitch.selected_array["frequency"]
    frame_ids=np.floor(pitch.xs()*frame_rate).astype(int)
    target=np.full(frames,np.nan,dtype="f4")
    for i in range(frames):
        voiced=frequency[(frame_ids==i)&(frequency>0)]
        if len(voiced)>=2:
            target[i]=12*np.log2(np.median(voiced)/110.)
    return torch.from_numpy(target).to(audio.device)


def latent_neighbors(sequence):
    padded=F.pad(sequence,(0,0,1,1))
    return torch.cat((padded[:-2],sequence,padded[2:]),dim=1)


def fit_pitch_readout(training,development):
    def examples(rows):
        latents=[]
        labels=[]
        for _,teacher,_,_,pitch in rows:
            voiced=pitch.isfinite()
            latents.append(latent_neighbors(teacher[0])[voiced])
            labels.append(pitch[voiced])
        return torch.cat(latents),torch.cat(labels)

    inputs,target=examples(training)
    heldout,heldout_pitch=examples(development)
    if min(len(target),len(heldout_pitch))==0:
        raise ValueError("Pitch supervision requires voiced teacher frames")
    center=inputs.mean(dim=0)
    scale=inputs.std(dim=0,unbiased=False).clamp_min(.02)
    x=(inputs-center)/scale
    mean=target.mean()
    system=x.T@x/len(x)+.05*torch.eye(x.shape[1],device=x.device)
    weights=torch.linalg.solve(system,x.T@(target-mean)/len(x))

    def predict(sequence):
        return (latent_neighbors(sequence)-center)@ (weights/scale)+mean

    heldout_prediction=(heldout-center)@(weights/scale)+mean
    error=(heldout_prediction-heldout_pitch).abs().mean().item()
    constant=(target.median()-heldout_pitch).abs().mean().item()
    summary=dict(training_voiced_frames=len(target),development_voiced_frames=len(heldout_pitch),
                 development_mae_semitones=error,constant_mae_semitones=constant)
    if not error<constant:
        raise ValueError("The latent pitch readout did not improve on a constant in development: "+str(summary))
    return predict,summary


def run(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    model = TTSModel.load_model(config=args.config, sampler_decode_steps=1).to(args.device).eval()
    model.requires_grad_(False)
    flow = model.flow_lm
    if flow.flow_type != "lsd":
        raise ValueError("This pilot uses the shipping one-step LSD sampler")

    reference_sha = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    rows = []
    for line in args.audit.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if row.get("split") != "train" or not row.get("accepted") or row["word_error"] != 0:
            continue
        if not 2.0 <= row["seconds"] <= 9.5:
            continue
        wav = args.waves/(row["id"]+".wav")
        if not wav.is_file() or not wav.with_suffix(".json").is_file():
            continue
        metadata = json.loads(wav.with_suffix(".json").read_text())
        if metadata.get("reference_sha256") == reference_sha:
            rows.append(row)
    random.shuffle(rows)
    if len(rows) < args.lines+args.dev:
        raise ValueError("Too few exact teacher recordings with the approved reference")

    with torch.no_grad():
        ref = waveform(args.reference, model.sample_rate, args.device)
        encoded = model._encode_audio(end_on_pause(ref[0],model.sample_rate).unsqueeze(0))
        scale = encoded.square().mean().sqrt().clamp_min(1e-4)
        data = []
        for row in rows[:args.lines+args.dev]:
            audio = waveform(args.waves/(row["id"]+".wav"),model.sample_rate,args.device)
            teacher = (model.mimi.encode_to_latent(audio)-flow.emb_mean)/flow.emb_std.clamp_min(1e-6)
            config = model.config
            text, _ = prepare_text_prompt(row["text"],config.pad_with_spaces_for_short_inputs,
                config.remove_semicolons,config.append_terminal_punctuation,config.capitalize_first_letter,
                config.replace_characters)
            text_embed = flow.conditioner(flow.conditioner.prepare(text).to(args.device))
            previous = torch.cat([flow.bos_emb.reshape(1,1,-1),teacher],dim=1)
            pitch=pitch_track(audio,model.sample_rate,teacher.shape[1],config.mimi.frame_rate) if args.pitch_weight else None
            data.append((row["id"],teacher,text_embed,previous,pitch))
    training, development = data[:args.lines],data[args.lines:]
    pitch_readout,pitch_diagnostic=None,None
    if args.pitch_weight:
        pitch_readout,pitch_diagnostic=fit_pitch_readout(training,development)
        print("Pitch readout",pitch_diagnostic,flush=True)
    delta = torch.nn.Parameter(torch.zeros_like(encoded))
    optimizer = torch.optim.Adam([delta],lr=args.lr)

    def prompt(change):
        result=encoded+scale*change
        return torch.cat([flow.bos_before_voice,result],1) if flow.insert_bos_before_voice else result

    def objective(example,change):
        _,teacher,text,previous,pitch = example
        history = flow.input_linear(previous)
        prefix = torch.cat([prompt(change),text],dim=1)
        hidden = flow.backbone(history,prefix,previous,model_state=None)
        predictor = partial(flow.flow_net,hidden[:,:-1].float().reshape(-1,hidden.shape[-1]))
        target=teacher.reshape(-1,teacher.shape[-1])
        first,second=(lsd_decode(predictor,torch.randn_like(target)*model.temp**.5) for _ in range(2))
        distance=lambda x:x.square().mean(dim=-1).clamp_min(1e-9).sqrt().mean()
        energy=.5*(distance(first-target)+distance(second-target)-distance(first-second))
        eos=flow.out_eos(hidden).squeeze(-1)
        stopping=.5*(F.softplus(eos[:,:-1]).mean()+F.softplus(-eos[:,-1]).mean())
        loss=energy+.02*stopping
        if pitch_readout is not None:
            voiced=pitch.isfinite()
            observed=pitch[voiced]
            if len(observed)>1:
                variation=(observed-observed.mean())/6
                estimates=[pitch_readout(draw)[voiced] for draw in (first,second)]
                pitch_loss=torch.stack([F.smooth_l1_loss((f0-f0.mean())/6,variation) for f0 in estimates]).mean()
                loss=loss+args.pitch_weight*pitch_loss
        return loss

    @torch.no_grad()
    def score():
        devices=[torch.device(args.device).index or 0] if str(args.device).startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(1003)
            return float(torch.stack([objective(item,delta) for item in development]).mean().item())

    @torch.no_grad()
    def export(name, change):
        embedding=prompt(change)
        state=init_states(flow,batch_size=1,sequence_length=embedding.shape[1])
        model._run_flow_lm_and_increment_step(model_state=state,audio_conditioning=embedding)
        export_model_state({key:{n:t.cpu().contiguous() for n,t in v.items()} for key,v in state.items()},
                           args.out/(name+".safetensors"))

    baseline=score()
    export("baseline",torch.zeros_like(delta))
    print("Frozen model ready",tuple(delta.shape),"initial development loss",baseline,flush=True)
    checkpoint, selected_loss, selected_step = delta.detach().clone(),baseline,0
    history=[]
    for step in range(1,args.steps+1):
        optimizer.zero_grad()
        loss=objective(random.choice(training),delta)+.08*delta.square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite prompt adaptation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta],.5)
        optimizer.step()
        if step%args.interval==0 or step==args.steps:
            value=score()
            history.append(dict(step=step,development=value))
            print("step",step,"development",value,flush=True)
            if value<selected_loss:
                checkpoint,selected_loss,selected_step=delta.detach().clone(),value,step
    export("adapted",checkpoint)
    info=dict(train_rows=[r[0] for r in training],dev_rows=[r[0] for r in development],
              warm_start_reference_sha256=reference_sha,frozen_model=True,trainable=delta.numel(),
              baseline=baseline,selected=selected_loss,selected_step=selected_step,
              delta_rms=checkpoint.square().mean().sqrt().item(),history=history,
              pitch_weight=args.pitch_weight,pitch_readout=pitch_diagnostic)
    (args.out/"training.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Selected",selected_step,"development",selected_loss,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("config","reference","audit","waves","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--lines",type=int,default=64)
    parser.add_argument("--dev",type=int,default=12)
    parser.add_argument("--steps",type=int,default=48)
    parser.add_argument("--interval",type=int,default=16)
    parser.add_argument("--lr",type=float,default=.012)
    parser.add_argument("--seed",type=int,default=1245)
    parser.add_argument("--pitch-weight",type=float,default=0.)
    run(parser.parse_args())

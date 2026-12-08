"""Distill the VITS acoustic mean with the phoneme clock and vocoder frozen."""
import argparse
from collections import Counter
import csv
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import re
import shutil

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from professor_action.piper_student import phonemes, read_rows, trainer_source


TECHNICAL = set("accelerometer calibrated encoder feedback gear gyroscope imu latency matrix "
                "microphone milliamps motor mqtt quaternion stereo torque transformer yaw".split())


def key(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def terms(row):
    return set(key(row["text"]).split()) & TECHNICAL


def select_rows(args):
    held_out = {key(row["text"]) for path in args.exclude for row in read_rows(path)}
    used = set(json.loads(args.original_receipt.read_text())["candidate_ids"])
    used.update(row["id"] for row in read_rows(args.previous_train))
    rows = [row for row in read_rows(args.manifest)
            if row["accepted"] and row["split"] == "train" and row["word_error"] == 0
            and 2 <= row["seconds"] <= 8 and 6 <= len(row.get("words",())) <= 26
            and key(row["text"]) not in held_out and (args.wavs/(row["id"]+".wav")).is_file()]
    frequency = Counter(term for row in rows for term in terms(row))
    random.Random(3084).shuffle(rows)
    new_technical = [r for r in rows if r["id"] not in used and terms(r)]
    old_technical = [r for r in rows if r["id"] in used and terms(r)]
    old_technical.sort(key=lambda row: min(frequency[term] for term in terms(row)))
    general = [r for r in rows if r["id"] not in used and not terms(r)]
    selected = new_technical + old_technical[:160] + general[:192]
    if len(selected) < 350 or len({key(row["text"]) for row in selected}) != len(selected):
        raise ValueError("Expected distinct clean Qwen training clips.")
    return selected, Counter(term for row in selected for term in terms(row))


@torch.no_grad()
def teacher_targets(generator, batch, rows, maximum_path, rate, hop):
    device = next(generator.parameters()).device
    text, mean, logs, mask = generator.enc_p(batch.phoneme_ids.to(device), batch.phoneme_lengths.to(device))
    _, posterior, _, audio_mask = generator.enc_q(batch.spectrograms.to(device), batch.spectrogram_lengths.to(device))
    latent = generator.flow(posterior, audio_mask)
    precision = torch.exp(-2*logs)
    likelihood = ((-.5*math.log(2*math.pi)-logs).sum(dim=1,keepdim=True)
                  + (-.5*latent.square()).transpose(1,2)@precision
                  + latent.transpose(1,2)@(mean*precision)
                  - .5*(mean.square()*precision).sum(dim=1,keepdim=True))
    alignment = maximum_path(likelihood, audio_mask.transpose(1,2)*mask)
    frame_weights = torch.ones(alignment.shape[:2],dtype=alignment.dtype)
    for i, row in enumerate(rows):
        for word in row["words"]:
            if key(word["text"]) in TECHNICAL:
                start = max(0, round(word["start"]*rate/hop))
                stop = round(word["end"]*rate/hop)
                frame_weights[i,start:stop] = 3.
    weighted = alignment*frame_weights.to(device).unsqueeze(2)
    counts = weighted.sum(dim=1).unsqueeze(1)
    targets = (weighted.transpose(1,2)@latent.transpose(1,2)).transpose(1,2)/counts.clamp_min(1)
    weight = counts/alignment.sum(dim=1).unsqueeze(1).clamp_min(1)*mask
    scale = logs.neg().exp().clamp(.3,3.)
    return text, mean, targets, mask, weight, scale


def objective(proj, batch, anchor=0.):
    text, baseline, target, mask, weight, scale = batch
    mean = proj(text)*mask
    error = nn.functional.smooth_l1_loss(mean*scale, target*scale, reduction="none")
    loss = error + anchor*((mean-baseline)*scale).square()
    return (loss*weight).sum()/(weight.sum()*mean.shape[1])


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def export_candidate(base, output, original, fitted, config, probes):
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    metadata = json.loads((base/"streaming.json").read_text())
    if any(metadata[key] != sha(base/name) for key,name in (
        ("source_sha256","professor.onnx"),("acoustic_sha256","acoustic.onnx"),("vocoder_sha256","vocoder.onnx"),
    )):
        raise ValueError("The selected base voice did not match its split-graph receipt.")
    for graph_name, hash_name in (("professor.onnx","source_sha256"),("acoustic.onnx","acoustic_sha256")):
        graph = onnx.load(base/graph_name)
        for kind in ("weight","bias"):
            tensor, = (x for x in graph.graph.initializer if x.name=="enc_p.proj."+kind)
            values = numpy_helper.to_array(tensor).copy()
            trained = fitted[kind]
            rows = len(trained)
            if len(values) != 2*rows:
                raise ValueError("Expected an unchanged mean and log-variance split.")
            np.testing.assert_allclose(values[:rows],original[kind],rtol=1e-6,atol=1e-7)
            values[:rows] = trained
            tensor.CopyFrom(numpy_helper.from_array(values,tensor.name))
        destination = output/graph_name
        onnx.save(graph,destination)
        onnx.checker.check_model(destination)
        metadata[hash_name] = sha(destination)
    shutil.copyfile(base/"professor.onnx.json",output/"professor.onnx.json")
    (output/"vocoder.onnx").symlink_to((base/"vocoder.onnx").resolve(strict=True))
    (output/"streaming.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf8")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(folder/"acoustic.onnx"),sess_options=options,
                                     providers=["CPUExecutionProvider"]) for folder in (base,output)]
    differences = []
    for text in probes:
        ids = np.array([phonemes(text,config)[0]],dtype="int64")
        feed = dict(input=ids,input_lengths=np.array([ids.shape[1]],dtype="int64"),
                    scales=np.array([0.,float(config["inference"]["length_scale"]),0.],dtype="float32"))
        (original_pcm,timing), (new_pcm,new_timing) = [session.run(None,feed) for session in sessions]
        np.testing.assert_array_equal(new_timing,timing)
        differences.append(float(np.mean(np.abs(original_pcm-new_pcm))))
    if not any(value>1e-6 for value in differences):
        raise ValueError("The exported acoustic change had no effect.")
    return dict(exact_timing_probes=len(differences), mean_latent_difference=float(np.mean(differences)),
                unchanged_vocoder_sha256=metadata["vocoder_sha256"])


def train(args):
    trainer_source()
    from piper.train.vits.dataset import UtteranceCollate, VitsDataModule
    from piper.train.vits.lightning import VitsModel
    from piper.train.vits.monotonic_align import maximum_path

    torch.set_num_threads(3)
    torch.manual_seed(3084)
    args.out.mkdir(parents=True,exist_ok=True)
    rows, coverage = select_rows(args)
    with (args.out/"clips.csv").open("w",encoding="utf8",newline="") as file:
        csv.writer(file,delimiter="|").writerows((row["id"]+".wav",row["text"]) for row in rows)
    config = json.loads((args.bundle/"professor.onnx.json").read_text())
    ids = args.out/"phonemes.json"
    ids.write_text(json.dumps(config["phoneme_id_map"]),encoding="utf8")
    rate, hop = config["audio"]["sample_rate"], 256
    data = VitsDataModule(
        csv_path=args.out/"clips.csv", audio_dir=args.wavs, cache_dir=args.cache,
        config_path=args.out/"professor.onnx.json", voice_name="professor-qwen",
        espeak_voice=config["espeak"]["voice"], sample_rate=rate, hop_length=hop, batch_size=10,
        num_workers=0, validation_split=.16, num_test_examples=2, trim_silence=False,
        segment_size=16384, vowel_clusters=json.dumps(sorted(config.get("vowel_clusters",[]))),
        phonemes_path=ids,
    )
    data.prepare_data()
    data.setup("fit")
    checkpoint = torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=True)
    names = inspect.signature(VitsModel.__init__).parameters
    params = {key:value for key,value in checkpoint["hyper_parameters"].items() if key in names and key!="dataset"}
    generator = VitsModel(**params).model_g
    generator.load_state_dict({name.removeprefix("model_g."):value for name,value in checkpoint["state_dict"].items()
                               if name.startswith("model_g.")})
    del checkpoint
    generator.cuda().requires_grad_(False).eval()
    original_proj = generator.enc_p.proj
    output_channels = original_proj.out_channels//2
    proj = nn.Conv1d(original_proj.in_channels,output_channels,kernel_size=1).cuda()
    with torch.no_grad():
        proj.weight.copy_(original_proj.weight[:output_channels])
        proj.bias.copy_(original_proj.bias[:output_channels])
    original = {name:value.detach().cpu().numpy().copy() for name,value in proj.state_dict().items()}
    by_text = {key(row["text"]):row for row in rows}
    base_collate = UtteranceCollate(is_multispeaker=False,segment_size=16384)

    def collate(batch):
        ordered = sorted(batch,key=lambda row:row.spec_length,reverse=True)
        return base_collate(ordered),[by_text[key(row.text)] for row in ordered]

    def prepare(dataset):
        return [teacher_targets(generator,batch,metadata,maximum_path,rate,hop)
                for batch,metadata in DataLoader(dataset,batch_size=10,collate_fn=collate)]

    training, validation = prepare(data.train_dataset),prepare(data.val_dataset)
    if len(training)<10 or len(validation)<3:
        raise ValueError("The acoustic fit needs independent cached training and validation clips.")
    del generator
    optimizer = torch.optim.AdamW(proj.parameters(),lr=.00015)

    @torch.no_grad()
    def error():
        return float(torch.stack([objective(proj,batch) for batch in validation]).mean())

    initial = best = error()
    best_epoch = 0
    fitted = original
    history = []
    for epoch in range(1,9):
        for index in torch.randperm(len(training)).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = objective(proj,training[index],anchor=.65)
            loss.backward()
            nn.utils.clip_grad_norm_(proj.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
        val = error()
        history.append(dict(epoch=epoch,validation_loss=val))
        print(history[-1],flush=True)
        if val<best:
            best,best_epoch=val,epoch
            fitted = {name:value.detach().cpu().numpy().copy() for name,value in proj.state_dict().items()}
    report = dict(clips=len(rows),train=len(data.train_dataset),validation=len(data.val_dataset),
                  technical_examples=coverage,parameters=sum(p.numel() for p in proj.parameters()),
                  initial_validation_loss=initial,best_validation_loss=best,best_epoch=best_epoch,epochs=history)
    if best_epoch:
        report.update(export_candidate(args.bundle,args.out,original,fitted,config,
                                       [row["text"] for row in read_rows(args.exclude[0])[:8]]))
    (args.out/"training.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("bundle","checkpoint","manifest","wavs","cache","original_receipt","previous_train","out"):
        parser.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    parser.add_argument("--exclude",type=Path,nargs="+",required=True)
    train(parser.parse_args())

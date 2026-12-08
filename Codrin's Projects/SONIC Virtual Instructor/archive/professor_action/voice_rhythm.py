"""Fine-tune the duration flow on aligned teacher audio with the rest of VITS frozen."""
import argparse
import csv
import inspect
import json
import math
from pathlib import Path

import torch

from professor_action.piper_student import read_rows, trainer_source


@torch.no_grad()
def teacher_durations(generator, batch, device, maximum_path):
    text, mean, log_scale, mask = generator.enc_p(batch.phoneme_ids.to(device), batch.phoneme_lengths.to(device))
    _, posterior, _, audio_mask = generator.enc_q(batch.spectrograms.to(device), batch.spectrogram_lengths.to(device))
    latent = generator.flow(posterior, audio_mask)
    precision = torch.exp(-2 * log_scale)
    log_likelihood = (
        (-.5 * math.log(2 * math.pi) - log_scale).sum(dim=1, keepdim=True)
        + (-.5 * latent.square()).transpose(1, 2) @ precision
        + latent.transpose(1, 2) @ (mean * precision)
        - .5 * (mean.square() * precision).sum(dim=1, keepdim=True)
    )
    attention = maximum_path(log_likelihood, (audio_mask.transpose(1, 2) * mask))
    return text, mask, attention.sum(dim=1).unsqueeze(1)


@torch.no_grad()
def timing_error(duration, batches):
    error, tokens = 0., 0.
    for text, mask, reference in batches:
        predicted = duration(text, mask, reverse=True, noise_scale=0).exp().ceil().clamp(min=1)
        error += float(((predicted.log() - reference.clamp(min=1).log()).abs() * mask).sum())
        tokens += float(mask.sum())
    return error / tokens


def train(args):
    trainer_source()
    from piper.train.vits.dataset import VitsDataModule
    from piper.train.vits.lightning import VitsModel
    from piper.train.vits.monotonic_align import maximum_path

    torch.set_num_threads(3)
    torch.manual_seed(3274)
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.manifest)
    if any(row["split"] != "train" or not row["accepted"] for row in rows):
        raise ValueError("Rhythm fitting takes only the vetted training split")
    with (args.out/"clips.csv").open("w", encoding="utf8", newline="") as file:
        csv.writer(file,delimiter="|").writerows((row["id"]+".wav",row["text"]) for row in rows)

    config = json.loads(args.config.read_text(encoding="utf8"))
    ids = args.out/"phonemes.json"
    ids.write_text(json.dumps(config["phoneme_id_map"]),encoding="utf8")
    config_path = args.out/"professor.onnx.json"
    data = VitsDataModule(
        csv_path=args.out/"clips.csv", audio_dir=args.wavs, cache_dir=args.cache,
        config_path=config_path, voice_name="professor-qwen", espeak_voice=config["espeak"]["voice"],
        sample_rate=config["audio"]["sample_rate"], batch_size=args.batch, num_workers=0,
        validation_split=.13, num_test_examples=2, trim_silence=False, length_bucketing=True,
        segment_size=16384, vowel_clusters=json.dumps(sorted(config.get("vowel_clusters",[]))),
        phonemes_path=ids,
    )
    data.prepare_data()
    data.setup("fit")
    checkpoint = torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=True)
    names = inspect.signature(VitsModel.__init__).parameters
    params = {key:value for key,value in checkpoint["hyper_parameters"].items() if key in names and key!="dataset"}
    generator = VitsModel(**params).model_g
    generator.load_state_dict({key.removeprefix("model_g."):value for key,value in checkpoint["state_dict"].items()
                               if key.startswith("model_g.")})
    if generator.n_speakers!=1 or not generator.use_sdp:
        raise ValueError("This fit requires the existing single-speaker stochastic duration model")
    generator.to(device).requires_grad_(False).eval()
    duration = generator.dp.requires_grad_(True)
    train_batches = [teacher_durations(generator,batch,device,maximum_path) for batch in data.train_dataloader()]
    val_batches = [teacher_durations(generator,batch,device,maximum_path) for batch in data.val_dataloader()]
    if not train_batches or not val_batches:
        raise ValueError("Expected nonempty independent rhythm training and validation batches")
    optimizer = torch.optim.AdamW(duration.parameters(),lr=.000055)
    baseline = timing_error(duration,val_batches)
    best = baseline
    selected_epoch = 0
    best_state = {name:value.detach().cpu().clone() for name,value in duration.state_dict().items()}
    epochs = []
    for epoch in range(1,args.epochs+1):
        duration.train()
        total = 0.
        for index in torch.randperm(len(train_batches)).tolist():
            text, mask, observed = train_batches[index]
            optimizer.zero_grad(set_to_none=True)
            loss = duration(text,mask,observed).sum()/mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(duration.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            total += float(loss)
        duration.eval()
        error = timing_error(duration,val_batches)
        epochs.append(dict(epoch=epoch,loss=total/len(train_batches),validation_log_frame_mae=error))
        print(epochs[-1],flush=True)
        if error < best:
            best = error
            selected_epoch = epoch
            best_state = {name:value.detach().cpu().clone() for name,value in duration.state_dict().items()}
    for name,value in best_state.items():
        checkpoint["state_dict"]["model_g.dp."+name] = value
    torch.save(checkpoint,args.out/"weights.ckpt")
    config_path.write_text(json.dumps(config,indent=2),encoding="utf8")
    (args.out/"training.json").write_text(json.dumps(dict(
        clips=len(rows),baseline_log_frame_mae=baseline,selected_log_frame_mae=best,epoch=selected_epoch,
        trained_parameters=sum(p.numel() for p in duration.parameters()),epochs=epochs),indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","config","manifest","wavs","cache","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--epochs",type=int,default=7)
    train(parser.parse_args())

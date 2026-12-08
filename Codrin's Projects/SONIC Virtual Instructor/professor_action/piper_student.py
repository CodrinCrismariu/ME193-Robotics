"""Fit a single-speaker Piper VITS voice to the audited private Qwen recordings."""
import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]


def trainer_source():
    import piper.train
    source = ROOT / "assets/tools/piper-trainer/src/piper/train"
    if not source.is_dir():
        raise FileNotFoundError("Stage the pinned Piper trainer first")
    piper.train.__path__.insert(0, str(source))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def phonemes(text, config):
    from piper.phonemize_espeak import EspeakPhonemizer
    from piper.phoneme_ids import phonemes_to_ids
    # This frontend is identical to the one the exported voice uses on the Uno.
    if not hasattr(phonemes, "engine"):
        phonemes.engine = EspeakPhonemizer()
    sentences = phonemes.engine.phonemize(
        config["espeak"]["voice"], text,
        vowel_clusters={tuple(pair) for pair in config.get("vowel_clusters", [])},
    )
    return [phonemes_to_ids(sentence, config["phoneme_id_map"]) for sentence in sentences]


def train(args):
    import lightning as L
    import soundfile as sf
    import torch
    trainer_source()
    from piper.train.vits.lightning import VitsModel
    from piper.train.vits.dataset import VitsDataModule

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    L.seed_everything(args.seed, workers=True)
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.base / "config.json").read_text(encoding="utf8"))
    flavor = sorted(config.get("vowel_clusters", []))
    available = [r for r in read_rows(args.manifest) if r["split"] == "train" and r["accepted"]]
    rng = random.Random(args.seed)
    rng.shuffle(available)
    chosen = available[:args.lines]
    test = read_rows(args.calibration)[:8]
    if len(chosen) != args.lines or {r["id"] for r in chosen} & {r["id"] for r in test}:
        raise ValueError("Insufficient distinct training examples or calibration overlap")
    with (args.out / "metadata.csv").open("w", newline="", encoding="utf8") as dest:
        writer = csv.writer(dest, delimiter="|")
        writer.writerows((r["id"]+".wav", r["text"]) for r in chosen)
    (args.out / "phonemes.json").write_text(json.dumps(config["phoneme_id_map"]), encoding="utf8")
    data = VitsDataModule(
        csv_path=args.out/"metadata.csv", audio_dir=args.wavs, cache_dir=args.cache,
        config_path=args.out/"professor.onnx.json", voice_name="professor-qwen",
        espeak_voice=config["espeak"]["voice"], sample_rate=config["audio"]["sample_rate"],
        batch_size=args.batch, num_workers=args.workers, validation_split=.014,
        num_test_examples=2, trim_silence=False, length_bucketing=True, segment_size=args.segment,
        vowel_clusters=json.dumps(flavor), phonemes_path=args.out/"phonemes.json",
    )
    base = torch.load(args.base/"base.ckpt", map_location="cpu", weights_only=True, mmap=True)
    names = inspect.signature(VitsModel.__init__).parameters
    params = {k:v for k,v in base["hyper_parameters"].items() if k in names and k!="dataset"}
    params.update(batch_size=args.batch, segment_size=args.segment, learning_rate=args.lr, learning_rate_d=args.lr*.5,
                  lr_decay=None, lr_decay_d=None, lr_final_ratio=.3, warmstart_ckpt=None,
                  vocoder_warmstart_ckpt=None, mos_metric=None)
    model = VitsModel(**params)
    model.load_state_dict(base["state_dict"], strict=True)
    del base
    if args.start:
        initial = torch.load(args.start, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(initial["state_dict"], strict=True)
        del initial

    with (args.base / "base.ckpt").open("rb") as stream:
        base_hash=hashlib.file_digest(stream, "sha256").hexdigest()
    info=dict(source_checkpoint_sha256=base_hash, candidate_ids=[r["id"] for r in chosen],
              hours=sum(r["seconds"] for r in chosen)/3600, generator_parameters=sum(p.numel() for p in model.model_g.parameters()),
              epochs=args.epochs, batch=args.batch, segment_samples=args.segment,
              calibration=[r["id"] for r in test], seed=args.seed,
              upstream_commit="ed9beda3d9c9afab03f6b61e06eb76b2d56e03dc")
    (args.out/"training.json").write_text(json.dumps(info,indent=2))

    class Samples(L.Callback):
        def on_fit_start(self, trainer, pl_module):
            with (args.out/"partitions.json").open("w") as stream:
                partitions = {}
                by_text = {row["text"]:row["id"] for row in chosen}
                for split in ("train", "val", "test"):
                    subset = getattr(data, split+"_dataset")
                    partitions[split] = [by_text[subset.dataset.utts[i].text] for i in subset.indices]
                json.dump(partitions, stream)

        def on_train_epoch_end(self, trainer, pl_module):
            epoch = trainer.current_epoch + 1
            print(f"epoch {epoch}/{args.epochs}, generator step {pl_module.true_global_step}",flush=True)
            if epoch not in {1, 5, 15, 35, 70, args.epochs}:
                return
            folder = args.out / f"epoch-{epoch:03d}"
            folder.mkdir(exist_ok=True)
            pl_module.model_g.eval()
            native_config = json.loads((args.out/"professor.onnx.json").read_text(encoding="utf8"))
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []), torch.inference_mode():
                for i,row in enumerate(test):
                    torch.manual_seed(731+i)
                    waves=[]
                    for sentence in phonemes(row["text"],native_config):
                        ids=torch.tensor([sentence], dtype=torch.long,device=pl_module.device)
                        wav=pl_module.model_g.infer(ids,torch.tensor([ids.shape[1]],device=ids.device),noise_scale=.667,
                                                    length_scale=1.,noise_scale_w=.8)[0]
                        waves.append(wav.flatten().cpu())
                    sf.write(folder/(row["id"]+".wav"),torch.cat(waves).numpy(),config["audio"]["sample_rate"])
            pl_module.model_g.train()
            interim=folder/"weights-partial.ckpt"
            trainer.save_checkpoint(interim, weights_only=True)
            interim.replace(folder/"weights.ckpt")
            (folder/"complete.json").write_text(json.dumps(dict(epoch=epoch,generator_step=pl_module.true_global_step)))

    runner = L.Trainer(accelerator=args.device, devices=1, max_epochs=args.epochs,
        default_root_dir=str(args.out), callbacks=[Samples()], logger=False, enable_progress_bar=False,
        enable_model_summary=False, enable_checkpointing=False, num_sanity_val_steps=0,
        check_val_every_n_epoch=5, limit_val_batches=3, precision=args.precision,
        deterministic=False, log_every_n_steps=10)
    runner.fit(model, datamodule=data)


def export(args):
    trainer_source()
    import torch
    from piper.train.export_onnx import main
    torch.set_num_threads(2)
    sys.argv = ["export_onnx", "--checkpoint", str(args.checkpoint), "--output-file", str(args.out)]
    main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    fit = sub.add_parser("train")
    for field in ("manifest","wavs","base","out","cache","calibration"):
        fit.add_argument("--"+field,type=Path,required=True)
    fit.add_argument("--start",type=Path)
    fit.add_argument("--device",choices=["cpu","gpu"],default="gpu")
    fit.add_argument("--threads",type=int,default=4)
    fit.add_argument("--workers",type=int,default=2)
    fit.add_argument("--batch",type=int,default=16)
    fit.add_argument("--segment",type=int,default=8192)
    fit.add_argument("--epochs",type=int,default=70)
    fit.add_argument("--lines",type=int,default=1280)
    fit.add_argument("--seed",type=int,default=1289)
    fit.add_argument("--lr",type=float,default=.00015)
    fit.add_argument("--precision",default="32-true")
    onnx = sub.add_parser("export")
    onnx.add_argument("--checkpoint",type=Path,required=True)
    onnx.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    train(args) if args.mode=="train" else export(args)


"""Adapt only the acoustic mean using recognition loss through the frozen voice."""
import argparse
import inspect
import json
from pathlib import Path
import random

import sherpa_onnx
import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.functional import resample
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from action_head.evaluation_weights import load_evaluator
from professor_action.compare_voice_whisper import NUMBERS, TECHNICAL, edit_count, normalized, occurrences
from professor_action.piper_student import phonemes, read_rows, trainer_source
from professor_action.voice_acoustic_prior import export_candidate, select_rows


class MeanProjection(nn.Module):
    def __init__(self, stock):
        super().__init__()
        self.stock=stock
        self.channels=stock.out_channels//2
        self.mean=nn.Conv1d(stock.in_channels,self.channels,1,device=stock.weight.device)
        with torch.no_grad():
            self.mean.weight.copy_(stock.weight[:self.channels])
            self.mean.bias.copy_(stock.bias[:self.channels])
        self.adapt=False

    def forward(self, text):
        reference=self.stock(text)
        if self.adapt:
            return torch.cat((self.mean(text),reference[:,self.channels:]),dim=1)
        return reference


def examples(rows, config, vocab):
    training, plain = [], []
    spelled = {value:word for word,value in NUMBERS.items()}
    for row in rows:
        if not 2<=row["seconds"]<=5:
            continue
        words=normalized(row["text"])
        if not words or any(word.isdigit() and word not in spelled for word in words):
            continue
        target="|".join(spelled.get(word,word) for word in words)
        ids=phonemes(row["text"],config)
        if len(ids)!=1 or any(char not in vocab for char in target):
            continue
        take=dict(id=row["id"],words=words,phonemes=ids,ctc=[vocab[char] for char in target])
        (training if set(words)&TECHNICAL else plain).append(take)
    randomizer=random.Random(6319)
    randomizer.shuffle(training)
    randomizer.shuffle(plain)
    if len(training)<112 or len(plain)<40:
        raise ValueError("The short pronunciation split lacks screened examples.")
    return training[:96]+plain[:32],training[96:112]+plain[32:40]


def tune(args):
    trainer_source()
    from piper.train.vits.lightning import VitsModel

    torch.set_num_threads(3)
    torch.manual_seed(6319)
    rows, _=select_rows(args)
    config=json.loads((args.bundle/"professor.onnx.json").read_text())
    reference_processor=Wav2Vec2Processor.from_pretrained(args.reader,local_files_only=True)
    vocab={symbol.lower():index for symbol,index in reference_processor.tokenizer.get_vocab().items()}
    training, development=examples(rows,config,vocab)
    recognizer=load_evaluator(Wav2Vec2ForCTC,args.reader).cuda().requires_grad_(False).eval()
    whisper=sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(args.whisper/"tiny.en-encoder.int8.onnx"),
        decoder=str(args.whisper/"tiny.en-decoder.int8.onnx"),
        tokens=str(args.whisper/"tiny.en-tokens.txt"),language="en",num_threads=2,
    )
    checkpoint=torch.load(args.checkpoint,map_location="cpu",mmap=True,weights_only=True)
    accepted=inspect.signature(VitsModel.__init__).parameters
    kwargs={k:v for k,v in checkpoint["hyper_parameters"].items() if k in accepted and k!="dataset"}
    generator=VitsModel(**kwargs).model_g
    generator.load_state_dict({key.removeprefix("model_g."):value for key,value in checkpoint["state_dict"].items()
                               if key.startswith("model_g.")})
    del checkpoint
    generator.cuda().requires_grad_(False).eval()
    projection=MeanProjection(generator.enc_p.proj)
    generator.enc_p.proj=projection
    model_config=config["inference"]
    rate=config["audio"]["sample_rate"]
    window=torch.hann_window(512,device="cuda")
    blank=recognizer.config.pad_token_id
    optimizer=torch.optim.AdamW(projection.mean.parameters(),lr=2e-5)
    original={key:value.detach().cpu().numpy().copy() for key,value in projection.mean.state_dict().items()}

    def render(example, fitted):
        projection.adapt=fitted
        torch.manual_seed(int(example["id"][:8],16))
        ids=torch.tensor(example["phonemes"],device="cuda")
        wave,_,mask,_=generator.infer(
            ids,torch.tensor([ids.shape[1]],device="cuda"),noise_scale=model_config["noise_scale"],
            length_scale=model_config["length_scale"],noise_scale_w=model_config["noise_w"],
        )
        return wave.reshape(-1),mask.shape[-1]

    def spectrum(wave):
        return torch.stft(wave,512,hop_length=128,window=window,return_complex=True).abs().log1p()

    @torch.no_grad()
    def validate(fitted):
        errors, terms, count=0,0,0
        for example in development:
            audio,_=render(example,fitted)
            stream=whisper.create_stream()
            stream.accept_waveform(16000,resample(audio,rate,16000).cpu().numpy())
            whisper.decode_stream(stream)
            heard=normalized(stream.result.text)
            errors+=edit_count(example["words"],heard)
            matched,total=occurrences(example["words"],heard,TECHNICAL.__contains__)
            terms+=matched
            count+=total
        return dict(errors=errors,terms=terms,term_count=count)

    args.out.mkdir(parents=True,exist_ok=True)
    baseline=validate(False)
    history=[]
    best=baseline
    selected=None
    print("baseline",baseline,flush=True)
    pairs={}
    order=list(range(len(training)))
    rng=random.Random(2038)
    steps=0
    for epoch in range(2):
        rng.shuffle(order)
        for start in range(0,len(order)-1,2):
            optimizer.zero_grad(set_to_none=True)
            count=0
            for index in order[start:start+2]:
                example=training[index]
                if index not in pairs:
                    with torch.no_grad():
                        stock,frames=render(example,False)
                        pairs[index]=None if len(stock)>rate*7.5 else (spectrum(stock).cpu(),frames,len(stock))
                if pairs[index] is None:
                    continue
                target_spectrum,frames,samples=pairs[index]
                audio,current_frames=render(example,True)
                if (current_frames,len(audio))!=(frames,samples):
                    raise ValueError("The fitted acoustic mean changed the speaking clock.")
                x=resample(audio,rate,16000)
                x=(x-x.mean())*torch.rsqrt(x.var(unbiased=False)+1e-7)
                prediction=recognizer(x.unsqueeze(0)).logits.float().log_softmax(dim=-1).transpose(0,1)
                targets=torch.tensor(example["ctc"],device="cuda")
                ctc=F.ctc_loss(prediction,targets,[prediction.shape[0]],[len(targets)],blank=blank,zero_infinity=True)
                anchor=F.l1_loss(spectrum(audio),target_spectrum.cuda())
                ((ctc+.4*anchor)/2).backward()
                count+=1
            if not count:
                continue
            nn.utils.clip_grad_norm_(projection.mean.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            steps+=1
            if steps%40==0:
                trial=validate(True)
                history.append(dict(updates=steps,**trial))
                print(history[-1],flush=True)
                if trial["errors"]<best["errors"] and trial["terms"]>=baseline["terms"]:
                    best=trial
                    selected={key:value.detach().cpu().numpy().copy() for key,value in projection.mean.state_dict().items()}
            if steps>=120:
                break
        if steps>=120:
            break
    report=dict(dataset=dict(training=len(training),development=len(development)), steps=steps,
                clock_protected=True, baseline=baseline, selected=best, history=history,
                skipped_long_examples=sum(value is None for value in pairs.values()))
    if selected is not None:
        report.update(export_candidate(args.bundle,args.out,original,selected,config,
                                       [row["text"] for row in read_rows(args.exclude[0])[:8]]))
    (args.out/"training.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("bundle","checkpoint","manifest","wavs","original_receipt","previous_train","reader","whisper","out"):
        parser.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    parser.add_argument("--exclude",type=Path,nargs="+",required=True)
    tune(parser.parse_args())

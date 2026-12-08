"""Fetch aligned English speech, words and human body motion from the BEAT2 authors."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import random
import requests
from fetch_assets import ROOT, download

REPO="haiyangliu0/BEAT2"
REV="8689ecb43513ba31964fd60e0ca69be02d3b0872"
BASE=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/beat_english_v2.0.0/"
OUT=ROOT/"assets/beat2"
PARTS={"pose":("smplxflame_30",".npz"),"words":("textgrid",".TextGrid"),"audio":("wave16k",".wav")}


def main():
    catalogue=requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",timeout=25)
    catalogue.raise_for_status()
    paths={f["rfilename"] for f in catalogue.json()["siblings"]}
    split=download((BASE+"train_test_split.csv",OUT/"split.csv"))
    groups=defaultdict(list)
    for r in csv.DictReader(split.read_text().splitlines()):
        i=r["id"]
        if r["type"] not in ("train","val","test") or i.split("_")[2]!="0":
            continue
        if all("beat_english_v2.0.0/"+folder+"/"+i+ext in paths for folder,ext in PARTS.values()):
            groups[(i.split("_")[0],r["type"])].append(i)
    rng=random.Random(4382)
    manifest=[]
    # Train and validation use disjoint full recordings; two whole speakers are reserved.
    speakers=sorted({s for s,_ in groups},key=int)
    reserved=set(speakers[3:5])
    for s in speakers:
        options=sorted(groups[(s,"test" if s in reserved else "train")])
        rng.shuffle(options)
        for i in options[:5 if s in reserved else 7]:
            manifest.append(dict(id=i,speaker=s,split="val" if s in reserved else "train"))
    if not manifest or not any(r["split"]=="val" for r in manifest):
        raise RuntimeError("The pinned data listing did not yield both train and validation.")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    files=[(BASE+sub+"/"+r["id"]+ext,OUT/k/(r["id"]+ext)) for r in manifest for k,(sub,ext) in PARTS.items()]
    print(f"Fetching {len(manifest)} aligned recordings from {len(speakers)} speakers.",flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download,files))


if __name__=="__main__":
    main()


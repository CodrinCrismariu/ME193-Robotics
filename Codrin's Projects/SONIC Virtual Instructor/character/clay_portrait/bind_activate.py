"""Mark the fully built and visually reviewed local clay portrait as the default instructor."""
import json
from character.clay_portrait.bind import ROOT,RIG,rig_info,sha
from character.clay_portrait.bind_acoustics import CHECKPOINT
from motion.sonic import ROOT as PROJECT

def activate():
    record=rig_info();required=[RIG/"lip-contact.npz",RIG/"incisor-edge.npy",ROOT/"wardrobe/wardrobe.xml",
        ROOT/"wardrobe/hands.xml",CHECKPOINT,PROJECT/"checkpoints/portrait-cmudict.dict.gz",
        PROJECT/"checkpoints/portrait-phoneme-shapes.npz"]
    for p in required:
        if not p.is_file():raise FileNotFoundError(p)
    sources={r:sha(ROOT/r/(r+".glb")) for r in ("face","hair")}
    if sources!=record["geometry_sources"]:raise ValueError("Rebuild the facial rig for the current authored models first.")
    data={"format":1,"description":record["component"],"geometry_sources":sources}
    out=ROOT/"selected.json";temp=out.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2),encoding="utf8");temp.replace(out)
    print(out,flush=True)
if __name__=="__main__":activate()

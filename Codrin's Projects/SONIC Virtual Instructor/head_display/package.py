"""Build the Uno Q bundle from the existing professor and edge checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from head_display.articulation import timeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/uno-face"
WEB = OUT / "web"
SOURCE = ROOT / "head_display"
SELECTED = ROOT/"checkpoints/professor-action/state-native"
LISTENING_FILES = ("listening-rest.npy", "listening-stop.onnx", "listening-anchor.onnx",
                   "listening-handoff.onnx", "listening-transition.json", "listening-history.npz")


def build_face_player():
    WEB.mkdir(parents=True,exist_ok=True)
    tools = ROOT / "assets/tools/spark-renderer"
    build = """const fs=require('fs');const esbuild=require('esbuild');
const out=esbuild.buildSync({stdin:{contents:fs.readFileSync(0,'utf8'),resolveDir:process.argv[1]},nodePaths:[require('path').join(process.cwd(),'node_modules')],
bundle:true,minify:true,legalComments:'inline',write:false});process.stdout.write(out.outputFiles[0].contents);"""
    result = subprocess.run(["node","-e",build,str(SOURCE)],input=(SOURCE/"face.js").read_bytes(),
                            stdout=subprocess.PIPE,cwd=tools,check=True)
    staged = WEB/"face.js.partial"
    staged.write_bytes(result.stdout)
    staged.replace(WEB/"face.js")
    shutil.copyfile(SOURCE/"index.html",WEB/"index.html")
    shutil.copyfile(SOURCE/"speech_input.js",WEB/"speech-input.js")
    display=WEB/"display"
    display.mkdir(exist_ok=True)
    shutil.copyfile(SOURCE/"asr_worker.js",display/"asr-worker.js")


def listening_files():
    for name in LISTENING_FILES:
        file = SELECTED/"listening"/name
        if file.is_file():
            yield file, "assets/edge-motion/tokens-native/listening/"+name


def listening_update(archive):
    """An overlay for an existing professor installation with its trained voice and motion policy."""
    if not (SELECTED/"listening/listening-stop.onnx").is_file():
        raise FileNotFoundError("A selected listening checkpoint is required")
    build_face_player()
    modules = ("feedback_publisher.py", "motion.py", "block_runtime.py", "token_runtime.py", "service.py",
               "streaming.py", "speech_activity.py", "listening_control.py", "playback_cancel.py",
               "remote_tokens.py", "standing-reference.npy")
    entries = [(SOURCE/name,"head_display/"+name) for name in modules]
    entries += [(WEB/name,"web/"+name) for name in ("face.js","index.html","speech-input.js")]
    entries += list(listening_files())
    archive.parent.mkdir(parents=True, exist_ok=True)
    staged = archive.with_suffix(".partial")
    with tarfile.open(staged,"w:gz",compresslevel=6) as out:
        for file, name in entries:
            out.add(file,arcname=name)
    with tarfile.open(staged,"r:gz") as built:
        if set(built.getnames()) != {name for _,name in entries}:
            raise ValueError("Incomplete listening update")
        for file,name in entries:
            if hashlib.sha256(built.extractfile(name).read()).digest() != hashlib.sha256(file.read_bytes()).digest():
                raise ValueError(f"Packaged bytes changed for {name}")
    staged.replace(archive)
    print(archive)


def main():
    build_face_player()
    clip = ROOT / "runs/mouth-speech-review/stereo/voice.wav"
    neutral = OUT/"build/capture/calibration.npz"
    welcome = OUT/"turns/welcome"
    welcome.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(clip,welcome/"voice.wav")
    (welcome/"face.json").write_text(json.dumps(timeline(clip,neutral),separators=(",",":")))
    cache = OUT/"build/voice-cache"
    cache.mkdir(parents=True,exist_ok=True)
    for folder in [clip.parent,ROOT/"runs/mouth-speech-review/fresh",ROOT/"runs/phrasing-review/professor-imu"]:
        meta = folder/"voice.json"
        if not meta.exists():continue
        data = json.loads(meta.read_text(encoding="utf8"))
        ref = data.get("reference_sha256")
        if ref!="1535f09f9f6ac52e1443610c3755a7aeac99b50949ed777ab0a6938aab1f5c9a":continue
        wav = folder/"voice.wav"
        if hashlib.sha256(wav.read_bytes()).hexdigest()!=data.get("output_sha256"):continue
        key=hashlib.sha256(data["spoken_text"].strip().encode()).hexdigest()
        target=cache/key
        target.mkdir(exist_ok=True)
        for name in ("voice.wav","voice.json"):shutil.copyfile(folder/name,target/name)
        (target/"face.json").write_text(json.dumps(timeline(wav,neutral),separators=(",",":")))
    project = ["language/__init__.py","language/edge_language.py","language/course_intent.py","language/teaching.py",
               "motion/__init__.py","motion/speech_features.py","motion/sonic_reference.py","head_display/mqtt_service.py",
               "character/__init__.py","character/clay_portrait/__init__.py","character/clay_portrait/bind_acoustics.py",
               "character/human_base/__init__.py","character/human_base/mouth_profile.py","data/tokenizer.json",
               "assets/semantics/model.onnx","assets/semantics/tokenizer.json"]
    weights=["edge.npz","teaching-edge.npz","course-intent.npz","portrait-acoustic-face.npz",
             "portrait-cmudict.dict.gz","portrait-phoneme-shapes.npz","vincent-reference-mouth.npz"]
    archive = OUT / "instructor.tar.gz"
    staged = archive.with_suffix(".partial")
    with tarfile.open(staged,"w:gz",compresslevel=3) as tar:
        for path in project+["checkpoints/"+name for name in weights]:tar.add(ROOT/path,arcname=path)
        runtime_modules = ("service", "voice", "vits_voice", "motion", "block_runtime", "native_action",
                           "token_runtime", "action_plan", "speech_cue", "articulation", "telemetry",
                           "phrases", "streaming", "tutor", "pocket", "install_pocket", "feedback_publisher",
                           "speech_activity", "listening_control", "tutor_tools", "trajectory", "trajectory_playback",
                           "kimodo_turn", "tutor_preview", "playback_cancel", "remote_tokens","board_io")
        for name in [*(module+".py" for module in runtime_modules), "lessons.json", "standing-reference.npy"]:
            tar.add(SOURCE/name,arcname="head_display/"+name)
        for file in ("face.js","professor.glb","index.html","speech-input.js"):tar.add(WEB/file,arcname="web/"+file)
        tar.add(welcome,arcname="turns/welcome")
        tar.add(cache,arcname="voice-cache")
        tar.add(neutral,arcname="calibration.npz")
        tar.add(OUT/"build/edge-motion",arcname="assets/edge-motion")
        for name in ("action-tokens.onnx","action-config.npz","action-plan.onnx","action-plan.npz","speech-cue.npz",
                     "state-decoder.onnx","listening.npy","listening-rest.npy","listening-stop.onnx"):
            if (SELECTED/name).is_file():
                tar.add(SELECTED/name, arcname="assets/edge-motion/tokens-native/"+name)
        for file, name in listening_files():
            tar.add(file, arcname=name)
        results=ROOT/"runs/action-head"
        if (results/"fullbody-export/block-cond.onnx").is_file():
            for name in ("block-cond.onnx","block-velocity.onnx","block-scales.npz","block-pose.onnx"):
                tar.add(results/"fullbody-export"/name,arcname="assets/edge-motion/fullbody/"+name)
            for name in ("native-action-head.onnx","native-action-head.initial.npy"):
                if (results/name).is_file():tar.add(results/name,arcname="assets/edge-motion/fullbody/"+name)

        tar.add(SOURCE/"README.md",arcname="README.md")
        for name in ("laptop.py","display_asr.py","display_server.py","display_certificate.py","install_display_assets.py"):
            tar.add(SOURCE/name,arcname="laptop/head_display/"+name)
        for name in ("index.html","face.js","professor.glb","speech-input.js","display"):
            tar.add(WEB/name,arcname="laptop/web/"+name)
        tar.add(ROOT/"board/Talk to Instructor.cmd",arcname="laptop/Talk to Instructor.cmd")
        tar.add(SOURCE/"bridge_main.py",arcname="app-lab/sonic-instructor/python/main.py")
        tar.add(SOURCE/"app.yaml",arcname="app-lab/sonic-instructor/app.yaml")
        tar.add(ROOT/"board/sketch",arcname="app-lab/sonic-instructor/sketch")
        tar.add(SOURCE/"setup.sh",arcname="setup.sh")
        for name in ("sonic-instructor-tutor.service", "sonic-instructor-mqtt.service"):
            tar.add(SOURCE/name,arcname=name)
        tar.add(SOURCE/"instructor.service",arcname="instructor.service")
    staged.replace(archive)
    print(archive)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--listening-update",type=Path,help="Build a small update for an existing instructor installation")
    args = ap.parse_args()
    if args.listening_update:
        listening_update(args.listening_update)
    else:
        main()

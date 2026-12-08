"""Collect this project's source, trained inference weights, metrics and spoken demos."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parent
FILES=["README.md","PROJECT_PLAN.md","Launch Instructor.cmd","requirements.txt","speak.ps1","assets.lock.json",
       "VOICE.md","performance-assets.json","voice-assets.json","world-assets.json","apparel-assets.json","assets/viewer/model-viewer.min.js","assets/viewer/LICENSE",
       "da3_head/camera_calibration.json","clay_portrait/CMUdict-LICENSE.txt",
       "checkpoints/portrait-acoustic-face.npz","checkpoints/portrait-phoneme-shapes.npz","checkpoints/portrait-cmudict.dict.gz",
       "checkpoints/vincent-reference-mouth.npz",
       "assets/tools/spark-renderer/package.json","assets/tools/spark-renderer/package-lock.json",
       "external_likeness/spz_tool/CMakeLists.txt","external_likeness/spz_tool/convert.cpp","external_likeness/spark_viewer.js",
       "checkpoints/semtalk_context.npz","checkpoints/facial-readout.npz","assets/apparel/polo-reference.png","hunyuan-assets.json","runs/phrasing-review/comparison.json","runs/phrasing-review/same-audio-comparison.mp4",
       "checkpoints/teaching.pt","checkpoints/teaching-edge.npz","checkpoints/course-intent.npz",
       "checkpoints/phrasing.npz","checkpoints/participation.npz","checkpoints/performer.pt",
       "runs/naturalness/two-takes.mp4","runs/naturalness/hand-comparison.gif","runs/naturalness/before-and-after.mp4","runs/naturalness/movement.json","runs/naturalness/conditioning.json",
       "runs/naturalness/teaching-evaluation.json","runs/naturalness/bilateral-training.log",
       "checkpoints/sft.pt","checkpoints/small/sft.pt","checkpoints/motion.pt","checkpoints/cospeech.pt","checkpoints/edge.npz",
       "data/tokenizer.json","data/pretrain.json","data/sft_summary.json","data/motion_summary.json","data/cospeech_summary.json",
       "runs/explaining/see-it.mp4","runs/explaining/evaluation.json","runs/evaluation.json","runs/edge_evaluation.json",
       "runs/mqtt-smoke.json","runs/uno-q-instructor.zip",
       "runs/mouth-speech-review/README.md","runs/mouth-speech-review/mouth-comparison.mp4",
       "runs/mouth-speech-review/articulation-frames.jpg","runs/mouth-speech-review/mouth-validation.json",
       "runs/mouth-speech-review/voice-evaluation.json","runs/mouth-speech-review/network-sizes.json",
       "runs/mouth-speech-review/media-checks.json","runs/mouth-speech-review/stereo/humanoid-and-voice.mp4",
       "runs/mouth-speech-review/stereo/portrait-final.mp4","runs/mouth-speech-review/stereo/Vincent.blend",
       "runs/mouth-speech-review/stereo/Professor.html","runs/mouth-speech-review/app-and-viewer-checks.json",
       "runs/mouth-speech-review/portable-geometry.json","runs/mouth-speech-review/browser/browser.json",
       "runs/mouth-speech-review/fresh/demo.mp4","runs/mouth-speech-review/fresh/voice-check.json"]


def main():
    files={ROOT/p for p in FILES}
    files.update(ROOT.glob("*.py"))
    for package in ("likeness","stylized","tripo_clay","view_likeness","external_likeness","da3_head","clay_portrait","human_base"):
        files.update(f for f in (ROOT/package).rglob("*") if f.is_file() and f.suffix in (".py",".md",".patch"))
    files.update(f for f in (ROOT/"assets/apparel/fitted").iterdir() if f.is_file())
    matched_baseline = ROOT/"runs/phrasing-review/previous"
    files.update(f for f in matched_baseline.rglob("*")
                 if f.is_file() and f.suffix in (".mp4",".json",".wav",".tsv",".txt",".npz"))
    files.update(f for f in (ROOT/"cluster").glob("*") if f.is_file())
    files.update(f for f in (ROOT/"uno_q").rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    files.update((ROOT/"runs/cluster-logs").glob("g1-*.log"))
    for name in ("feedback","imu","attention","bow-speaking","still-speaking","drift"):
        files.update((ROOT/"runs/explaining"/name).glob("*"))
    # The paired test can be rerun from these original voice and physics traces.
    baseline=ROOT/"runs/naturalness/before"
    files.update(f for f in baseline.rglob("*") if f.is_file() and f.suffix in (".mp4",".json",".wav",".tsv",".txt",".npz"))
    out=ROOT/"runs/instructor-project.zip"
    with TemporaryDirectory(prefix="instructor-archive-", dir=out.parent) as folder:
        staged=Path(folder)/out.name
        with ZipFile(staged,"w",ZIP_DEFLATED,compresslevel=5) as archive:
            for source in sorted(files):
                archive.write(source,source.relative_to(ROOT))
        with ZipFile(staged) as archive:
            corrupt=archive.testzip()
            if corrupt:
                raise ValueError(f"Archive verification failed for {corrupt}")
        staged.replace(out)
    print(out,out.stat().st_size)


if __name__=="__main__":
    main()


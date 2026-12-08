"""Create an Arduino App Lab project archive including the trained 1.92M model."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent

if __name__=="__main__":
    target=ROOT/"runs/uno-q-instructor.zip"
    files={"uno_q/app.yaml":"app.yaml","uno_q/main.py":"python/main.py",
           "uno_q/requirements.txt":"python/requirements.txt",
           "uno_q/sketch/sketch.ino":"sketch/sketch.ino","uno_q/sketch/sketch.yaml":"sketch/sketch.yaml",
           "course_intent.py":"python/course_intent.py","checkpoints/course-intent.npz":"python/checkpoints/course-intent.npz",
           "teaching.py":"python/teaching.py","checkpoints/teaching-edge.npz":"python/checkpoints/teaching-edge.npz",
           "edge_language.py":"python/edge_language.py","mqtt_service.py":"python/mqtt_service.py",
           "checkpoints/edge.npz":"python/checkpoints/edge.npz","data/tokenizer.json":"python/data/tokenizer.json"}
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target,"w",ZIP_DEFLATED) as output:
        for source,dest in files.items():
            output.write(ROOT/source,dest)
    with ZipFile(target) as check:
        if check.testzip():
            raise RuntimeError("UNO Q archive integrity check failed.")
    print(target)


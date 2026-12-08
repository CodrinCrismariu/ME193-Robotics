"""Stage the pinned public browser runtimes and the instructor's English ASR model."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
ASR = {
    "tiny.en-encoder.int8.onnx": "0ce578b827c94a961aacb8fa14b02f096504b337e5c94be37c36238cbe3e8bc6",
    "tiny.en-decoder.int8.onnx": "06c0e6ff6348d427e51839219d1c886c18cfdf411e629e33f5e1679bff9c1527",
    "tiny.en-tokens.txt": "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
}
SHERPA = (
    "https://registry.npmjs.org/sherpa-onnx/-/sherpa-onnx-2.0.3.tgz",
    "9937fb87a9c18f62bc9f1d2916ce652bdc90dfe25bbe9425e1147e88de0b5eb3",
)
VISION = (
    "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.21.tgz",
    "343736570f433c0100ffc360dbe70f09cc502a5fc573f5cd95954692edc9cfde",
)
POSIX = (
    "https://registry.npmjs.org/path-browserify/-/path-browserify-1.0.1.tgz",
    "74ad6965c6f8cb61d17b1798d48095c3238eca5707b517640a12150f17b8f93d",
)
BLAZEFACE = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
)


def fetch(url, digest):
    with urlopen(url,timeout=45) as response:
        data=response.read(12_000_000)
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(f"Upstream bytes changed for {url}")
    return data


def put(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    stage=path.with_suffix(path.suffix+".part")
    stage.write_bytes(data)
    stage.replace(path)


def runtime(root, package, members):
    with tarfile.open(fileobj=io.BytesIO(fetch(*package)),mode="r:gz") as archive:
        for name in members:
            with archive.extractfile("package/"+name) as source:
                put(root/name,source.read())


def browser_sherpa(folder):
    with tarfile.open(fileobj=io.BytesIO(fetch(*SHERPA)),mode="r:gz") as archive:
        for name in ("sherpa-onnx-asr.js","sherpa-onnx-wasm-nodejs.wasm"):
            with archive.extractfile("package/"+name) as source:
                put(folder/name,source.read())
        with archive.extractfile("package/sherpa-onnx-wasm-nodejs.js") as source:
            glue=source.read()
    start=b'FS.staticInit();if(ENVIRONMENT_IS_NODE){NODEFS.staticInit()}if(!ENVIRONMENT_IS_NODE)'
    end=b'FS[_key]=_wrapNodeError(NODERAWFS[_key])}'
    if glue.count(start)!=1 or glue.count(end)!=1:
        raise ValueError("The pinned sherpa runtime changed its filesystem initialization")
    before,tail=glue.split(start)
    _,after=tail.split(end)
    # Keep the browser virtual filesystem and leave host filesystem hooks inactive.
    put(folder/"sherpa-onnx-wasm-browser.js",before+b"FS.staticInit();"+after)


def install(web, whisper):
    for name, expected in ASR.items():
        source=whisper/name
        with source.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                raise ValueError(f"Unexpected Whisper model file {source}")
        target=web/"display/asr"/name
        if source.resolve()!=target.resolve():
            put(target,source.read_bytes())
    browser_sherpa(web/"display/asr")
    with tarfile.open(fileobj=io.BytesIO(fetch(*POSIX)),mode="r:gz") as archive:
        put(web/"display/asr/path-posix.js",archive.extractfile("package/index.js").read())
    runtime(web/"display/camera",VISION,("vision_bundle.mjs",*(f"wasm/vision_wasm_{mode}internal.{ext}"
                                  for mode in ("","nosimd_") for ext in ("js","wasm"))))
    put(web/"display/camera/blaze_face_short_range.tflite",fetch(*BLAZEFACE))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web",type=Path,default=ROOT/"runs/uno-face/web")
    parser.add_argument("--whisper",type=Path,required=True,help="Directory containing the instructor's three INT8 Whisper files")
    args=parser.parse_args()
    install(args.web,args.whisper)

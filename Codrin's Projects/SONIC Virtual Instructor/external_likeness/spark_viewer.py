"""Build a single offline Spark viewer for a Viewfinder SPZ and its calibrated images."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "assets/tools/spark-renderer"
PACKAGES = ("@sparkjsdev/spark@2.4.0", "three@0.180.0", "esbuild@0.25.11")


def calibrate(context):
    with ZipFile(context) as archive:
        frames = json.loads(archive.read("scene.json"))["frames"]
    cameras = [frame["camera"] for frame in frames]
    poses = [camera["extrinsics"] for camera in cameras]
    if any(pose["coordinateSystem"] != "rub" for pose in poses):
        raise ValueError("Expected Viewfinder right/up/back coordinates.")
    rotations = Rotation.from_quat([p["quaternion"] for p in poses]).as_matrix()
    positions = np.asarray([p["position"] for p in poses])
    rays = rotations[:, :, 2]
    normal = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
    target = np.linalg.solve(normal.sum(axis=0), np.einsum("nij,nj->i", normal, positions))
    up = rotations[:7, :, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    offset = positions[0] - target
    def position(angle):
        return (target + Rotation.from_rotvec(np.deg2rad(angle)*up).apply(offset)).tolist()
    k = cameras[0]["intrinsics"]
    fov = float(np.rad2deg(2*np.arctan(k["height"]/(2*k["fy"]))))
    return dict(target=target.tolist(), up=up.tolist(), fov=fov,
                positions={name:position(degrees) for name,degrees in
                           (("front",0),("three-quarter",-38),("side",-90),("rear",180))})


def bundle(install=False):
    if install:
        BUILD.mkdir(parents=True, exist_ok=True)
        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if not npm:
            raise RuntimeError("Install Node.js with npm to build Spark.")
        subprocess.run([npm,"install","--no-audit","--no-fund",*PACKAGES],cwd=BUILD,check=True)
    modules = BUILD / "node_modules"
    esbuild = modules / ".bin" / ("esbuild.cmd" if shutil.which("cmd.exe") else "esbuild")
    if not esbuild.exists():
        raise RuntimeError("Run the builder with --install once to install the pinned packages.")
    for name in PACKAGES:
        package,version = name.rsplit("@",1)
        if json.loads((modules/package/"package.json").read_text(encoding="utf8"))["version"] != version:
            raise RuntimeError(f"Expected {name}.")
    compiled = subprocess.run([str(esbuild),"--bundle","--format=iife","--minify","--legal-comments=inline",
                               "--platform=browser","--target=es2022","--log-level=warning"],
                              cwd=BUILD,input=Path(__file__).with_suffix(".js").read_bytes(),
                              capture_output=True,check=True).stdout.decode("utf8")
    notices = []
    for package in ("@sparkjsdev/spark","three"):
        notices.append((modules/package/"LICENSE").read_text(encoding="utf8"))
    return compiled, "\n\n".join(notices)


def build(spz, context, out, install):
    cfg = calibrate(context)
    javascript, notices = bundle(install)
    html = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Clay instructor · World Labs Viewfinder</title>
<style>
:root{color-scheme:dark;font:16px "Segoe UI",system-ui,sans-serif;background:#192224;color:#e8eeee}
*{box-sizing:border-box}body{margin:0}main{max-width:1250px;margin:auto;padding:1.2rem clamp(.75rem,3vw,2.6rem)}
h1{margin:0 0 .18em;font-size:clamp(1.4rem,3.1vw,2.1rem);font-weight:550;letter-spacing:-.035em}
header p,footer p{margin:0;color:#b6c7c9;font-size:.9rem}
#scene{height:clamp(380px,72vh,840px);background:#20292b;overflow:hidden;position:relative;border-radius:12px;margin:1rem 0}
canvas{display:block;width:100%;height:100%;touch-action:none}#status{position:absolute;inset:47% .7rem auto;text-align:center}
nav{display:flex;flex-wrap:wrap;gap:.45rem}button{background:#29383b;color:#e6eded;border:1px solid #506366;border-radius:7px;padding:.42em .9em;cursor:pointer;font:inherit}
button[aria-pressed="true"]{background:#c2d8d7;color:#203337}button:focus-visible{outline:3px solid #91cac7;outline-offset:2px}
footer p{margin-top:.7rem}@media(max-width:600px){#scene{height:62vh}button{font-size:.9rem}}
</style></head><body><main><header><h1>Clay instructor</h1><p>World Labs Viewfinder · Refined Gaussian splat</p></header>
<div id="scene" role="img" aria-label="Interactive three-dimensional clay head" aria-busy="true"><div id="status" role="status">Loading the head…</div></div>
<nav aria-label="Camera"><button data-view="front">Front</button><button data-view="three-quarter">Three-quarter</button>
<button data-view="side">Profile</button><button data-view="rear">Back</button><button id="spin" aria-pressed="false">Rotate</button></nav>
<footer><p>Drag to turn the head. Scroll or pinch to zoom.</p></footer></main>
<script type="application/json" id="cameras">CAMERA_JSON</script><script type="application/octet-stream" id="payload">SPZ_BYTES</script>
<script type="text/plain" id="licenses">SOURCE_LICENSES</script><script>JS_BUNDLE</script></body></html>"""
    html = html.replace("CAMERA_JSON",json.dumps(cfg)).replace("SPZ_BYTES",base64.b64encode(spz.read_bytes()).decode("ascii"))
    html = html.replace("SOURCE_LICENSES",notices).replace("JS_BUNDLE",javascript.replace("</script","<\\/script"))
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(html,encoding="utf8")
    print(out,out.stat().st_size)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spz",type=Path)
    parser.add_argument("context",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--install",action="store_true")
    args=parser.parse_args()
    build(args.spz,args.context,args.output,args.install)


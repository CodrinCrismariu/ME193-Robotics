"""Bake the established display portrait's lighting into the native iPhone GLB.

Run with the project Python environment. The browser, model and textures stay local.
"""
import base64
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

ROOT = Path(__file__).resolve().parents[2]
WEB_MODEL = ROOT / "runs/uno-face/web/professor.glb"
PHONE_MODEL = ROOT / "g1_presentation/ios/Professor/Resources/professor.glb"
THREE = ROOT / "assets/tools/spark-renderer"

BAKE = r"""
const canvas = document.querySelector('canvas');
createPortrait(canvas).then(portrait => {
  const {renderer, scene, camera, model} = portrait;
  const parts = [];
  model.traverse(part => { if (part.isMesh) parts.push(part); });
  portrait.render();
  const reference = canvas.toDataURL();
  renderer.shadowMap.autoUpdate = false;
  const background = scene.background;
  window.bake = index => {
    const part = parts[index];
    const material = part.material.clone();
    material.side = T.DoubleSide;
    material.depthTest = false;
    material.onBeforeCompile = shader => {
      shader.vertexShader = shader.vertexShader.replace(
        '#include <project_vertex>',
        '#include <project_vertex>\ngl_Position = vec4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 0.0, 1.0);'
      );
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <normal_fragment_begin>',
        T.ShaderChunk.normal_fragment_begin.replace('gl_FrontFacing ? 1.0 : - 1.0', '1.0')
      );
    };
    const original = part.material;
    part.material = material;
    for (const mesh of parts) mesh.visible = mesh === part;
    scene.background = null;
    const w = original.map?.image?.width ?? 512;
    const h = original.map?.image?.height ?? 512;
    renderer.setSize(w, h, false);
    portrait.render();
    const atlas = canvas.toDataURL();
    part.material = original;
    material.dispose();
    return atlas;
  };
  window.preview = async modelURL => {
    scene.remove(model);
    const baked = (await new GLTFLoader().loadAsync(modelURL)).scene;
    const materials = [];
    baked.traverse(part => {
      if (!part.isMesh) return;
      const original = part.material;
      part.material = new T.MeshBasicMaterial({map:original.map, toneMapped:false});
      materials.push(original);
    });
    scene.add(baked);
    scene.background = background;
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
    portrait.render();
    return [reference, canvas.toDataURL()];
  };
  window.meshCount = parts.length;
}).catch(error => { window.bakeError = error.stack; });
"""


@contextmanager
def browser_at(directory):
    class LocalFiles(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(LocalFiles, directory=directory))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    options = Options()
    for flag in ("--headless=new", "--window-size=800,940", "--force-device-scale-factor=1",
                 "--no-proxy-server", "--enable-unsafe-swiftshader"):
        options.add_argument(flag)
    chrome_root = Path(r"C:\Program Files\Google\Chrome\Application")
    drivers = sorted((Path.home() / ".cache/selenium/chromedriver/win64").glob("*/chromedriver.exe"),
                     reverse=True)
    if drivers:
        installed = chrome_root / drivers[0].parent.name.rsplit(".", 1)[0]
        builds = sorted(chrome_root.glob(installed.name + ".*"), reverse=True)
        if builds and (builds[0] / "chrome.exe").is_file():
            options.binary_location = str(builds[0] / "chrome.exe")
    try:
        service = Service(str(drivers[0])) if options.binary_location else None
        with webdriver.Chrome(options=options, service=service) as browser:
            browser.set_script_timeout(60)
            browser.get(f"http://127.0.0.1:{server.server_port}/")
            WebDriverWait(browser, 60).until(
                lambda driver: driver.execute_script("return window.meshCount || window.bakeError")
            )
            if error := browser.execute_script("return window.bakeError"):
                raise RuntimeError(error)
            yield browser
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def png_bytes(data_url):
    return base64.b64decode(data_url.split(",", 1)[1])


def fill_uv_edges(png):
    rgba = np.array(Image.open(BytesIO(png)).convert("RGBA"))
    outside = rgba[:, :, 3] < 250
    if outside.all():
        raise ValueError("Reference rendering did not produce a texture")
    # Extend border texels so filtering near UV seams never samples transparency.
    nearest = distance_transform_edt(outside, return_distances=False, return_indices=True)
    rgb = rgba[nearest[0], nearest[1], :3]
    image = BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    return image.getvalue()


def replace_textures(source, atlases):
    version, _, json_length = struct.unpack_from("<III", source, 4)
    if source[:4] != b"glTF" or version != 2:
        raise ValueError("The reference must be a glTF 2.0 binary")
    binary_at = 28 + json_length
    document = json.loads(source[20:20 + json_length])
    views = document["bufferViews"]
    images = document["images"]
    textures = document["textures"]
    meshes = document["meshes"]
    if len(atlases) != len(meshes):
        raise ValueError("Each mesh must have a baked texture")
    replacements = {}
    for mesh, png in zip(meshes, atlases, strict=True):
        primitive, = mesh["primitives"]
        material = document["materials"][primitive["material"]]
        surface = material["pbrMetallicRoughness"]
        if texture := surface.get("baseColorTexture"):
            view = images[textures[texture["index"]]["source"]]["bufferView"]
        else:
            view = len(views)
            views.append({"buffer": 0})
            textures.append({"source": len(images)})
            images.append({"bufferView": view, "mimeType": "image/png", "name": material["name"]})
            surface["baseColorTexture"] = {"index": len(textures) - 1}
        replacements[view] = png
        surface.pop("baseColorFactor", None)

    binary = bytearray()
    for index, view in enumerate(views):
        data = replacements.get(index)
        if data is None:
            start = binary_at + view.get("byteOffset", 0)
            data = source[start:start + view["byteLength"]]
        view["byteOffset"] = len(binary)
        view["byteLength"] = len(data)
        binary.extend(data)
        binary.extend(bytes(-len(binary) % 4))
    document["buffers"][0]["byteLength"] = len(binary)
    metadata = json.dumps(document, separators=(",", ":")).encode()
    metadata += b" " * (-len(metadata) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(metadata) + len(binary),
                        len(metadata), b"JSON") + metadata +
            struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def compare(reference_png, preview_png):
    reference = np.array(Image.open(BytesIO(reference_png)).convert("RGB"), dtype=np.int16)
    preview = np.array(Image.open(BytesIO(preview_png)).convert("RGB"), dtype=np.int16)
    face = (reference != reference[0, 0]).any(axis=2) & (preview != preview[0, 0]).any(axis=2)
    error = np.abs(reference[face] - preview[face])
    if error.size == 0:
        raise ValueError("No shared face pixels in the reference and baked preview")
    mean = error.mean()
    print(f"WebGL replay mean RGB error over {face.sum()} portrait pixels: {mean:.2f}/255")
    if mean > 10:
        raise ValueError("The baked portrait differs substantially from the reference")


def main():
    source = WEB_MODEL.read_bytes()
    with TemporaryDirectory(prefix="sonic-native-portrait-") as temporary:
        scratch = Path(temporary)
        scene = (ROOT / "head_display/portrait_scene.js").read_text(encoding="utf-8")
        scene = scene.replace("antialias:true,", "antialias:false, alpha:true, preserveDrawingBuffer:true,")
        scene = scene.replace("return {render,neutral};", "return {render,neutral,renderer,scene,camera,model};")
        shutil.copyfile(WEB_MODEL, scratch / "professor.glb")
        (scratch / "index.html").write_text(
            '<style>body{margin:0}canvas{width:390px;height:680px;display:block}</style>'
            '<canvas></canvas><script src="bake.js"></script>', encoding="utf-8")
        build = """const fs = require('fs');
require('esbuild').buildSync({stdin:{contents:fs.readFileSync(0,'utf8'),resolveDir:process.cwd()},
  bundle:true,outfile:process.argv[1]});"""
        subprocess.run(["node", "-e", build, str(scratch / "bake.js")], cwd=THREE,
                       input=(scene + BAKE).encode(), check=True)
        with browser_at(scratch) as browser:
            count = browser.execute_script("return window.meshCount")
            atlases = [fill_uv_edges(png_bytes(browser.execute_script("return window.bake(arguments[0])", index)))
                       for index in range(count)]
            baked = replace_textures(source, atlases)
            (scratch / "baked.glb").write_bytes(baked)
            preview = browser.execute_async_script(
                "const done = arguments[0]; window.preview('/baked.glb').then(done, e => done(e.stack));")
            if isinstance(preview, str):
                raise RuntimeError(preview)
            compare(*map(png_bytes, preview))
            pending = PHONE_MODEL.with_suffix(".partial")
            pending.write_bytes(baked)
            pending.replace(PHONE_MODEL)


if __name__ == "__main__":
    main()


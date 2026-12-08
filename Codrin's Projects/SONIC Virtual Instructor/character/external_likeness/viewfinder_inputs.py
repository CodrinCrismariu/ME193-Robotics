"""Prepare the private clay illustration set for a local test or a Viewfinder import."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
REGISTRATIONS = ROOT / "assets/likeness/private/stylized/image-reconstruction/views"
DEST = ROOT / "assets/likeness/private/viewfinder-inputs"
VIEWS = (
    ("front", "clay-reverse-0"), ("turn-left", "clay-reverse-1"),
    ("profile-left", "clay-reverse-2"), ("rear", "clay-reverse-3"),
    ("rear-right", "clay-right-3"), ("profile-right", "clay-right-2"),
    ("turn-right", "clay-right-1"), ("crown-front", "clay-crown-0"),
    ("crown-rear", "clay-crown-1"),
)
SIZE = (528, 704)


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for index, (name, panel) in enumerate(VIEWS, start=1):
        with np.load(REGISTRATIONS / (panel + ".npz"), allow_pickle=False) as guide:
            rgb = Image.fromarray(guide["rgb"])
            alpha = Image.fromarray(np.uint8(guide["labels"] > 0) * 255)
        bounds = alpha.getbbox()
        if not bounds:
            raise ValueError(f"Empty foreground in {panel}")
        rgb, alpha = rgb.crop(bounds), alpha.crop(bounds)
        # Keep the complete hair, chin and neck on the service's portrait grid.
        # A common matte removes background cues from independent illustrated panels.
        ratio = min(.90 * SIZE[0] / rgb.width, .86 * SIZE[1] / rgb.height)
        shape = (round(rgb.width * ratio), round(rgb.height * ratio))
        rgb = rgb.resize(shape, Image.Resampling.LANCZOS)
        alpha = alpha.resize(shape, Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(.35))
        frame = Image.new("RGB", SIZE, (31, 45, 48))
        frame.paste(rgb, ((SIZE[0] - shape[0]) // 2, (SIZE[1] - shape[1]) // 2), alpha)
        path = dest / f"{index:02d}-{name}.png"
        frame.save(path)
        records.append(dict(file=path.name, source_panel=panel,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (dest / "views.json").write_text(json.dumps({
        "resolution": SIZE, "kind": "Generated clay artwork",
        "held_out": "clay-withheld.png is excluded from this set.",
        "views": records,
    }, indent=2), encoding="utf-8")
    archive = dest / "viewfinder-clay-views.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=4) as z:
        for entry in records:
            z.write(dest / entry["file"], entry["file"])
        z.write(dest / "views.json", "views.json")
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("The image bundle failed verification")
    print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    prepare(parser.parse_args().output)

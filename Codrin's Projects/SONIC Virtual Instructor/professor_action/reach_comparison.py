"""Render a command-only comparison initialized from matched saved board history."""
import argparse
import hashlib
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from head_display.record_simulation import font, studio_lighting
from professor_action.novel_eval import Landmarks


def main(args):
    report = json.loads(args.report.read_text(encoding="utf-8-sig"))
    results = report["trajectories"]
    if report["clock"] != "command-only isolation, onset at response sample zero":
        raise ValueError("Expected a command-only trace initiated at response zero")
    landmarks = Landmarks()
    model = landmarks.m
    studio_lighting(model)
    width, height = 448, 396
    canvas_height, fps, frames = 522, 25, 125
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 146, -8, 2.36
    keys = ("behind-1", "crown-1", "knee-1", "shoulder-1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.trace, allow_pickle=False) as trace, mujoco.Renderer(model, width=width, height=height) as scene:
        writer = imageio_ffmpeg.write_frames(str(args.output), (2*width, canvas_height), fps=fps,
            codec="libx264", quality=7, macro_block_size=2, ffmpeg_log_level="error")
        writer.send(None)
        try:
            for key in keys:
                family = key.split("-")[0]
                row = results[key]
                times = trace[key + "_t"] + .02
                baseline = trace[key + "_baseline"][1:]
                candidate = trace[key + "_candidate"][1:]
                for offset in np.arange(frames) / fps:
                    idx = min(int(np.searchsorted(times, offset)), len(times) - 1)
                    panel = Image.new("RGB", (2*width, canvas_height), "#15232b")
                    draw = ImageDraw.Draw(panel)
                    draw.text((14, 7), "Command-only diagnostic  /  Matched board history  /  Command at t = 0",
                              fill="#a9cdc9", font=font(16, True))
                    draw.text((2*width-14, 7), f"{offset:.2f} s", fill="#a9cdc9", font=font(16), anchor="ra")
                    if draw.textlength(row["prompt"], font=font(18, True)) > 2*width - 28:
                        raise ValueError(f"The prompt would be cropped in {key}")
                    draw.text((14, 31), row["prompt"], fill="white", font=font(18, True))
                    draw.text((14, 57), "Earlier policy replay", fill="#d3e1e5", font=font(17))
                    draw.text((width+14, 57), "Experimental contact policy", fill="#d3e1e5", font=font(17))
                    # The matched camera follows the baseline root on both sides.
                    cam.lookat[:] = [*baseline[idx, :2], .75]
                    for j, poses in enumerate((baseline, candidate)):
                        data.qpos[:] = poses[idx]
                        mujoco.mj_forward(model, data)
                        scene.update_scene(data, camera=cam)
                        panel.paste(Image.fromarray(scene.render()), (j*width, 84))
                        margin = landmarks.margin(family, poses[idx])
                        status = "Inside target" if margin >= 0 else "Outside target"
                        branch = "replayed" if j == 0 else "candidate"
                        text = f"{status}  /  Full-trace hold {row[branch]['hold_s']:.2f} s"
                        draw.text((14 + j*width, 489), text, font=font(16),
                                  fill="#9de8b4" if margin >= 0 else "#c5ced1")
                    writer.send(np.asarray(panel))
        finally:
            writer.close()
    summary = dict(scope=report["scope"], clock=report["clock"], silent=True,
                   frame_size=[2*width, canvas_height], fps=fps, video_frames=frames*len(keys),
                   seconds=frames*len(keys)/fps, source_trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                   source_report_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
                   panels=[dict(label=key, prompt=results[key]["prompt"], at_s=i*frames/fps,
                                replayed=results[key]["replayed"], candidate=results[key]["candidate"],
                                candidate_trigger_s=results[key]["trigger_s"]) for i,key in enumerate(keys)])
    args.output.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "trace", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())

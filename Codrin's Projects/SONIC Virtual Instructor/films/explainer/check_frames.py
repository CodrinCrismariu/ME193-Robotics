"""Grab frames from a rendered video and tile them into one labelled contact sheet for visual review.

    python films/explainer/check_frames.py VIDEO OUT.png [--every 2] [--times 1.5,3,4.2]
"""
import argparse

import av
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("out")
    parser.add_argument("--every", type=float, default=2.0)
    parser.add_argument("--times", default="")
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()
    with av.open(args.video) as box:
        stream = box.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else float(box.duration / 1e6)
        times = [float(x) for x in args.times.split(",") if x] or [i * args.every for i in range(int(duration / args.every) + 1)]
        frames, wanted = [], sorted(times)
        for frame in box.decode(stream):
            t = float(frame.pts * stream.time_base)
            while wanted and t >= wanted[0]:
                frames.append((wanted.pop(0), frame.to_image()))
            if not wanted:
                break
    w = args.width
    h = round(w * frames[0][1].height / frames[0][1].width)
    rows = (len(frames) + args.cols - 1) // args.cols
    sheet = Image.new("RGB", (args.cols * w, rows * (h + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (t, image) in enumerate(frames):
        x, y = (i % args.cols) * w, (i // args.cols) * (h + 22)
        sheet.paste(image.resize((w, h)), (x, y + 22))
        draw.text((x + 6, y + 4), f"t={t:.1f}s", fill="black")
    sheet.save(args.out)
    print(f"{len(frames)} frames, video {duration:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()

"""Join the three real, spoken simulator recordings into one short viewing clip."""
from pathlib import Path
import subprocess
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parent

if __name__=="__main__":
    directory=ROOT/"runs/explaining"
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    clips=["feedback","imu","bow-speaking"]
    target=directory/"see-it.mp4"
    cmd=[ffmpeg,"-hide_banner","-loglevel","error","-y"]
    for name in clips:
        cmd.extend(["-i",str(directory/name/"demo.mp4")])
    # Pad the spoken track to the rendered video duration before the next question.
    import json
    filters=[]
    inputs=[]
    for i,name in enumerate(clips):
        r=json.loads((directory/name/"result.json").read_text())
        duration=r["video_frames"]/r["video_fps"]
        filters.append(f"[{i}:a]apad,atrim=duration={duration},asetpts=PTS-STARTPTS[a{i}]")
        inputs.append(f"[{i}:v][a{i}]")
    filters.append("".join(inputs)+f"concat=n={len(clips)}:v=1:a=1[v][a]")
    cmd.extend(["-filter_complex",";".join(filters),"-map","[v]","-map","[a]","-c:v","libx264",
                "-crf","19","-threads","2","-c:a","aac","-movflags","+faststart",str(target)])
    subprocess.run(cmd,check=True)
    subprocess.run([ffmpeg,"-loglevel","error","-i",str(target),"-map","0:v","-map","0:a",
                    "-f","null","-"],check=True)
    print(target)


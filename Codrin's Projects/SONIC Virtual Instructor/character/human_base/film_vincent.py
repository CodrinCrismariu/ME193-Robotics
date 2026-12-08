"""Render the actual native Blender mesh and packed voice to an ordinary H.264 movie.

Project Python example:
    python character/human_base/film_vincent.py Professor.blend lesson.mp4 --camera Teaching
Quick samples every third keyed pose; --stride 1 renders each timeline frame.
"""
import argparse,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CREDIT=('Vincent © Blender Foundation / Blender Cloud. Design: Matías Mendiola. '
        'Model and textures: Andy Goralczyk. Rig: Juan Pablo Bouza. '
        'Professor adaptation of geometry, materials and performance. '
        'https://studio.blender.org/characters/vincent/v1/ | '
        'https://creativecommons.org/licenses/by/4.0/')
def args(argv):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--quality',choices=('quick','full'),default='quick')
    p.add_argument('--camera',choices=('Teaching','Full character','Portrait','Reference front','Lesson'),default='Teaching')
    p.add_argument('--size',type=int,nargs=2);p.add_argument('--samples',type=int)
    p.add_argument('--stride',type=int);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--mute',action='store_true');p.add_argument('--blender',type=Path)
    p.add_argument('--work',type=Path,help=argparse.SUPPRESS)
    return p.parse_args(argv)
def blender_bin(chosen):
    if chosen:return chosen.resolve()
    env=os.environ.get('BLENDER_EXE');installed=shutil.which('blender')
    for candidate in [env,ROOT/'assets/tools/blender-4.5.3-windows-x64/blender.exe',installed]:
        if candidate and Path(candidate).is_file():return Path(candidate).resolve()
    raise FileNotFoundError('Use --blender to supply the local Blender executable.')
def values(a):
    quick=a.quality=='quick'
    w,h=a.size or ((480,528) if quick else (720,792))
    samples=a.samples if a.samples is not None else (4 if quick else 16)
    step=a.stride if a.stride is not None else (3 if quick else 1)
    if w<16 or h<16 or w%2 or h%2 or min(samples,step,a.threads)<1:raise ValueError('Expected positive samples, stride, threads and even image dimensions.')
    return w,h,samples,step
def render_frames(a):
    import bpy
    s=bpy.context.scene;w,h,samples,step=values(a)
    s.render.engine='CYCLES';s.cycles.samples=samples;s.cycles.use_denoising=True
    s.render.threads_mode='FIXED';s.render.threads=a.threads;s.render.use_persistent_data=True
    s.render.resolution_x=w;s.render.resolution_y=h;s.render.resolution_percentage=100
    s.render.use_sequencer=False;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
    s.render.image_settings.compression=25
    fps=s.render.fps/s.render.fps_base;total=s.frame_end-s.frame_start+1
    meta={'fps':fps,'frames':total,'stride':step,'size':[w,h],'camera':a.camera,'audio':None}
    if not a.mute and s.sequence_editor:
        voices=[x for x in s.sequence_editor.strips if x.type=='SOUND' and x.sound.packed_file]
        if voices:
            # The native strip begins at first video frame in all generated takes.
            x=voices[0];(a.work/'narration.wav').write_bytes(x.sound.packed_file.data);meta['audio']='narration.wav'
    (a.work/'manifest.json').write_text(json.dumps(meta),encoding='utf8')
    for i in range(0,total,step):
        cam=a.camera
        if cam=='Lesson':
            # Three practical native camera sizes for an 8 s proof. Every panel is the one live mesh.
            frac=i/total;cam='Full character' if .36<=frac<.67 else ('Portrait' if .73<=frac<.89 else 'Teaching')
        s.camera=bpy.data.objects[cam];s.frame_set(s.frame_start+i)
        s.render.filepath=str(a.work/('frame-%05d.png'%i))
        bpy.ops.render.render(write_still=True)
def encode(a,work,cache):
    import imageio_ffmpeg
    m=json.loads((work/'manifest.json').read_text('utf8'))
    args=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','image2pipe','-vcodec','png','-framerate',str(m['fps']),'-i','pipe:0']
    if m['audio']:args+=['-i',str(work/m['audio']),'-map','0:v:0','-map','1:a:0','-af','apad','-c:a','aac','-b:a','160k']
    else:args+=['-map','0:v:0','-an']
    args+=['-c:v','libx264','-threads',str(a.threads),'-preset','fast','-crf','18','-pix_fmt','yuv420p',
           '-metadata','comment='+CREDIT,'-movflags','+faststart','-t',str(m['frames']/m['fps']),str(cache)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for i in range(0,m['frames'],m['stride']):
            frame=(work/('frame-%05d.png'%i)).read_bytes()
            for _ in range(min(m['stride'],m['frames']-i)):p.stdin.write(frame)
        p.stdin.close();rc=p.wait()
        if rc:raise RuntimeError('FFmpeg returned '+str(rc))
    return m
def main(a):
    if a.work:
        render_frames(a);return
    src=a.source.resolve();out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    if src.suffix.lower()!='.blend' or not src.is_file():raise FileNotFoundError(src)
    if out.suffix.lower()!='.mp4':raise ValueError('Destination must end in .mp4')
    values(a)
    with tempfile.TemporaryDirectory(prefix='vincent-render-',dir=out.parent) as folder:
        work=Path(folder);log=work/'render.log'
        forwarded=[str(src),str(out),'--quality',a.quality,'--camera',a.camera,'--threads',str(a.threads),'--work',str(work)]
        if a.size:forwarded+=['--size',*map(str,a.size)]
        if a.samples:forwarded+=['--samples',str(a.samples)]
        if a.stride:forwarded+=['--stride',str(a.stride)]
        if a.mute:forwarded+=['--mute']
        command=[str(blender_bin(a.blender)),'-b','--disable-autoexec','-t',str(a.threads),str(src),'--python-exit-code','1','-P',str(Path(__file__).resolve()),'--',*forwarded]
        with log.open('w',encoding='utf8') as stream:
            rc=subprocess.call(command,stdout=stream,stderr=subprocess.STDOUT)
        if rc:raise RuntimeError(log.read_text('utf8',errors='replace')[-5000:])
        cache=work/'film.mp4';m=encode(a,work,cache)
        cache.replace(out)
    print(str(out),json.dumps(m))
if __name__=='__main__':
    main(args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]))

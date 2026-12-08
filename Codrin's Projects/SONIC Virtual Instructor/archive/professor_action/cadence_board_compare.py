"""Compare conversational playback profiles on the Uno Q with the same scripted input."""
from argparse import ArgumentParser
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
from uuid import uuid4

from professor_action.kimodo_board_demo import connect_board, isolate_board, stop_isolated_board, wait_ready
from professor_action.kimodo_bridge import Simulation, handler
from professor_action.stack_bench import SavedActions, SlurmSpool, summarize


PROMPTS = {
    "feedback": "In two sentences, explain why a robot uses feedback control.",
    "stereo": "How do two cameras estimate depth? Explain stereo disparity in three sentences.",
    "long": "Explain how a robot uses cameras, encoders and feedback control. Give at least five complete sentences.",
}
PROFILES = {
    "baseline": dict(voice_threads=2),
    "threads": dict(voice_threads=3),
    "early": dict(voice_threads=3,fast_phrases=True),
    "own-tutor": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=0),
    "voice-priority": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=8),
    "preview": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=8,tutor_preview=True),
    "display-voice": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=8,display_voice=True),
    "display-voice-preview": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=8,
                                  tutor_preview=True,display_voice=True),
    "display-voice-continuations": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=8,
                                         tutor_preview=True,display_voice=True,sentence_continuations="1"),
    "display-voice-adaptive": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=8,
                                   tutor_preview=True,display_voice=True,sentence_continuations="adaptive"),
    "display-voice-sentences": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=8,
                                    tutor_preview=True,display_voice=True,sentence_speech=True),
    "two-decode-threads": dict(voice_threads=3,fast_phrases=True,private_tutor_nice=0,private_tutor_threads=2),
    "native-uno": dict(native=True,private_tutor_nice=8),
    "native-display": dict(native=True,private_tutor_nice=8,display_voice=True),
    "native-display-preview": dict(native=True,private_tutor_nice=8,display_voice=True,tutor_preview=True),
    "native-display-words": dict(native=True, private_tutor_nice=8, display_voice=True, tutor_preview=True,
                                 display_words=True),
    "native-display-instruction": dict(native=True, private_tutor_nice=8, display_voice=True, tutor_preview=True,
                                       display_words=True, display_instruction=True),
    "native-display-tokens": dict(native=True, private_tutor_nice=8, display_voice=True, tutor_preview=True,
                                  display_words=True, display_instruction=True, display_motion_tokens=True),
}


def compare(args):
    args.out.mkdir(parents=True,exist_ok=True)
    board=connect_board()
    action_data=Path("runs/professor-action/voice-motion-stack")
    port,bridge=args.port,args.port+1
    result={}
    echo=None
    if args.echo_spool:
        from professor_action.echo_coordinator import EchoCoSpeech
        ssh=["wsl.exe","-d","Ubuntu-24.04","--exec","ssh","-T","-S",
             "/home/useru/.ssh/sockets/professor-voice","-o","BatchMode=yes","hpc"]
        echo=EchoCoSpeech(spool=SlurmSpool(ssh,args.echo_spool,args.echo_job))
    for profile in args.profiles:
        settings=PROFILES[profile]
        native=settings.get("native",False)
        folder=args.out/profile
        folder.mkdir(exist_ok=True)
        ident=uuid4().hex[:10]
        with ExitStack() as stack:
            display_voice=None
            if settings.get("display_voice"):
                from professor_action.display_voice import DisplayVoice
                bundle=getattr(args,"display_bundle",None) or Path("checkpoints/professor-action/piper-070")
                display_voice=DisplayVoice(bundle, motion_words=settings.get("display_words", False))
                stack.callback(display_voice.close)
            simulation=None if native else Simulation(SavedActions(action_data),folder/"physics",cospeech=echo)
            if simulation is not None:
                stack.callback(simulation.close)
            motion_policy=None
            if settings.get("display_motion_tokens"):
                from head_display.token_runtime import TokenPolicy
                motion_policy=TokenPolicy(args.motion_token_bundle)
            api=stack.enter_context(ThreadingHTTPServer(("127.0.0.1",bridge),
                                                      handler(simulation,display_voice,motion_policy=motion_policy)))
            worker=Thread(target=api.serve_forever,daemon=True)
            worker.start()
            stack.callback(api.shutdown)
            log=stack.enter_context((folder/"uno.log").open("w",encoding="utf8"))
            child=isolate_board(board,ident,"codrin-cadence-"+ident,port,bridge,log,
                                segments=not native,display_asr=True,mqtt=False,**settings)
            try:
                url=f"http://127.0.0.1:{port}"
                wait_ready(url,child,wait_for_models=native)
                result[profile]={}
                for case in args.cases:
                    target=folder/case
                    cmd=[sys.executable,"-u","-m","professor_action.display_check",
                         "--out",str(target),"--uno",url,"--prompt",PROMPTS[case]]
                    if args.playback is not None or native:
                        cmd.extend(("--playback",args.playback or "default"))
                    if args.native_asr:
                        cmd.extend(("--native-asr","--asr-threads",str(args.asr_threads)))
                    if settings.get("tutor_preview"):
                        cmd.append("--expect-preview")
                    if display_voice is not None:
                        cmd.extend(("--voice-media",f"http://127.0.0.1:{bridge}"))
                    subprocess.run(cmd,check=True)
                    result[profile][case]=json.loads((target/"display.json").read_text(encoding="utf8"))
                    (args.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
            finally:
                try:
                    stop_isolated_board(board,ident)
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait(timeout=8)
        if echo is not None and not native:
            turns=[dict(case=case,result=dict(speech_turn=report["speech_turn"]))
                   for case,report in result[profile].items()]
            motion=summarize(turns,folder/"physics")
            (folder/"motion.json").write_text(json.dumps(motion,indent=2)+"\n",encoding="utf8")
            if any(not turn["speech_ticks"] for turn in motion["per_turn"].values()):
                raise RuntimeError("A spoken turn never received learned motion in the simulator.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--port",type=int,default=18316)
    parser.add_argument("--profiles",nargs="+",choices=PROFILES,default=["baseline","early"])
    parser.add_argument("--cases",nargs="+",choices=PROMPTS,default=["feedback","stereo"])
    parser.add_argument("--native-asr",action="store_true")
    parser.add_argument("--asr-threads",type=int,default=3,help="Native laptop Whisper thread count")
    parser.add_argument("--playback",choices=("default","continuous","early","responsive","prepared"),
                        help="Use the same browser playback mode in every compared profile")
    parser.add_argument("--display-bundle",type=Path,help="Use this validated voice bundle on the display")
    parser.add_argument("--motion-token-bundle",type=Path,help="Use the exact Uno motion bundle on the display")
    parser.add_argument("--echo-spool",help="Private spool of a running ECHO-G worker")
    parser.add_argument("--echo-job",type=int,help="Poll the spool on this Slurm worker node")
    args=parser.parse_args()
    if args.asr_threads < 1:
        parser.error("--asr-threads must be positive")
    if args.echo_job and not args.echo_spool:
        parser.error("--echo-job requires --echo-spool")
    if "native-display-tokens" in args.profiles and args.motion_token_bundle is None:
        parser.error("native-display-tokens requires --motion-token-bundle")
    compare(args)

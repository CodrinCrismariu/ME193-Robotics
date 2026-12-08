"""Run the local display app with on-device transcription and an Uno Q connection."""
import argparse
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
import webbrowser


def connect(port, tools_dir):
    if str(tools_dir) not in sys.path:
        sys.path.insert(0,str(tools_dir))
    import deploy

    base = f"http://127.0.0.1:{port}"
    local = build_opener(ProxyHandler({}))
    def ready():
        try:
            with local.open(base + "/api/state", timeout=1) as response:
                return json.load(response).get("app") == "sonic-instructor"
        except (OSError, ValueError):
            return False

    if ready():
        return base
    with socket.socket() as test:
        try:
            test.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Local port {port} is occupied. Pick another with --port.") from exc
    kind, target = deploy.find_board()
    tunnel = None
    if kind == "adb":
        deploy.run(["adb", "forward", f"tcp:{port}", "tcp:8088"])
    else:
        cmd = ["ssh", *deploy.SSH_OPTS, "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
               "-o", "ServerAliveCountMax=3", "-nNT", "-L", f"127.0.0.1:{port}:127.0.0.1:8088", target]
        tunnel = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, start_new_session=os.name!="nt",
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(28):
        if ready():
            return base
        if tunnel and tunnel.poll() is not None:
            break
        time.sleep(.25)
    if tunnel and tunnel.poll() is None:
        tunnel.terminate()
    raise RuntimeError("Could not reach the instructor through the local port. Check the board's voice service.")


def supervise(port, tools_dir):
    import tempfile
    lock_path=Path(tempfile.gettempdir())/f"sonic-instructor-tunnel-{port}.lock"
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            return
        while True:
            try:
                connect(port,tools_dir)
            except (RuntimeError,OSError,SystemExit):
                pass
            time.sleep(6)


def keep_connected(port,tools_dir):
    flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
    subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--supervise","--no-open",
                      "--port",str(port),"--tools",str(tools_dir)],stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=flags,
                     start_new_session=os.name!="nt")


def existing_display(address, port, *, asr_threads=None):
    base=f"http://{address}:{port}"
    local=build_opener(ProxyHandler({}))
    try:
        with local.open(base+"/display/asr/status",timeout=.6) as response:
            status=json.load(response)
            if type(status.get("native")) is not bool:
                return None
            if asr_threads is not None and (not status["native"] or status.get("threads")!=asr_threads):
                return None
        with local.open(base+"/api/state",timeout=1) as response:
            if json.load(response).get("app")=="sonic-instructor":
                return base+"/talk"
    except (OSError,ValueError):
        pass
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--tools", type=Path, default=Path.home()/"Documents/ArduinoApps/tools")
    parser.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--display-port",type=int,default=8093)
    parser.add_argument("--listen",default="127.0.0.1",help="A specific LAN IP for an iPad. Requires TLS.")
    parser.add_argument("--tls-cert",type=Path)
    parser.add_argument("--tls-key",type=Path)
    parser.add_argument("--uno",help="Use this authorized Uno Q HTTP origin in place of the SSH tunnel.")
    parser.add_argument("--voice-media",help="Use this loopback bridge for display-synthesized voice clips.")
    parser.add_argument("--asr-threads",type=int,help="Set native Whisper threads on the laptop display")
    project=Path(__file__).resolve().parents[1]
    bundled=project/"web"
    default_web=bundled if bundled.is_dir() else project/"runs/uno-face/web"
    parser.add_argument("--web",type=Path,default=default_web)
    output=parser.add_mutually_exclusive_group()
    output.add_argument("--ipad-output", action="store_true", help="Use this display as a microphone for another viewer.")
    output.add_argument("--face-only", action="store_true", help="Open playback and camera gaze without a microphone.")
    parser.add_argument("--piper", action="store_true", help="Use the stock Piper test voice for this conversation.")
    args = parser.parse_args()
    if args.supervise:
        supervise(args.port,args.tools)
        sys.exit(0)
    from urllib.parse import urlencode
    options = {}
    if args.ipad_output:options["output"] = "ipad"
    if args.face_only:options["output"] = "face"
    if args.piper:options["voice"] = "piper"
    if __package__:
        from head_display.display_asr import LocalWhisper
        from head_display.display_server import serve
    else:
        from display_asr import LocalWhisper
        from display_server import serve
    local_display=IPv4Address(args.listen).is_loopback
    if args.asr_threads is not None and args.asr_threads < 1:
        parser.error("--asr-threads must be positive")
    default_connection=(args.port==8089 and args.web.resolve()==default_web.resolve()
                        and not (args.tls_cert or args.uno or args.voice_media or args.face_only))
    url=None
    if local_display and default_connection:
        url=existing_display(args.listen,args.display_port,asr_threads=args.asr_threads)
        if not url and args.asr_threads is not None and existing_display(args.listen,args.display_port):
            parser.error("The running display uses a different ASR setting. Choose a separate --display-port.")
    server=None
    if url is None:
        uno=args.uno or connect(args.port,args.tools)
        if not args.uno:
            keep_connected(args.port,args.tools)
        recognizer=None
        if local_display and not args.face_only:
            try:
                recognizer=LocalWhisper(args.web,threads=args.asr_threads or 3)
            except (ImportError,OSError,RuntimeError,ValueError):
                print("Using browser speech recognition.",flush=True)
        server,url=serve(args.web,uno,args.listen,args.display_port,args.tls_cert,args.tls_key,
                         recognizer=recognizer,voice_media=args.voice_media)
    if options:
        url+=("&" if "?" in url else "?")+urlencode(options)
    print(url)
    if not args.no_open:
        webbrowser.open(url)
    if server is not None:
        with server:
            try:server.serve_forever()
            except KeyboardInterrupt:pass

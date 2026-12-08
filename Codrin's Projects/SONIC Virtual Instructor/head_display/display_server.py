"""Serve the local microphone and camera app and proxy the Uno Q's text and playback API."""
import hmac
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import mimetypes
from pathlib import Path
import re
import secrets
import shutil
import ssl
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener


OPENER=build_opener(ProxyHandler({}))
PLAYBACK=re.compile(r"/turn/(?:welcome|[a-f0-9]{32})/(?:[0-9]{1,4}/)?(?:face\.json|voice\.wav|timings\.json)")
CLIP_MEDIA=re.compile(r"/turn/([a-f0-9]{32})/([0-9]{1,4})/(face\.json|voice\.wav)")
COMMANDS={"/api/cmd","/api/prepare","/api/play","/api/playback","/api/ended","/api/cancel"}
STATIC={"/talk":"index.html","/face.js":"face.js","/professor.glb":"professor.glb","/speech-input.js":"speech-input.js"}
DISPLAY_FILE=re.compile(r"/display/(?:asr-worker\.js|(?:asr/|camera/(?:wasm/)?)[\w.-]+\.(?:js|mjs|wasm|onnx|txt|tflite)|fillers/[\w-]+\.(?:wav|json))")
MEDIA_TYPES={".wasm":"application/wasm",".js":"text/javascript",".mjs":"text/javascript",
             ".onnx":"application/octet-stream",".glb":"model/gltf-binary",".tflite":"application/octet-stream"}


def serve(web, upstream, bind, port, cert=None, key=None, *, recognizer=None, voice_media=None,
          pairing_token=None, native_api=False, native_hostname=None):
    web=None if native_api else Path(web).resolve(strict=True)
    board=urlsplit(upstream)
    if board.scheme not in ("http","https") or not board.hostname or board.username or board.password or board.path not in ("","/") or board.query or board.fragment:
        raise ValueError("Supply the Uno Q's HTTP origin without a path")
    upstream=upstream.rstrip("/")
    if voice_media:
        media=urlsplit(voice_media)
        if (media.scheme!="http" or media.hostname!="127.0.0.1" or not media.port or
                media.path not in ("","/") or media.username or media.password or media.query or media.fragment):
            raise ValueError("Use a loopback origin for display voice media")
        voice_media=voice_media.rstrip("/")
    address=ipaddress.IPv4Address(bind)
    lan=not address.is_loopback
    native=None if lan else recognizer
    if address.is_unspecified or (lan and not (cert and key)) or bool(cert)!=bool(key):
        raise ValueError("Use a specific LAN address and a trusted HTTPS certificate for iPad access")
    if pairing_token is not None and (not lan or not re.fullmatch(r"[A-Za-z0-9_-]{32}", pairing_token)):
        raise ValueError("A fixed display pairing token requires a private HTTPS listener.")
    if native_hostname is not None and (not native_api or not lan or not re.fullmatch(r"sonic-professor-[a-f0-9]{24}\.local", native_hostname)):
        raise ValueError("Use the private native display hostname.")
    pairing=(pairing_token or secrets.token_urlsafe(24)) if lan else None

    class Display(BaseHTTPRequestHandler):
        def log_message(self,*_):
            pass

        def end_headers(self):
            self.send_header("Permissions-Policy","camera=(self), microphone=(self)")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("X-Content-Type-Options","nosniff")
            super().end_headers()

        def reply(self, code, data):
            body=json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(body)

        def admitted(self, path):
            if self.headers.get("Host","").lower() not in expected_hosts:
                self.reply(400,{"error":"Unknown display host"})
                return False
            if not pairing:
                return True
            cookies=SimpleCookie()
            try:cookies.load(self.headers.get("Cookie",""))
            except CookieError:pass
            session=cookies.get("instructor-display")
            if session and hmac.compare_digest(session.value.encode(),pairing.encode()):
                return True
            if self.command=="GET" and path.path in ("/","/talk"):
                options=parse_qs(path.query,max_num_fields=12)
                code=options.pop("pair",[""])[0]
                if hmac.compare_digest(code.encode(),pairing.encode()):
                    self.send_response(303)
                    self.send_header("Location","/talk"+("?" + urlencode(options,doseq=True) if options else ""))
                    self.send_header("Set-Cookie",f"instructor-display={pairing}; Path=/; Secure; HttpOnly; SameSite=Strict")
                    self.send_header("Cache-Control","no-store")
                    self.end_headers()
                    return False
            self.reply(403,{"error":"Open the private iPad display link to pair this browser."})
            return False

        def copy_response(self, response):
            self.send_response(response.status)
            for name in ("Content-Type","Content-Length","Cache-Control"):
                if value:=response.headers.get(name):
                    self.send_header(name,value)
            self.end_headers()
            try:shutil.copyfileobj(response,self.wfile)
            except ConnectionError:pass

        def proxy(self, body=None):
            headers={"Content-Type":"application/json"} if body is not None else {}
            request=Request(upstream+self.path,data=body,headers=headers,method=self.command)
            try:
                with OPENER.open(request,timeout=10) as response:
                    self.copy_response(response)
            except HTTPError as error:
                with error:
                    self.copy_response(error)
            except ConnectionError:
                return
            except (URLError,TimeoutError):
                self.reply(502,{"error":"Could not reach the Uno Q."})

        def do_GET(self):
            path=urlsplit(self.path)
            if not self.admitted(path):
                return
            name=path.path
            if native_api and name in ("/", "/talk"):
                return self.reply(200, {"app":"sonic-instructor","client":"native"})
            if name=="/":
                self.send_response(302)
                self.send_header("Location","/talk"+("?"+path.query if path.query else ""))
                self.end_headers()
                return
            if name=="/api/state" or PLAYBACK.fullmatch(name):
                if path.query=="source=display" and CLIP_MEDIA.fullmatch(name):
                    if not voice_media:
                        self.reply(404,{"error":"This display has no local voice bridge."})
                        return
                    try:
                        with OPENER.open(voice_media+name,timeout=2) as response:
                            self.copy_response(response)
                    except HTTPError as error:
                        with error:
                            self.copy_response(error)
                    except (URLError,TimeoutError):
                        self.reply(502,{"error":"Could not reach the display voice bridge."})
                    return
                self.proxy()
                return
            if native_api:
                return self.reply(404,{"error":"Unknown native API endpoint"})
            if name=="/display/asr/status":
                status={"native":native is not None}
                if type(threads := getattr(native,"threads",None)) is int:
                    status["threads"]=threads
                if model := getattr(native,"model_name",None):
                    status["model"]=model
                self.reply(200,status)
                return
            if name not in STATIC and not DISPLAY_FILE.fullmatch(name):
                self.reply(404,{"error":"Unknown display resource"})
                return
            file=(web/STATIC.get(name,name[1:])).resolve()
            if not file.is_relative_to(web) or not file.is_file():
                self.reply(404,{"error":"Missing display resource"})
                return
            with file.open("rb") as source:
                self.send_response(200)
                self.send_header("Content-Type",MEDIA_TYPES.get(file.suffix,mimetypes.guess_type(file.name)[0] or "application/octet-stream"))
                self.send_header("Content-Length",str(file.stat().st_size))
                self.send_header("Cache-Control","public, max-age=86400" if name.startswith(("/display/asr/","/display/camera/")) else "no-cache")
                self.end_headers()
                try:shutil.copyfileobj(source,self.wfile)
                except ConnectionError:pass

        def recognize_local_audio(self):
            if self.headers.get("Origin")!=f"{scheme}://{self.headers['Host']}":
                self.reply(403,{"error":"Same-origin microphone request required."})
                return
            try:
                rate=int(self.headers.get("X-Audio-Sample-Rate","0"))
                size=int(self.headers.get("Content-Length","0"))
                if (self.headers.get_content_type()!="application/octet-stream" or
                        not 8000<=rate<=96000 or size%4 or not rate*.4<=size<=rate*60):
                    raise ValueError("Expected 0.1 to 15 seconds of float32 microphone samples.")
                pcm=self.rfile.read(size)
                if len(pcm)!=size:
                    raise ValueError("Incomplete microphone samples.")
                result=native.decode(pcm,rate)
            except ValueError as error:
                self.reply(400,{"error":str(error)})
            except (OSError,RuntimeError):
                self.reply(503,{"error":"The laptop speech recognizer is unavailable."})
            else:
                self.reply(200,result)

        def do_POST(self):
            path=urlsplit(self.path)
            if not self.admitted(path):
                return
            if native is not None and path.path=="/display/asr/recognize" and not path.query:
                self.recognize_local_audio()
                return
            origin=self.headers.get("Origin")
            if origin and origin!=f"{scheme}://{self.headers['Host']}":
                self.reply(403,{"error":"Same-origin request required"})
                return
            if path.path not in COMMANDS or path.query:
                self.reply(404,{"error":"This display accepts text commands and playback events."})
                return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if self.headers.get_content_type()!="application/json" or not 1<=length<=4096:
                    raise ValueError("Expected a short JSON request.")
                data=json.loads(self.rfile.read(length))
                if not isinstance(data,dict):
                    raise ValueError("Expected a JSON object.")
                if path.path=="/api/cmd" and (
                        data.keys()-{"prompt","voice","tutor","preview"} or
                        not isinstance(data.get("prompt"),str) or not 1<=len(data["prompt"].strip())<=640):
                    raise ValueError("Send only the transcript and the voice and tutor selections.")
                if path.path=="/api/cmd" and (preview_id:=data.get("preview")) is not None and (
                        not isinstance(preview_id,str) or not re.fullmatch(r"[a-f0-9]{32}",preview_id)):
                    raise ValueError("Invalid tutor preparation identifier.")
                if path.path=="/api/prepare":
                    preview_id=data.get("id")
                    prompt=data.get("prompt")
                    if (data.keys()!={"id","prompt"} or not isinstance(preview_id,str)
                            or not re.fullmatch(r"[a-f0-9]{32}",preview_id)
                            or (prompt is not None and (not isinstance(prompt,str) or not 1<=len(prompt.strip())<=640))):
                        raise ValueError("Send only the pending transcript and its identifier.")
            except (ValueError,UnicodeError) as error:
                self.reply(400,{"error":str(error)})
                return
            self.proxy(json.dumps(data,ensure_ascii=False).encode())

    scheme="https" if cert else "http"
    context=None
    if cert:
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert,key)
    server=ThreadingHTTPServer((bind,port),Display)
    if context:
        server.socket=context.wrap_socket(server.socket,server_side=True)
    port=server.server_port
    host=f"{bind}:{port}"
    expected_hosts={host}
    if address.is_loopback:
        expected_hosts.add(f"localhost:{port}")
    if native_hostname is not None:
        expected_hosts.add(f"{native_hostname}:{port}")
    entry=f"{scheme}://{host}/talk"
    if pairing:
        entry+="?pair="+pairing
    return server,entry

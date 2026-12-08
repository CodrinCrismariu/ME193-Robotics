"""Issue an iPad display certificate for one private LAN address."""
import argparse
import ipaddress
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def openssl_executable():
    openssl=shutil.which("openssl")
    if not openssl and os.name=="nt":
        git_ssl=Path(os.environ.get("ProgramFiles","C:/Program Files"))/"Git/usr/bin/openssl.exe"
        if git_ssl.is_file():openssl=str(git_ssl)
    if not openssl:
        raise RuntimeError("OpenSSL is required to issue a display certificate")
    return openssl


def create(address, output):
    ip=ipaddress.IPv4Address(address)
    if not ip.is_private or ip.is_unspecified:
        raise ValueError("Choose the display host's private LAN IP address")
    openssl=openssl_executable()
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    files=("display.pem","display.key","display-root.pem","display-root.cer")
    if any((output/name).exists() for name in files):
        raise FileExistsError("Choose a fresh certificate folder")

    with TemporaryDirectory(prefix="instructor-certificate-",dir=output) as temporary:
        directory=Path(temporary)
        def run(*args):
            subprocess.run([openssl,*args],cwd=directory,check=True,stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE,text=True,timeout=25)

        run("req","-x509","-newkey","rsa:2048","-nodes","-sha256","-days","45",
            "-subj","/CN=SONIC Instructor Display Root","-keyout","root.key","-out","display-root.pem",
            "-addext","basicConstraints=critical,CA:TRUE,pathlen:0","-addext","keyUsage=critical,keyCertSign,cRLSign")
        run("req","-new","-newkey","rsa:2048","-nodes","-sha256","-subj",f"/CN={ip}",
            "-keyout","display.key","-out","display.csr")
        (directory/"extensions.cnf").write_text(
            f"basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
            f"extendedKeyUsage=serverAuth\nsubjectAltName=IP:{ip}\n",encoding="ascii")
        run("x509","-req","-in","display.csr","-CA","display-root.pem","-CAkey","root.key",
            "-CAcreateserial","-days","30","-sha256","-extfile","extensions.cnf","-out","display.pem")
        run("verify","-CAfile","display-root.pem","-verify_ip",str(ip),"display.pem")
        run("x509","-in","display-root.pem","-outform","DER","-out","display-root.cer")
        for name in files:
            (directory/name).replace(output/name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    create(args.ip,args.out)
    print("iPad trust certificate",args.out/"display-root.cer")
    print("Display server certificate",args.out/"display.pem")

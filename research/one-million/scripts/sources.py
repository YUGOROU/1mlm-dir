"""Fetch immutable public copies into work/ only. No remote code or pickle at download."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import urllib.request


GIT_URL="https://github.com/YUGOROU/1mlm-dir.git"
REV="e8063d1562db749c614a9f8bcca5e335d85a3780"
HF="https://huggingface.co/YUGOROU/1m-japanese-lm/resolve/4b1cf3d34998d26f1a1b855d01eb6c0720a9d15a"
FILES={"checkpoint-v02.pt":"f645d924f9aa60daea509de80f45f612ef9bfdc91b095bd225f7ec45fb4624ca",
       "config-v02.json":"090b8f097ee879acae66782975b88819a257b70f6529d804f375063ca4cf2c87"}
STREAM="254fa345dcc49aca837abaa14657d75af4d1b5b6a052d983cb0845bd043c8786"


def run(*args):
    subprocess.run(list(map(str,args)),check=True)


def check(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Unexpected contents of {path}")


def main():
    repo=Path(os.environ.get("M1_UPSTREAM","work/upstream")).resolve()
    hf=Path(os.environ.get("M1_HF","work/hf")).resolve()
    out=Path("work/smoke")
    hf.mkdir(exist_ok=True,parents=True)
    if not repo.exists():
        run("git","init",repo)
        run("git","-C",repo,"fetch","--depth","1",GIT_URL,REV)
        run("git","-C",repo,"checkout","--detach","FETCH_HEAD")
    head=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if head!=REV:
        raise ValueError(f"Use a clean checkout of {REV} instead of {head}")
    run("git","-C",repo,"diff","--quiet","HEAD","--","src","data")
    for file,h in FILES.items():
        dst=hf/file
        if not dst.exists():
            with urllib.request.urlopen(HF+"/"+file,timeout=120) as r:
                blob=r.read()
            if hashlib.sha256(blob).hexdigest()!=h:
                raise ValueError("Wrong checksum")
            dst.write_bytes(blob)
        check(dst,h)
    if not (out/"train.bin").is_file():
        env=os.environ.copy()
        env["PYTHONPATH"]=str(repo/"src")
        subprocess.run([sys.executable,"-m","m1_japanese_lm.data.scale",
                        "--out-dir",str(out),"--train-tokens","5000000","--seed","0",
                        "--valid-sentences","2000","--holdout-sentences","2000",
                        "--holdout",str(repo/"data"/"holdout-v0.2.json")],env=env,check=True)
    check(out/"train.bin",STREAM)
    for name in ("valid.jsonl","holdout.jsonl"):
        check(out/name,hashlib.sha256((repo/"data"/"scale-v02-smoke"/name).read_bytes()).hexdigest())
    print("Source, weights and reconstructed smoke data verified.")


if __name__=="__main__":
    main()

"""Build compact numerical summaries for sharing, without samples or arrays.

Used only for the public intermediate snapshots. Run the original evaluations
to obtain full results locally. No dialogue or training data is used here.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

KEY=re.compile(r"[a-zA-Z_][a-zA-Z0-9_.+\-]{0,64}|[0-9]{1,5}")
EXCLUDE={"examples","trace","traces","sample","samples","dialogue","dialogues",
         "cases","rows","logs","dialog_ids","users","subjects","text","words","user",
         "utterances","sentences","prompts","first_trajectory","examples_by_task",
         "per_doc","per_dialog","per_dialogue","predictions","files","output_text",
         "qualitative","chosen","strings","failures","responses","reply","prior"}


def compact(data):
    """Retain finite scalar counts and scores under metric names only."""
    if isinstance(data,(int,float)) and math.isfinite(data):
        return data
    if not isinstance(data,dict):
        return None
    out={}
    for k,v in data.items():
        if k in EXCLUDE or not KEY.fullmatch(k):
            continue
        if k=="curve" and isinstance(v,list) and v:
            k,v="last_update",v[-1]
        child=compact(v)
        if child is not None:
            out[k]=child
    return out or None


def encode(data):
    return (json.dumps(compact(data) or {},sort_keys=True,indent=2,allow_nan=False)+"\n").encode("ascii")


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("usage: python scripts/aggregate_only.py results/<trial>/<model>.json")
    sys.stdout.buffer.write(encode(json.loads(Path(sys.argv[1]).read_bytes())))

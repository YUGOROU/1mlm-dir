"""Compile independently trained parts; no test data enter this file."""
import argparse
import json
from pathlib import Path

from .experiment import load
from .joint import Joint,compact_history
from . import binding,protocol,deixis
from .lexedit import share
from .net import counts
from .neutral import install as neutralize
from .repair import calibration,change
from .stress import variant


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("work/joint/joint81-post.pt"))
    p.add_argument("--output",type=Path,default=Path("work/joint/shared.pt"))
    p.add_argument("--records",type=Path,default=Path("work/replicate/scan-small-ASRV-ASRV-r1-s15.pt"))
    p.add_argument("--history",choices=["none","zero","quiet","mean","speaker_quiet"],default="quiet")
    p.add_argument("--lexicon",choices=["none","one","typed","role","subject","value"],default="subject")
    p.add_argument("--gain",choices=["base","scale1.5","length"],default="length")
    p.add_argument("--neutral",choices=["none","fields","output","both","shared"],default="none")
    p.add_argument("--no-titles",action="store_true")
    p.add_argument("--compact",action="store_true")
    p.add_argument("--view",choices=protocol.VIEWS)
    p.add_argument("--focus",choices=protocol.FOCUS)
    p.add_argument("--reference",action="store_true")
    a=p.parse_args()
    net=Joint.load(a.input)
    base=load(a.records)
    seed=int(a.records.stem.split("-s")[-1])
    obs=calibration(base,seed) if a.history!="none" else {}
    net.records=change(variant(base,a.gain),obs,a.history)
    neutralize(net.records,a.neutral)
    if a.reference:
        assert base.cfg.size=="small"
        choice=deixis.estimate(net.records,seed)
        print("reference",choice["word"])
        deixis.install(net.records,choice["choice"])
    share(net.speech,a.lexicon)
    net.lexicon.allow_titles=not a.no_titles
    if a.compact:
        compact_history(net)
        if a.lexicon=="subject":
            binding.subjects_only(net.speech.lexical)
        elif a.lexicon!="none":
            binding.compact(net.speech.lexical)
    if a.view:
        net.view=a.view
    if a.focus:
        net.focus=a.focus
    net.save(a.output)
    other=Joint.load(a.output)
    assert counts(other)==counts(net)
    print(json.dumps(dict(path=str(a.output),history=a.history,lexical=a.lexicon,gain=a.gain,neutral=a.neutral,
                          records=str(a.records),counts=counts(net),view=net.view,focus=net.focus)),flush=True)


if __name__=="__main__":
    main()

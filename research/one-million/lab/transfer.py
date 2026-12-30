"""Transfer *all* preselected orders to the full network. Paired data and seeds."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import statistics

from .experiment import Config,fit,teacher,save
from .evaluate import data
from .search import quality,search_suites


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--search",type=Path,default=Path("results/search/confirm.json"))
    p.add_argument("--out",type=Path,default=Path("results/transfer"))
    p.add_argument("--work",type=Path,default=Path("work/transfer"))
    p.add_argument("--steps",type=int,default=1344)
    p.add_argument("--log",type=int,default=224)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--seeds",type=int,nargs="+",default=[551,552])
    p.add_argument("--device",default="cpu")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    manifest=json.loads(a.search.read_text())
    assert len(manifest["trials"])==3*len(manifest["chosen"])
    a.out.mkdir(exist_ok=True,parents=True)
    for seed in a.seeds:
        suites=search_suites(861001+seed,96)
        more={k:data(881001+seed,k,96) for k in ("novel","quote","list8","list16","distant")}
        control=None
        for code in manifest["chosen"]:
            run=f"s{seed}-{code}"
            path=a.out/(run+".json")
            weight=a.work/(run+".pt")
            if a.resume and path.exists() and weight.exists():
                prev=json.loads(path.read_text())
                assert prev["steps"]==a.steps and prev["batch"]==a.batch
                continue
            print("transfer",seed,code,flush=True)
            cfg=Config(kind="scan",grammar=code,size="full")
            m,r=fit(cfg,seed,a.steps,a.batch,device=a.device,log=a.log,suites=suites)
            check=tuple(r[k] for k in ["decoder_positions","targets","reply_clauses","params"])
            if control is None:
                control=check
            assert control==check
            for result in r["curve"]:
                result["reward"]=quality(result["dev"])
                result["em"]=statistics.mean(x["em"] for x in result["dev"].values())
            r["stress"]={k:teacher(m,rows) for k,rows in more.items()}
            r["em_extra"]=statistics.mean(row["em"] for row in r["stress"].values())
            save(weight,m)
            path.write_text(json.dumps(r,indent=2)+"\n")
            print(code,seed,"reward",*[round(row["reward"],4) for row in r["curve"]],
                  "extra",round(r["em_extra"],4),flush=True)


if __name__=="__main__":
    main()

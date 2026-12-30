"""Raw Japanese controls on human and synthetic chat."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .corpora import rows
from .net import counts, schedule, update
from .spoken import SpokenLM, Codec, START, PAD, USER, BOT, END


class Examples:
    def __init__(self, codec, split, stage, t):
        self.rows, self.targets = [], []
        self.t = t
        self.stage = stage
        for k in (("real",) if stage=="human" else ("short","long")):
            for d in rows(k, split):
                z = codec.encode_dialog(d)
                if split == "train":
                    assert codec.decode_dialog(z)==d
                if stage == "human":
                    train = [True]*len(z)
                else:
                    train = []
                    response = False
                    for x in z:
                        if x in (START, USER, BOT):
                            response = x == BOT
                            train.append(False)
                        else:
                            train.append(response)
                self.rows.append(np.asarray(z, dtype=np.int32))
                self.targets.append(np.asarray(train, dtype=np.bool_))

    def batch(self, b, rng, device):
        xs = np.zeros((b,self.t+1),dtype=np.int64)
        mask = np.zeros_like(xs,dtype=np.bool_)
        for i in range(b):
            j = rng.randrange(len(self.rows))
            r = self.rows[j]
            # Every window belongs to one dialogue. Oversample the start
            # occasionally for role/turn initialization. Never wrap dialogues.
            over = max(0, len(r)-self.t-1)
            p = 0 if not over or rng.random()<.08 else rng.randrange(over+1)
            part = r[p:p+self.t+1]
            xs[i,:len(part)] = part
            mask[i,:len(part)] = self.targets[j][p:p+self.t+1]
        z = torch.from_numpy(xs).to(device)
        return z[:,:-1], z[:,1:], torch.from_numpy(mask[:,1:]).to(device)


@torch.inference_mode()
def dev(model, examples, b, device):
    model.eval()
    rng = random.Random(903)
    n, loss = 0., 0.
    for _ in range(12):
        x,y,mask = examples.batch(b,rng,device)
        loss += (model(x,y)*mask).sum().item()
        n += mask.sum().item()
    model.train()
    return loss/n


def stage_fit(a, mode, seed, model, stage, tr, va, codec, start):
    is_post = stage=="post"
    steps = a.post if is_post else a.pre
    peak = .0009 if is_post else .002
    warm = min(steps//8, 128 if is_post else 480)
    torch.manual_seed(seed+412+int(is_post))
    rng = random.Random(seed+816+int(is_post))
    opt = torch.optim.AdamW(model.parameters(),lr=peak,betas=(.9,.98),weight_decay=.05)
    run = dict(stage=stage, mode=mode, seed=seed, steps=steps, peak_lr=peak, warmup=warm,
               batch=a.batch, length=tr.t, examples=len(tr.rows),
               tokens=sum(map(len,tr.rows)), params=counts(model), loops=a.loops, curve=[],
               torch=torch.__version__, device=a.device)
    seen, total, et = 0,0.,time.perf_counter()
    model.train()
    for i in range(steps):
        x,y,m = tr.batch(a.batch,rng,a.device)
        lr = schedule(i, steps, warm, peak)
        ce = model(x,y)
        n = m.sum()
        loss = (ce*m).sum()/n
        update(model,opt,loss,lr)
        total += loss.item()*n.item()
        seen += n.item()
        if (i+1)%a.log_every==0 or i+1==steps:
            elapsed = time.perf_counter()-et
            entry = dict(step=i+1, train=total/seen, dev=dev(model,va,a.batch,a.device), sec=elapsed,
                         supervised_tokens=seen)
            print(mode,seed,stage,i+1,round(entry["train"],4),round(entry["dev"],4),
                  int(elapsed),"s",round((i+1)*tr.t*a.batch/elapsed),"positions/s",flush=True)
            run["curve"].append(entry)
            total,seen = 0.,0
        if a.snapshot and (i+1)%a.snapshot==0:
            torch.save(dict(state=model.state_dict(), mode=mode, loops=a.loops, chars=codec.chars, step=i+1),
                       a.work/(start+f"-{stage}-{i+1}.pt"))
    torch.save(dict(state=model.state_dict(),mode=mode,loops=a.loops,chars=codec.chars,step=steps),
               a.work/(start+f"-{stage}.pt"))
    (a.out/(start+f"-{stage}.json")).write_text(json.dumps(run,indent=2)+"\n")


def load(path,device="cpu"):
    s=torch.load(path,map_location="cpu",weights_only=True)
    m=SpokenLM(s["mode"],loops=s["loops"])
    m.load_state_dict(s["state"])
    return m.to(device).eval(), Codec(s["chars"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("results/spoken"))
    p.add_argument("--work",type=Path,default=Path("work/spoken"))
    p.add_argument("--modes",nargs="+",default=["base","shift","pointer"])
    p.add_argument("--seeds",nargs="+",type=int,default=[71])
    p.add_argument("--pre",type=int,default=8192)
    p.add_argument("--post",type=int,default=2048)
    p.add_argument("--log-every",type=int,default=512)
    p.add_argument("--snapshot",type=int,default=0)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--loops",type=int,default=1)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    a.work.mkdir(exist_ok=True,parents=True)
    codec=Codec.fit()
    ds = {stage: [Examples(codec,part,stage,length) for part in ("train","dev")]
          for stage,length in (("human",160),("post",128))}
    for seed in a.seeds:
        for mode in a.modes:
            torch.manual_seed(seed)
            model=SpokenLM(mode,loops=a.loops).to(a.device)
            start=f"{mode}-r{a.loops}-{seed}"
            print(start,counts(model),flush=True)
            for stage in ("human","post"):
                stage_fit(a,mode,seed,model,stage,*ds[stage],codec,start)


if __name__=="__main__":
    main()

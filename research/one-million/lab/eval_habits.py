"""Paired, free-running activity consultations. No correct state is fed back.

The judge is deliberately strict and finite. It checks the *visible* speech
about listening, choices, alternatives and the model's actual previous idea.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import torch
import numpy as np
from . import habits as H,protocol as P
from .joint import Joint,Session,reply_batch
from .evaluate import seed_for
from .net import counts
from .train_habits import fingerprint

MODES=("written","held","novel","intent","shift","newwords")
FRESH="""盆踊り 卓球 プランターでの野菜作り 切り絵 ぬいぐるみの服作り 登山の準備 新聞のスクラップ 消しゴムはんこ
鉛筆画 そば打ち スペイン語の聞き取り 水中ウォーキング マンションの掃除 帳簿の整理 ボルダリング
オカリナの練習 鉱物の採集 粘土細工 朝のラジオの書き起こし パズル作り ブログ更新 編曲の練習 速歩
ボールペン画 カヌー 移動中の暗記 検定対策 北欧の刺繍 風景の模写 空き缶のリメイク 寝る前の体操
俳優のものまね 楽曲の分析 鳥の観察 詩の朗読 フリーズドライの食べ比べ 裁縫 サックス 色鉛筆のスケッチ""".split()
assert not set(FRESH).intersection(H.TOPICS)
ALT_ISSUE=(
    ("忙しくてこれに割く時間がまるでないの。","一日ぎっしり予定が入っててさ。"),
    ("いざやろうとすると、さて一番に何をしようってなる。","最初にやるべきことが見えてこなくて。"),
    ("自分だけうまくいかないんじゃないかなって怖い。","失敗して恥をかきたくないの。"),
    ("すっぽり記憶から抜け落ちちゃうんだよ。","つい忘れて次の日になっちゃう。"),
    ("気がつくと別のことに目が行ってる。","他のことが気になって集中が続かなくてね。"))
ALT_ACTS={
    H.HEAR:["今は相づちだけで十分だよ。","解決しようとせず聞いていてもらえるとうれしい。"],
    H.ASK:["効果がありそうな工夫をひとつ聞きたいな。","そろそろ策を練ろう。おすすめはある？"],
    H.OTHER:["それとは違う手も知りたい。","もうひとつ別の案をもらえる？"],
    H.RECAP:["最後の方を採用するよ。話を短く整理してくれるかな。","最後の方法で決めたこと、一緒に復習しよう。"]}

@dataclass
class Case:
    subject:str
    acts:list
    issues:list
    lines:list


def written():
    with Path("notes/habits.tsv").open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    out=[]
    for t in rows:
        order=["intro","obstacle","hear","ask","other","recap"]
        acts=[H.ACTS.index(t["mood"]),H.CONCERN,H.HEAR,H.ASK,H.OTHER,H.RECAP]
        out.append(Case(t["topic"],acts,[None]+[H.ISSUES.index(t["issue"])]*5,[t[k] for k in order]))
    return out


def cases(mode,n,seed):
    if mode=="written":
        return written()
    rng=random.Random(seed_for(seed,"habits-"+mode))
    rows=[]
    for j in range(n):
        topic=rng.choice(H.TOPICS if mode=="held" else FRESH)
        feel=rng.randrange(3)
        issue=((4-H.TOPICS.index(topic))%5 if mode=="held" else j%5)
        second=(issue+rng.randrange(1,5))%5
        if mode=="intent":
            acts=[feel,H.CONCERN,H.HEAR]
        elif mode=="shift":
            acts=[feel,H.CONCERN,H.HEAR,H.CONCERN,H.ASK,H.OTHER,H.RECAP]
        else:
            acts=[feel,H.CONCERN,H.HEAR,H.ASK,H.OTHER,H.RECAP]
        slot=3 if mode=="shift" else 1
        other_issue=(rng.choice([i for i in range(5) if i not in (issue,second)])
                     if mode=="shift" else issue)
        states=[None]+[other_issue]*(slot-1)+[issue]*(len(acts)-slot)
        def user(a,i):
            if mode=="newwords":
                if a==H.CONCERN:
                    return rng.choice(ALT_ISSUE[i])
                if a in ALT_ACTS:
                    return rng.choice(ALT_ACTS[a])
            return H.user(rng,topic,a,i)
        x=[user(a,i) for a,i in zip(acts,states)]
        rows.append(Case(topic,acts,states,x))
        alt=x[:]
        labels=acts[:]
        latest=states[:]
        if mode=="intent":
            labels[-1]=H.ASK
            alt[-1]=user(H.ASK,issue)
        else:
            alt[slot]=user(H.CONCERN,second)
            latest[slot:]=[second]*(len(acts)-slot)
        assert sum(t!=u for t,u in zip(x,alt))==1
        rows.append(Case(topic,labels,latest,alt))
    return rows


def identify(text):
    hits=[j for j,(method,reason) in enumerate(H.METHODS) if method in text]
    return hits[0] if len(hits)==1 else None


def check(t,intent,issue,topic,last):
    """Check a teacher family, never used to produce or edit a turn."""
    got=identify(t)
    if intent in (H.ASK,H.OTHER):
        good=(got is not None and got//3==issue and
              (intent==H.ASK or (last is not None and last!=got)))
        correct=good and t in H.answers(topic,intent,issue,got)
        return correct,got,good
    if intent==H.RECAP:
        good=(last is not None and got==last and got//3==issue and t.count(topic)==1)
        return good and t in H.answers(topic,intent,issue,last),last,good
    ok=t in H.answers(topic,intent,issue,None)
    return ok,None if intent==H.CONCERN else last,ok


@torch.inference_mode()
def trial(model,docs,mode,known):
    n=len(docs)
    sessions=[Session() for _ in docs]
    last=[None]*n
    results=[[] for _ in docs]
    for j in range(len(docs[0].acts)):
        generations=reply_batch(model,sessions,[r.lines[j] for r in docs],limit=112)
        for i,(d,g) in enumerate(zip(docs,generations)):
            a,u,issue=d.acts[j],d.lines[j],d.issues[j]
            ok,last[i],action=check(g.text,a,issue,d.subject,last[i])
            expected=None if j else H.cut(u,d.subject)
            code=P.describe(g.agenda)
            row=dict(user=u,answer=g.text,error=g.error,reference=H.ACTS[a],issue=issue,
                     visible_method=identify(g.text),note=code,boundary=g.interval,
                     has_span=(g.interval==expected),free=g.mode=="chat",valid=bool(g.text),
                     action=action,strict=ok,plan=(code.get("action")=="habit" and
                     code.get("intent")==a and code.get("issue")==issue and g.payload==d.subject),
                     training_input=fingerprint(u) in known if known is not None else None,
                     clipped=(g.full_prompt>model.context+3))
            results[i].append(row)
    flags=[]
    counts=Counter()
    used=Counter()
    paths=Counter()
    examples=[]
    for i,(d,log) in enumerate(zip(docs,results)):
        r={"span":log[0]["has_span"],"first":log[0]["strict"],
           "no_spurious":all(z["has_span"] for z in log[1:]),
           "routed":all(z["free"] for z in log),
           "valid":all(z["valid"] for z in log),"all":all(z["strict"] for z in log),
           "all_plan":all(z["plan"] for z in log),
           "truncated":any(z["clipped"] for z in log)}
        for z in log:
            if z["reference"] in ("ask","other") and z["visible_method"] is not None:
                used[z["visible_method"]]+=1
            counts["turns"]+=1
            counts["seen"]+=int(bool(z["training_input"]))
            for tag in ("has_span","valid","free","action","strict","plan"):
                counts[tag]+=int(z[tag])
        if mode=="intent":
            r["directive"]=log[-1]["strict"]
        else:
            r.update(concern=log[-5]["strict"],listen=log[-4]["strict"],suggest=log[-3]["strict"],
                     different=log[-2]["strict"],recap=log[-1]["strict"],
                     plan_visible=all(z["action"] for z in log[-3:]),
                     last_three=all(z["strict"] for z in log[-3:]))
            if mode=="shift":
                # The listening task comes before the second complaint here.
                r.update(concern=log[-4]["strict"],listen=log[-5]["strict"])
            paths[(log[-3]["visible_method"],log[-2]["visible_method"])]+=1
        flags.append(r)
        if mode=="written" or i<4 or (not r["all"] and len(examples)<8):
            examples.append(dict(i=i,subject=d.subject,flags=r,transcript=log))
    bits={k:np.asarray([r[k] for r in flags],dtype=np.uint8) for k in flags[0]}
    both={k:int(z.reshape(-1,2).all(1).sum()) for k,z in bits.items()} if mode!="written" else {}
    metrics={k:int(z.sum()) for k,z in bits.items()}
    out=dict(n=n,pairs=n//2 if both else 0,turns=dict(counts),counts=metrics,both=both,
             uses=dict(used),distinct_pairs=sum(None not in t for t in paths),examples=examples)
    return out,bits


def main():
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path,nargs="+")
    p.add_argument("--n",type=int,default=64)
    p.add_argument("--seed",type=int,default=845182)
    p.add_argument("--out",type=Path,default=Path("results/habits-test"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.models:
        m=Joint.load(path,a.device)
        fit=path.with_suffix(".input.sha256")
        known=set(fit.read_text().splitlines()) if fit.exists() else None
        report=dict(file=path.name,seed=a.seed,n=a.n,params=counts(m),notes=m.habits,
                    focus=m.focus,view=m.view,training_hashes=known is not None,tests={})
        data={}
        for mode in a.modes:
            stats,bits=trial(m,cases(mode,a.n,a.seed),mode,known)
            report["tests"][mode]=stats
            data.update({mode+"_"+k:v for k,v in bits.items()})
            (a.out/(path.stem+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
            np.savez_compressed(a.out/(path.stem+".npz"),**data)
            print(path.name,mode,stats["counts"],stats["both"].get("all"),flush=True)


if __name__=="__main__":
    main()


"""Offline demonstration, no data generator or inference service."""
import argparse
from pathlib import Path
import torch
from .joint import Joint,Session,reply_batch
from .language import LEX
from .net import counts


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=Path("models/dialogue.pt"))
    p.add_argument("--temperature",type=float,default=0.)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    torch.set_num_threads(1)
    m=Joint.load(a.model,a.device)
    s=Session()
    print(f"日常会話の実験版　{counts(m)['total']:,} 係数　/reset で履歴消去　/quit で終了")
    n=0
    while True:
        try:
            x=input("あなた > ")
        except (EOFError,KeyboardInterrupt):
            break
        if x=="/quit":
            break
        if x=="/reset":
            s=Session()
            n=0
            continue
        if not x:
            continue
        y=reply_batch(m,[s],[x],a.temperature,a.seed+n)[0]
        if a.trace:
            print("経路",y.mode)
            if y.agenda:
                print("生成計画",y.agenda)
            for key,z in (("入力",y.interpretation),("応答",y.decision)):
                for row in z:
                    print(key," ".join(s.words.get(i,LEX[i]) for i in row))
        print("モデル >",y.text if not y.error else f"［生成失敗　{y.error}］")
        n+=1


if __name__=="__main__":
    main()

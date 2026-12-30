"""Data only. Everyday Japanese with an unmarked changeable proper name.

No templates are imported by the runtime. The agent decides whether to state
an entity, offer a suggestion or simply listen, then generates every token.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache

from . import protocol as P
from .days import Exchange


# The final alternative on each user line appears only in the paraphrase test.
MENTIONS=(
    "今度{}に行くよ。|来週は{}に遊びに行くんだ。|今度の行き先は{}だよ。|休みに{}に行くことにした。|週末、{}に行く予定なんだ。|次の旅の目的地、{}に決まったんだ。",
    "最近{}っていう本を読んでるよ。|今度は{}を読むことにした。|いま読んでる本は{}だよ。|次に読む本は{}にしたよ。|{}って本を読み始めたんだ。|読みかけの小説のタイトルは{}っていうの。",
    "猫の名前は{}にしたよ。|うちの猫は{}っていうんだ。|猫を飼い始めたんだ。名前は{}だよ。|子猫に{}って名前をつけたよ。|うちの猫の名前は{}だよ。|新しく家族に加わった猫を{}と呼んでるよ。",
    "今度{}さんと遊ぶよ。|会う友達は{}さんだよ。|こんど{}さんと会うんだ。|週末は{}さんと会うよ。|{}さんと遊ぶ約束をしたよ。|休みの日に顔を合わせるのは{}さんなんだ。")
UPDATES=(
    "やっぱり{}に行くよ。|予定変更で、行き先は{}になったよ。|今度は{}に変更だよ。|行き先を{}に変えたよ。|結局、足を運ぶ先は{}になったよ。",
    "間違えた。題名は{}だった。|ごめん、本の題名は{}だよ。|勘違いしてた。正しくは{}だよ。|やっぱり{}を読むよ。|タイトルを言い間違えた。本当は{}だよ。",
    "ごめん、猫の名前は{}だった。|名前を{}に変えたよ。|やっぱり{}って呼ぶことにした。|猫の名前、今度は{}だよ。|呼び名の件、最終的に{}で落ち着いたよ。",
    "ごめん、会うのは{}さんだった。|やっぱり{}さんと遊ぶよ。|今度会う友達は{}さんに変わったよ。|予定変更で{}さんと会うよ。|相手が変わって、{}さんと待ち合わせることになったよ。")
NICE=(
    "景色が楽しみなんだ。|初めてだからわくわくする。|写真を撮るのが楽しみだよ。|出発が待ちきれないくらいだよ。",
    "続きがすごく楽しみ。|もう夢中になってるよ。|話が面白くてうれしいな。|気づいたら時間を忘れるほど面白くて。",
    "やっと近くに来てくれてうれしい。|とてもかわいいんだ。|甘えてくれるようになってうれしいよ。|ひざで眠ってくれて幸せな気分だよ。",
    "久しぶりだから楽しみ！|会えるのがうれしいよ。|たくさん話せそうで楽しみだよ。|会う日が待ち遠しくてたまらないよ。")
WORRIES=(
    "道に迷いそうで心配。|乗り換えが少し不安なんだ。|一人で行けるか心配だよ。|たどり着けるかどうか考えると落ち着かなくて。",
    "最後まで読めるか心配。|長いから不安なんだ。|読む時間がなくて困ってる。|何日も同じページで止まっていて、落ち込んできた。",
    "まだ慣れてくれなくて心配。|隠れてばかりで不安だよ。|なかなか近くに来なくて悲しいな。|ずっと家具の陰にいて寂しくなってきたよ。",
    "会話が続くか不安なんだ。|久しぶりでちょっと緊張してる。|何を話したらいいか心配。|話が途切れたらと思うと気が重いよ。")
EARLY=(
    "一番最初はどこに行くって言った？|最初の行き先を覚えてる？|もともとの行き先を教えて。|真っ先に候補にしたのはどこだっけ？",
    "最初に言った題名は何？|最初の本の名前を覚えてる？|もともとの本の題名を教えて。|初めに口にした書名は何だった？",
    "最初に言った猫の名前は？|猫の最初の名前を覚えてる？|もともと猫を何て呼んでた？|初めの呼び名は何だったかな。",
    "最初は誰と会うって言った？|最初に言った友達の名前は？|もともと誰と遊ぶんだっけ？|当初は誰と顔を合わせるはずだった？")
NOW=(
    "どこに行くって言ったか覚えてる？|今の行き先はどこ？|行き先を教えて。|結局どこに行くんだっけ？|行き先、最後はどこで落ち着いたんだっけ。",
    "今の本の題名は何？|何を読むって言った？|読む本の名前を覚えてる？|結局どの本だっけ？|手元に置いているのは何ていう作品だっけ。",
    "猫の名前を覚えてる？|うちの猫、何ていうんだっけ？|今の猫の名前は何？|猫の名前を教えて。|この子を今は何て呼ぶか分かる？",
    "誰と遊ぶんだっけ？|今度会うのは誰？|会う友達の名前を覚えてる？|結局誰と会うんだっけ？|最後に約束した相手が誰か思い出せる？")
ADVICE="何かいい方法ある？|あなたの意見も聞かせて。|ちょっとアドバイスがほしいな。|何かコツはあるかな？|私の立場なら、どうすると思う？"
LISTEN="今は聞いてほしいだけ。|ちょっと話を聞いてほしいな。|アドバイスはいらないよ。|ただ聞いてくれる？|解決しなくていいから、相づちを打ってくれたらうれしいな。"
THANKS="聞いてくれてありがとう。|相談してよかった。|ありがとう、少し落ち着いたよ。|助かったよ、ありがとう。|付き合ってくれたおかげで気が楽になったよ。"
HELLO=(
    "{}に行くんだね。どんな気分？|{}に行くんだ。楽しみなことはある？",
    "{}を読んでるんだね。どんな感じ？|{}を選んだんだね。面白そう？",
    "{}っていうんだね。どんな猫なの？|{}ってかわいい名前だね。もう家には慣れた？",
    "{}さんに会うんだね。どんな気分？|{}さんと遊ぶんだ。久しぶりなの？")
CHANGED=(
    "今度は{}に行くんだね。|そうなんだ。行き先は{}だね。",
    "そうなんだ。題名は{}だね。|わかった。{}っていう本なんだね。",
    "今は{}って呼ぶんだね。|なるほど、{}っていうんだね。",
    "{}さんに会うんだね。|そうなんだ。今度は{}さんだね。")
HAPPY=(
    "それは楽しみだね！どんな景色が見られるかな。|いいね！旅の話、また聞きたいな。",
    "夢中になれる本があるっていいね。|いいね！続きが気になるね。",
    "よかったね！一緒にいると癒やされそう。|それはうれしいね。かわいいだろうな。",
    "楽しみだね！話したいことがたくさんありそう。|よかったね！会える日が楽しみだね。")
WORRIED=(
    "初めての道は心配になるよね。|そっか。無事に着けるか不安だよね。",
    "そっか。読み進められないと焦るよね。|気になるのに読めないのはもどかしいね。",
    "姿が見えないと心配になるよね。|そっか。仲良くなりたいよね。",
    "話が続くか心配になるよね。|そっか。久しぶりだと緊張するよね。")
SUGGESTIONS=(
    "行き方を先に調べてみよう。地図を保存しておくと安心だよ。|目印を一つ決めておこう。途中で休める場所もあるといいね。",
    "まずは一日に一ページだけ読んでみない？好きなところにしおりを挟んでおこう。|寝る前に五分だけ読むのはどうかな。続きは明日でもいいよ。",
    "静かに休める場所を用意してみよう。近づいてくるまで待ってみてね。|少し離れて座ってみようか。向こうから来るまでそっとしておこう。",
    "最近の楽しみを聞いてみたらどうかな。自分の近況も少し話せるといいね。|一緒に過ごした日のことを思い出してみよう。そこから話を広げられそうだよ。")
EARS="うん、聞いてるよ。ゆっくり話してね。|わかった。話したいところからでいいよ。|もちろん。続きも聞かせて。"
ACK="こちらこそ話してくれてありがとう。|いつでも聞くよ。|うん。また話そうね。"
PAST=("最初は{}に行くって言ってたよ。","最初に聞いた題名は{}だったよ。","最初は{}って言ってたよ。","最初は{}さんだったよ。")
PRESENT=("今の行き先は{}だよ。","本の題名は{}だよ。","今の名前は{}だよ。","今度会うのは{}さんだよ。")


PARTS=(
    ("青空 月見 海風 朝日 夕日 星見 みどり 花咲 白鳥 かえで あおい 山吹",
     "公園 駅 広場 温泉 湖 港 神社 橋 海岸 山 水族館 台"),
    ("月 星 風 海 空 春 灯り 夢 雨 旅人 小鳥 明日",
     "の道 の物語 の色 の音 の記憶 の手紙 の庭 のうた の約束 の時間 の森 のかけら"),
    ("ミ ル モ ソ ポ ユ ハ チ サ コ メ フ",
     "ント ナ カ チ キ スケ コ タ オ ク マ ロ"),
    ("キリ アオ サクラ カワ カミ ヤマ ミヤ ナカ タカ カネ モリ サカ",
     "ヤ ミ タ キ イ ノ ナ カ バラ シマ ダ ハラ"))
KANA="アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワン"
RARE="琥珀翠澪梓樹黎朔渚楓鶴凪遥暁燈柊楠彗敦駿龍珊瑚峰葵桐碧颯燕郁"


@lru_cache(None)
def pool(d,held):
    a,b=PARTS[d]
    return tuple(p+q for i,p in enumerate(a.split()) for j,q in enumerate(b.split())
                 if ((i+2*j)%3==2)==held)


def sample_name(rng,d,mode):
    if mode=="fit":
        if rng.random()<.65:
            return rng.choice(pool(d,False))
        # Reserve four initials and lengths above six for extrapolation.
        return rng.choice("".join(c for c in KANA if c not in "レホヒユン"))+"".join(rng.choices(KANA,k=rng.randint(2,5)))
    if mode in ("seen","held","paraphrase"):
        return rng.choice(pool(d,mode!="seen"))
    if mode=="foreign":
        return "".join(rng.choices(RARE,k=rng.randint(2,4)))
    if mode in ("long","nonce"):
        return rng.choice("レホヒユ")+"".join(rng.choices(KANA,k=rng.randint(8,11) if mode=="long" else 3))
    raise ValueError(mode)


def distinct(rng,d,mode,n):
    out=[]
    while len(out)<n:
        z=sample_name(rng,d,mode)
        if mode=="fit" and any(z in pool(j,True) for j in range(4)):
            continue
        if mode=="nonce" and any(z in pool(j,False) for j in range(4)):
            continue
        if any(z in s or s in z for s in out):
            continue
        out.append(z)
    return out


def options(d,act,name):
    source=(HELLO[d],CHANGED[d],HAPPY[d],WORRIED[d],SUGGESTIONS[d],EARS,ACK,PAST[d],PRESENT[d])[act]
    return tuple(z.format(name) for z in source.split("|"))


def ask(rng,d,act,name,unseen):
    source=(MENTIONS[d],UPDATES[d],NICE[d],WORRIES[d],ADVICE,LISTEN,THANKS,EARLY[d],NOW[d])[act]
    seq=source.split("|")
    return (seq[-1] if unseen else rng.choice(seq[:-1])).format(name)


@dataclass
class Script:
    domain:int
    first:str
    last:str
    acts:list
    turns:list


def script(lx,rng,d,v1,v2,acts,unseen=False):
    turns=[]
    for a in acts:
        value=v1 if a in (P.MENTION,P.ORIGINAL) else v2 if a in (P.REPLACE,P.LATEST) else ""
        user=ask(rng,d,a,value,unseen)
        code=P.note(d,a,lx.encode(value))
        text=rng.choice(options(d,a,value))
        turns.append(Exchange(user,code,text))
    return Script(d,v1,v2,acts,turns)


def flow(rng,evaluation=False):
    z=[P.MENTION]
    if evaluation or rng.random()<.76:
        z.append(P.REPLACE)
    if evaluation or rng.random()<.9:
        z.append(rng.choice([P.NEGATIVE,P.POSITIVE]))
    if evaluation or rng.random()<.84:
        z.append(rng.choice([P.TIPS,P.HEAR]))
    if evaluation or rng.random()<.55:
        z.append(P.APPRECIATE)
    z.extend(rng.sample([P.ORIGINAL,P.LATEST],2))
    return z


def training(lx,rng,focus):
    d=rng.randrange(4)
    v1,v2=distinct(rng,d,"fit",2)
    z=flow(rng)
    if focus=="start":
        z=z[:rng.randint(1,2)] if P.REPLACE in z else z[:1]
    elif focus=="emotion":
        # Include at least one continuation that is not a name.
        if not set(z)&{P.NEGATIVE,P.POSITIVE,P.TIPS,P.HEAR,P.APPRECIATE}:
            z.insert(-2,rng.choice([P.NEGATIVE,P.POSITIVE]))
        z=z[:rng.choice([i+1 for i,a in enumerate(z) if a in
                         (P.NEGATIVE,P.POSITIVE,P.TIPS,P.HEAR,P.APPRECIATE)])]
    elif focus=="recall":
        if rng.random()<.60:
            z=z[:-1]
    else:
        raise ValueError(focus)
    if P.REPLACE not in z:
        v2=v1
    return script(lx,rng,d,v1,v2,z).turns


def counterfactual(lx,rng,d,mode):
    import random
    v1,v2,v3=distinct(rng,d,mode,3)
    z=flow(rng,True)
    seed=rng.getrandbits(64)
    examples=[script(lx,random.Random(seed),d,v1,new,z,mode=="paraphrase") for new in (v2,v3)]
    assert [j for j,(x,y) in enumerate(zip(*([e.user for e in ex.turns] for ex in examples)))
            if x!=y]==[1]
    return examples

"""Teachers for conversations about starting an activity. No runtime imports
this module. Topics have no associated answer. A stated difficulty is needed
to choose a useful strategy. Spoken suggestions must also work without notes.
"""
from __future__ import annotations
from dataclasses import dataclass
from . import protocol as P
from .joint import END,talk_prompt
from .train_binding import cut

ISSUES=("time","begin","worry","forget","focus")
ACTS=("neutral","eager","anxious","concern","hear","ask","other","recap","thanks")
NEUTRAL,EAGER,ANXIOUS,CONCERN,HEAR,ASK,OTHER,RECAP,THANKS=range(9)
KINDS=("first","concern","hear","ask","other","recap","thanks")

# There is a hole in the training support for each of these names. The
# decision is determined by the complaint, never by a topic-only table.
TOPICS="""ピアノ カメラの勉強 中国語の会話 フットサル 手芸 ギターの練習 陶芸 お菓子作り ヨガ 観葉植物の世話
小説の執筆 水泳 作曲の勉強 料理 そろばん 速読 コーヒーの勉強 漢字の練習 版画 ゲーム作り
読書 片づけ 靴磨き 将棋 園芸 週末のランニング イラスト 囲碁 作り置き 日記
家庭菜園 俳句 フランス語 編み物 スケボー 筋トレ 書道 瞑想 バイオリン フラダンス
絵本の読み聞かせ ベースの練習 カード作り 細かいところの掃除 脚本の執筆 模型の塗装 旅行の貯金 漫画の下描き 一人でできる体操 ダンス
毎日の体調の記録 机の上の整理 写真の編集 パン作り プログラミング 歌の練習 発音練習 美術史の勉強 毎朝の読書 速記""".split()
assert len(TOPICS)==len(set(TOPICS))==60

def held(topic,issue):
    return (TOPICS.index(topic)+issue)%len(ISSUES)==4

def pick(rng,choices):
    return rng.choice(choices.split("|"))

def interpolate(rng,choices,**kw):
    return pick(rng,choices).format(**kw)


LEAD="||そういえば、|ねえ、|あのね、|ちょっと聞いて。|聞いてよ、|実はね、|ところで、|相談なんだけど、|あのさ、|えっと、|そうだ、|それでね、|うん、"
INTRO_TIME="|||最近|今月から|来年から|この間から|友人に誘われて|思い切って|この春|そろそろ|来月|今日から|これから|今度|少しずつ|前から気になってた|毎日|仕事の後に|週末に|まずは"
INTRO_PHRASE=(
    "{t}{x}を始めたいんだ|{t}{x}を始めたよ|{t}{x}を始めてみた|{t}{x}を始めることにした|"
    "{t}{x}をやってみたい|{t}{x}を習慣にしたいんだ|{t}{x}を始めてみるつもり|{t}{x}を始めます|"
    "{t}{x}に挑戦しようかな|{t}{x}に挑戦してみるよ|{t}{x}を続けたいと思ってる|{t}{x}をやってるんだけどね|"
    "{t}{x}にチャレンジするんだ|{t}{x}をやってみようかなって|{t}{x}を始めようと思うんだけど|"
    "{t}{x}を続けられたらなって|{t}{x}を始める予定なんです|{t}{x}を続けたいなあ|"
    "{t}{x}をやりたいんです|次の目標は{x}だよ|{x}、始めようかな|{t}{x}に取り組みたい|"
    "{t}{x}、やってみようと思ってます|{t}{x}を始めるつもりだよ|{t}{x}を始めたばかりだよ|"
    "挑戦したいことがあるんだ。{x}だよ|新しい趣味は{x}だよ|やりたいのは{x}なんだ")
EXCITED=("楽しみで仕方ない|うれしいな|すごく楽しい|とても嬉しいです|面白いね|いい気分だよ|"
         "すごく楽しみだな|わくわくしてるよ|今とっても幸せ|早くやりたい|今から待ち遠しいな|本当に楽しみ")
NERVOUS=("自信がないなあ|大丈夫か不安なんだ|ちょっと怖いかも|かなり緊張してます|心配になってきた|"
         "なんか不安|うまくいくか心配|気が重いよ|できるかどうか不安だよ|すごく緊張する|不安だなあ|こわいです")
DIFFICULTY=(
    "時間がない|一日の予定が詰まってる|暇がない|忙しい|まとまった時間が取れない|仕事が忙しすぎる|"
    "家のことに追われて時間が足りない|時間を作るのが難しい|帰りが遅くて時間が残らない|長い時間は無理|"
    "やる時間がほとんどない|暇を作れない|時間に余裕がない|時間が全然取れない|なかなか時間を確保できない",
    "どうやって始めたらいいか分からない|何から始めるか迷ってる|最初に何をするのか分からない|"
    "やることが多くて迷う|何をやればいいか全然分からない|最初の一歩を選べない|始め方で困ってる|"
    "初心者で何から手をつけていいか分からない|いろいろあって決められない|とっかかりが分からない|"
    "始める手順が分からない|どこから手をつければいいか迷う|何からやるか決められない",
    "自信が持てない|一回でも失敗するのが怖い|人と比べてしまって自信がない|皆に見られるのが不安|"
    "うまくできるか不安|上手な人がいると緊張する|間違えるのが恥ずかしい|失敗したら怖い|"
    "緊張してしまう|下手なのが恥ずかしい|人の目が気になる|失敗しないか心配|自分にできる気がしない|"
    "間違えるんじゃないかと思うと不安|失敗を考えると心配",
    "いつも忘れる|うっかり忘れちゃう|日がたってから思い出す|翌日まで思い出せない|気づくと忘れてる|"
    "忘れっぽくて困ってる|次の日には忘れてる|よく忘れてしまう|よく忘れる|頭から抜けちゃう|"
    "つい他のことをして忘れる|いつも後になって思い出す|忘れてばかりいる|すぐ忘れちゃう|忘れてしまう",
    "注意がそれる|気が散る|周りが気になって集中できない|スマホをいじってばかりいる|集中力がない|"
    "すぐ他のことを考えてしまう|集中できなくて困ってる|途中で別のことをしてしまう|"
    "ちょっとした音で気が散る|集中が続かない|気が散ってしまう|スマホに気を取られる|集中力が切れる|"
    "すぐ他のことに気を取られる|雑音が気になる")
HEARING=(
    "うなずいてもらえるだけでいい|聞き役になって|話を聞くだけでいい|アドバイスはいらない|"
    "解決しなくていいから聞いて|アドバイスせずにただ聞いてほしい|今は話したいだけ|"
    "聞いていてくれるだけでいい|何も言わずに聞いてくれない|ただ話を聞いてほしい|"
    "答えを求めてないよ|解決策は求めてない|相談じゃなくて話したいだけ|意見はまだいいよ|"
    "今は話を聞いて|ただの愚痴だよ|まず聞いてほしいな|何も提案しないでほしい")
ASKING=(
    "どうすればいいかな|何か方法が知りたい|何か提案してほしい|いい案ない|やり方を教えて|"
    "できることはある|一緒に何か考えて|どうすればいいと思う|いい方法ある|何かいい案はないかな|"
    "アドバイスして|工夫できるかな|やっぱり方法を一つ教えて|解決策を考えてくれる|相談に乗って|"
    "どうすればいいか教えてほしい|何か一つ案を出してくれる|アイデアを聞きたい")
OTHER_REQUEST=(
    "それは難しそう。別のやり方は|もう一案ほしい|他には|それ以外は|ほかにもある|違うのがいい|"
    "違う案を出してくれる|別の方法を教えて|それじゃなくてほかのがいい|ほかにはどうかな|"
    "それ以外も教えて|もっと違う方法はある|別のアイデアは|ほかにも知りたい|他の案が欲しい")
RECAP_REQUEST=(
    "その案にしよう。短くまとめて|それにする。どうするんだっけ|私の目標とやり方をまとめて|"
    "今の提案を確認させて|いいね。何をするかもう一度教えて|これで決まり。ひと言で整理して|"
    "やることと最後の提案を復習しよう|今の方法でいくよ。まとめてくれる|"
    "その方法で何をするんだっけ|最後に目標と計画を確認して|決まったことをもう一度言って|"
    "さっきのやり方を短くまとめてくれる|これからすることをおさらいしたい|何をどうすることになった")
THX="ありがとう|助かった|話せてよかった|やってみるね、ありがとう|ありがとうね|ありがとう、頑張る|感謝してるよ|どうもありがとう"

# The reason follows the concrete action, and must change with the action.
# One action can be useful across many new activities.
METHODS=(
    ("まずは一回だけ、五分に区切ってみる","短くても始められる"),
    ("一週間の予定から空いている日を一日選ぶ","毎日やらなくても続けられる"),
    ("準備だけ先に済ませておく","少し時間ができたときにすぐ始められる"),
    ("やりたいことを紙に書き出して一つ選ぶ","次にすることが見えてくる"),
    ("初めての人向けの見本を一つ探す","最初の一歩を想像しやすい"),
    ("経験のある人に最初の一歩を聞いてみる","自分だけで決めずに済む"),
    ("まずは一人で試してみる","人の目を気にせず試せる"),
    ("できたことを一つだけ書き留める","小さな進歩にも気づける"),
    ("最初からうまくやろうとせず、練習だと考える","失敗してもやり直せる"),
    ("思い出したい時間に通知を設定する","忙しくても合図が届く"),
    ("いつも見る場所にメモを貼る","自然に目に入る"),
    ("いつもの習慣のすぐ後にやってみる","思い出すきっかけができる"),
    ("スマホを手の届かない所に置く","途中で画面を見ずに済む"),
    ("静かな場所に移ってみる","周りの音に気を取られにくい"),
    ("気になることを先に紙に書いておく","目の前のことに集中しやすい"),
)
assert len(METHODS)==3*len(ISSUES)
ECHO=(
    ("時間を作るのが難しいんだね。","忙しいと時間が足りないよね。"),
    ("何から始めるか迷ってるんだね。","最初の一歩が難しいんだね。"),
    ("うまくいくか心配なんだね。","失敗が怖くなることもあるよね。"),
    ("気づいたら忘れてるんだね。","思い出すのが難しいんだね。"),
    ("集中が続かないんだね。","気が散るのって困るよね。"),
)
INVITE=("今は話を聞こうか？","何か一緒に考えてみる？","今は聞いてほしい？それとも一緒に考えたい？")
LISTEN=("うん、聞いてるよ。","そっか、今は聞くね。","もちろん。ゆっくり話してね。")
PRESENCE=("話せるところからでいいよ。","無理に答えを出さなくていいよ。","話したいことがあったら続けてね。")
WELCOME=("こちらこそ、話してくれてありがとう。","うん、またいつでも話してね。","いつでも聞くよ。応援してるね。")
FEEL=(("を始めるんだね。","に挑戦するんだね。"),
      ("、楽しみだね。","、わくわくするね。"),
      ("、少し不安なんだね。","、緊張するんだね。"))
INTRO_Q=("気になることはある？","何か引っかかってることはある？","どんな気持ちでいる？")


@dataclass
class Turn:
    user:str
    intent:int
    issue:int|None
    method:int|None
    text:str

    def code(self,slot):
        return P.habit(self.issue,self.intent,self.method,slot)


def answers(topic,intent,issue=None,method=None):
    """Visible reference family, used for teaching and strict evaluation."""
    if intent<=ANXIOUS:
        return [topic+s+t for s in FEEL[intent] for t in INTRO_Q]
    if intent==CONCERN:
        return [a+b for a in ECHO[issue] for b in INVITE]
    if intent==HEAR:
        return [a+b for a in LISTEN for b in PRESENCE]
    if intent==THANKS:
        return list(WELCOME)
    action,reason=METHODS[method]
    if intent==RECAP:
        return [topic+"は、"+action+t for t in ("ことにしたね。","んだよね。","のが今回の案だよ。")]
    assert intent in (ASK,OTHER)
    lead=("", "例えば、","それなら、") if intent==ASK else ("じゃあ、","それなら、","別の案だけど、")
    return [l+action+a+reason+b for l in lead for a in ("のはどうかな。","のはどう？") for b in ("からね。","よ。")]


def user(rng,topic,intent,issue):
    lead=pick(rng,LEAD)
    if intent<=ANXIOUS:
        z=interpolate(rng,INTRO_PHRASE,t=pick(rng,INTRO_TIME),x=topic)
        if intent:
            z+=pick(rng,"。|、|！|。でも、" if intent==ANXIOUS else "。|、|！|。")+pick(rng,(EXCITED,NERVOUS)[intent-1])
        return lead+z+pick(rng,"。||！|。")
    if intent==CONCERN:
        start=pick(rng,"|でも|ちょっと|ただ、|それがさ、|実は|なんだか|最近|今は|どうしても|一つ困ってて、")
        phrase=pick(rng,DIFFICULTY[issue])
        ending=pick(rng,"。|んだ。|よね。|んです。|んだよね|の。|よ。|…|んだけど。|んだよ。")
        if phrase.endswith(("心配","不安","無理")):
            if ending.startswith(("ん","の")):
                ending="な"+ending
            elif ending.startswith("よ"):
                ending="だ"+ending
        return lead+start+phrase+ending
    text=pick(rng,{HEAR:HEARING,ASK:ASKING,OTHER:OTHER_REQUEST,RECAP:RECAP_REQUEST,THANKS:THX}[intent])
    return lead+text+pick(rng,"。||？|。|！" if intent in (ASK,OTHER,RECAP) else "。|。||！")


def conversation(rng,kind):
    """Draw one supervised target and a varying causal history.

    The topic is reused throughout. When a concern changes, a new suggestion
    may be selected; it is never chosen from the subject alone.
    """
    assert kind in KINDS
    topic=rng.choice(TOPICS)
    allowed=[i for i in range(len(ISSUES)) if not held(topic,i)]
    turns=[]
    issue=None
    method=None
    def add(intent):
        text=user(rng,topic,intent,issue)
        turns.append(Turn(text,intent,issue,method,rng.choice(answers(topic,intent,issue,method))))
    add(rng.randrange(3))
    if kind=="first":
        return topic,turns
    issue=rng.choice(allowed)
    add(CONCERN)
    if rng.random()<.13:
        if rng.random()<.5:
            add(HEAR)
        issue=rng.choice([i for i in allowed if i!=issue])
        add(CONCERN)
    if kind=="concern":
        return topic,turns
    if kind=="hear" and rng.random()<.83:
        add(HEAR)
        return topic,turns
    if rng.random()<.47:
        add(HEAR)
        if kind=="thanks" and rng.random()<.47:
            add(THANKS)
            return topic,turns
    method=3*issue+rng.randrange(3)
    add(ASK)
    if kind=="ask":
        return topic,turns
    if kind=="other" or rng.random()<.53:
        method=3*issue+(method+1+rng.randrange(2))%3
        add(OTHER)
    if kind=="other":
        return topic,turns
    if kind=="hear":
        add(HEAR)
    elif kind=="recap":
        add(RECAP)
    elif kind=="thanks":
        if rng.random()<.48:
            add(RECAP)
        add(THANKS)
    else:
        raise ValueError(kind)
    return topic,turns


def encode(lx,doc,slot,coded):
    topic,turns=doc
    def replace(s):
        a,b=cut(s,topic)
        return lx.encode(s[:a])+[slot]+lx.encode(s[b:])
    def x(z):
        return replace(z.user) if z.intent<=ANXIOUS else lx.encode(z.user)
    def y(z):
        return replace(z.text) if z.intent<=ANXIOUS or z.intent==RECAP else lx.encode(z.text)
    hist=[]
    for z in turns[:-1]:
        hist.extend(([],z.code(slot)) if coded else (x(z),y(z)))
    z=turns[-1]
    src=talk_prompt(hist+[x(z)],320)
    content=y(z)
    assert lx.decode(x(z),{slot:topic})==z.user
    assert lx.decode(content,{slot:topic})==z.text
    prefix=z.code(slot) if coded else []
    target=prefix+content+[END]
    ptr=(z.user,cut(z.user,topic) if z.intent<=ANXIOUS else None)
    return (src,target),len(prefix),ptr


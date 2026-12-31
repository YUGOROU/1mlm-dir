"""Training-only episodes. Each event is an arbitrary Japanese clause.

A reference family checks provision of a response act, not its naturalness.
The decoder does not import this file or any of its Japanese expressions.
"""
from __future__ import annotations
from dataclasses import dataclass
from . import protocol as P
from .joint import END,talk_prompt
from .train_binding import cut

MOODS=("joy","relief","worry","sad","anger","surprise")
ACTS=("tell","react","shift","hear","support","recap","thanks")
TELL,REACT,SHIFT,HEAR,SUPPORT,RECAP,THANKS=range(7)

# All fixed events and fillers in this module belong only to training.
EVENTS="""友人に手紙をもらった 近所にお店ができた お気に入りの店が移転した 料理を焦がした くじで旅行が当たった
上司から大きな仕事を任された 趣味の仲間が増えた 旅行が延期になった 電話を家に忘れた 雨で試合が中止になった
父と初めて一緒に料理した 子供が初めて歩いた 同僚が退職した 誕生日に贈り物が届いた 弟が進学した
新しい部屋が見つかった パソコンが壊れた 長い会議が終わった 新しい仕事を始めた 面接が終わった
飼ってる犬が芸を覚えた アルバムが完成した 迷子の犬が見つかった 財布をなくした 先生に褒められた
後輩ができた 家族で温泉に行った 先輩とけんかした 朝から寝坊した 待ち合わせに遅れた
久々に家族に会えた 知らない人に道を聞かれた 変な夢を見た 初めて飛行機に乗った 仕事で失敗した
楽しみにしてた舞台を見た 会社に遅刻した 新しい靴で転んだ 試験に受かった 発表が終わった
昼休みに財布を拾った 近くでお祭りがあった 注文した物が間違ってた 小学生の頃のノートを見つけた 友達から急に連絡があった
新しい席に移った 家の鍵を落とした 自転車が壊れた 大会で入賞した 同じミスを繰り返した
苦手な仕事を任された 山の上から海が見えた 映画館で知り合いに会った 届くはずの荷物が来なかった 兄が結婚した
明日からの予定が変わった 週末に里帰りした 旅行の予定がなくなった 職場で意見が通った 展示会に行った
カメラを修理に出した 読みたかった本を借りられた ペットの具合がよくなった 後輩の相談に乗った 仕事の担当が変わった
電車の中に傘を忘れた 祖母に会いに行った 試合に出られることになった 初めて海に潜った バイトが決まった
ラジオで名前を呼ばれた 書いた文章が採用された 引っ越すことになった 壊れた時計が直った 友達が遠くに行くことになった
職場の人と食事に行った 試験に落ちた たくさん質問された 長く使ってた机を手放した 知り合いと仲直りした""".split()
assert len(EVENTS)==len(set(EVENTS))==80

OPENING="|||||ねえ、|ちょっと聞いてよ、|聞いてほしいんだけど、|あのさ、|そういえば、|えっとね、|あのね、|聞いてよ。|実は|それがね、|ねえ。|私さ、|私ね、|ちょっと聞いて。|そうだ、|今日ね、|昨日さ、"
TIME="|||||この前|昨日|さっき|今日|こないだ|今朝|この間|昨日の夜|少し前に|先週|最近|先月|このあいだ|土曜日に"
ENDING="んだ|んだよ|んだよね|の|んです|んだけどさ|んだけど|んだって|のよ|んですけど|よ|んだ|のね|||"
PUNCT="|||。|。|。|！|…"
TONE="|||一言で言うと|なんていうか、|正直|正直なところ|たぶん|ただ|自分でも驚くくらい|そのときは|うん、|実はね、|なんだか|結構|すごく|かなり|とても|思ったより|ちょっと|本当に"
SHIFTING="でも今は|今は|だけど今は|それが、今は|今になって|でもその後は|でもだんだん|そう思ってたけど今は|気持ちが変わって、|ところが|それが今では|うん、でも|なのに今は|それから|今は逆に|でもね、|今の気持ちはね、|そうだったけど|時間がたったら"
MOOD_INPUT=(
    "うれしいよ|うれしかった|幸せだった|とってもうれしい|嬉しい気持ちになった|嬉しいよ|うれしくて仕方ない|最高の気分だ|嬉しいな|嬉しかったよ|すごく喜んでる|うれしくなった|嬉しいです|とても幸せ|笑顔が止まらない|うれしい気持ちだよ|嬉しかったんだよね",
    "ほっとした|安心したよ|ほっとしてる|肩の力が抜けた|安心できた|ほっとしたんだよね|ほっとしてるよ|ホッとした|安心してる|ほっとしました|安心したんだ|ほっとしたな|気持ちが楽になった|ホッとしてるところ|ほっとしたよ|一安心だよ",
    "不安になった|心配だったよ|心配だなあ|不安なんだ|心配になった|心配になってきた|すごく不安です|怖かった|なんだか怖い|不安な気持ちになった|不安でいっぱい|心配でたまらない|不安になってる|うまくいくか心配|とても心配です|落ち着かないくらい不安",
    "悲しかった|とってもさびしい|悲しい気分|泣きそうだった|涙が出そう|寂しくなった|すごく悲しいな|寂しくてね|寂しいよ|切なかった|悲しいんだ|寂しくなったんです|悲しくなったよ|さみしいな|少し悲しい|悲しくて泣いたよ",
    "腹が立った|頭に来た|腹が立ってる|イライラした|いらいらする|腹が立つよ|イライラしてるんだ|むかついた|腹が立ってきた|ずっと怒ってる|怒りが収まらない|ムカムカしてる|腹が立ちました|イライラして仕方ない|頭にきてる|腹立たしい",
    "びっくりした|びっくりしてる|驚いたよ|びっくりだね|予想外で驚いた|意外で驚いた|もうびっくり|驚きました|驚いてる|驚いたなあ|びっくりしたんだ|驚きだよ|ひどく驚いた|びっくりして声が出なかった|びっくりしたよ|とにかく驚いた")
PROMPTS={
    HEAR:"今は聞いてほしいだけ|話を聞いててね|相談じゃないから聞いてて|何も提案しなくていいよ|少しの間聞いて|アドバイスしなくていいから聞いてて|聞いてもらえたらそれでいい|ただの話だから聞いてるだけでいい|うなずくだけでいいんだ|今は話したいだけなんだ|聞き役をお願い|話を聞いてほしい|うん、話を聞いて",
    SUPPORT:"今の私に一言かけて|今の私に何か言ってくれる|何か優しい言葉が欲しい|一言もらえる|少し励ましてほしい|短く声をかけてほしいな|何か言葉をかけて|ひとこと応援してよ|今の気持ちに合わせて一言ちょうだい|もう少し気持ちに寄り添ってほしい",
    RECAP:"何があって私がどう感じたか覚えてる|気持ちと出来事を一緒に教えて|何が起きてどんな気持ちになったか確認したい|出来事と気持ちを短くまとめて|私の話を気持ちも入れて振り返って|どんなことがあってどう思ったんだっけ|私が話したことを簡単におさらいして|話したことと私の気持ちについてまとめて|最初からの心境を出来事と一緒に聞かせて|この話、気持ちも含めてもう一度言ってみて|私に起きたことと気持ちを思い出して",
    THANKS:"ありがとう|話せてよかった|聞いてくれてありがとう|ありがとね|話を聞いてくれて嬉しい|ここまで聞いてくれて助かった|なんかすっきりした、ありがとう|ありがとうね"}
WORDS=(
    ("うれしかった","うれしい","うれしかったんだね。","それはうれしいね。","何がいちばんうれしかった？","その喜びをゆっくり味わってね。"),
    ("ほっとした","ほっとしている","ほっとしたんだね。","ひと安心だね。","少し肩の力が抜けたかな？","安心できたなら、少しのんびりしよう。"),
    ("不安だった","不安な気持ちでいる","不安だったんだね。","心配になるよね。","いちばん気になっているのはどんなこと？","不安なときに急いで答えを出さなくてもいいよ。"),
    ("悲しかった","悲しい","悲しかったんだね。","寂しくなるよね。","よかったら、もう少し話してくれる？","悲しいときは無理に元気を出さなくていいよ。"),
    ("腹が立った","腹が立っている","腹が立ったんだね。","イライラしてたんだね。","どんなところが一番引っかかった？","腹が立ったときは、少し間を置いてもいいと思うよ。"),
    ("驚いた","驚いている","びっくりしたんだね。","それは驚いたね。","どんなところが意外だった？","驚くようなことの後は、ひと息つこう。"))
HEARING=("うん、今は聞いてるね。","うん、聞くよ。","そっか。ゆっくり話してね。")
ENDINGS=("続きがあったら聞かせてね。","話せるところだけでいいよ。","無理に言葉にしなくてもいいよ。")


def pick(rng,s):
    return rng.choice(s.split("|"))


def reference(event,intent,first,now):
    """A visible dialogue family with compositional changes of attitude."""
    if intent==HEAR:
        return [l+r for l in HEARING for r in ENDINGS]
    if intent==THANKS:
        return ["こちらこそ、話してくれてありがとう。","またいつでも話してね。","うん、また話そうね。"]
    if intent==TELL:
        follow=("そのときはどんな気持ちだった？","どう感じたか、よかったら聞かせて。","それで、どんな気持ちになった？") if now is None else WORDS[now][2:4]
        return [p+event+t+s for p in ("","そうなんだ。","そっか。")
                for t in ("んだね。","んだ。") for s in follow]
    old,cur=WORDS[first],WORDS[now]
    if intent==REACT:
        return [p+a+q for p in ("","そっか。","そうだったんだ。") for a in cur[2:4]
                for q in (cur[4],"その後はどう？","もう少し聞いてもいい？")]
    if intent==SUPPORT:
        return [p+cur[5] for p in ("","そうだね。","うん。")]
    if first==now:
        shift=[a for a in cur[2:4]]
    else:
        shift=[start+old[0]+"けど、今は"+cur[1]+end
               for start in ("初めは","最初は") for end in ("んだね。","んだよね。")]
    if intent==SHIFT:
        return [s+e for s in shift for e in ("","話してくれてありがとう。","少しずつ気持ちが変わったんだね。")]
    if intent==RECAP:
        return [event+suffix+s for suffix in ("って話だったね。","んだよね。","んだったね。") for s in shift]
    raise ValueError("unknown speech act")


def prompt(rng,event,intent,now):
    if intent==TELL:
        name=pick(rng,OPENING)+event+pick(rng,ENDING)
        if now is not None:
            name+=pick(rng,"。|！|。|、")+pick(rng,MOOD_INPUT[now])
    elif intent in (REACT,SHIFT):
        name=pick(rng,TONE if intent==REACT else SHIFTING)+pick(rng,MOOD_INPUT[now])
    else:
        name=pick(rng,"|||ねえ、|うん、|ところで、|じゃあ、|それと、")+pick(rng,PROMPTS[intent])
    return name+pick(rng,PUNCT)


def held(first,now):
    return (now-first)%len(MOODS)==1


@dataclass(frozen=True)
class Turn:
    intent:int
    first:int|None
    now:int|None
    user:str
    response:str


def conversation(rng,key):
    """One target at a time. Never train a held transition or read test text."""
    event=pick(rng,TIME)+rng.choice(EVENTS)
    first=rng.randrange(len(MOODS))
    now=rng.choice([j for j in range(len(MOODS)) if j!=first and not held(first,j)])
    start=(key=="react" or (key=="tell" and rng.random()<.76)
           or (key!="tell" and rng.random()<.70))
    seq=[]
    def add(act,a,b):
        seq.append(Turn(act,a,b,prompt(rng,event,act,b),rng.choice(reference(event,act,a,b))))
    value=None if start else first
    add(TELL,value,value)
    if key=="tell":
        return event,seq
    if start:
        add(REACT,first,first)
    if key=="react":
        return event,seq
    if key!="hear" and rng.random()<.48:
        add(HEAR,first,first)
    if key=="shift" or rng.random()<.68:
        add(SHIFT,first,now)
    if key!="shift":
        if key in ("recap","thanks") and rng.random()<.38:
            add(SUPPORT,first,seq[-1].now)
        add(ACTS.index(key),first,seq[-1].now)
    return event,seq


def encode(lx,story,slot):
    event,turns=story
    def replace(s):
        i,j=cut(s,event)
        tokens=lx.encode(s[:i])+[slot]+lx.encode(s[j:])
        assert lx.decode(tokens,{slot:event})==s
        return tokens
    def label(z):
        return P.story(slot,z.first,z.now,z.intent)
    hist=[]
    for z in turns[:-1]:
        hist.extend(([],label(z)))
    z=turns[-1]
    intro=z.intent==TELL
    u=replace(z.user) if intro else lx.encode(z.user)
    y=replace(z.response) if intro or z.intent==RECAP else lx.encode(z.response)
    return (talk_prompt(hist+[u],320),label(z)+y+[END]),(z.user,cut(z.user,event) if intro else None)

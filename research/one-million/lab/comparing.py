"""Teachers for user-provided alternative plans, with no fixed best option.

All properties are explicitly asserted by the user in this task. They do
not constitute claims about the real people, objects or actions in examples.
"""
from __future__ import annotations
from dataclasses import dataclass
from . import protocol as P,comparison_code as C
from .joint import END,talk_prompt
from .train_binding import cut


AXES=("cost","time","effort","weather","crowd","prep")
ACTS=("add","choose","revise","review")
ADD,CHOOSE,REVISE,REVIEW=range(4)
assert len(AXES)==C.ATTRIBUTES
NAMES="""水族館 動物園 港のカフェ 森の図書館 丘の美術館 海辺の食堂 近くの公園 いつものお店 小さなパン屋 ハーブ園
バスで移動 船の旅 友達の車 レンタルの自転車 市内のホテル 川の見える旅館 山のテント 祖父の家 自転車のツアー 夜行列車
北口のレストラン 自宅で料理 出前 家族で外食 持ち帰り 手作りのお弁当 惣菜を買う 海の家 パーティー会場 雑貨屋めぐり
部屋でゲーム 街の散歩 春の旅行 商店街の散策 学校の体育館 大きな会場 マンションの集会所 静かな会議室 公園の広場 小さな劇場
川下り 山の散策 庭でバーベキュー 体育館を借りる 写真の教室 英会話の練習 大きな書店 湖のそばで読書 陶芸の体験 釣りに行く
駅前で合流 新幹線 大通りを歩く 自転車で出かける 町のバス ケーブルカー 送迎車 フェリーの往復 山のカフェ 日帰りの温泉
夕方の散歩 古本を探しに行く 古着屋さん 家の近くでお茶 友人の家 宿で夕飯 手作りのケーキ お菓子を注文 前日の移動 当日の移動
手作りの地図 港の駐車場 寄り道して帰る 駅の駐車場 海沿いを歩く 坂道を通る 屋根のある場所 手紙を書いて渡す 一日体験 展覧会に行く""".split()
assert len(set(NAMES))==len(NAMES)==80

PRO=(
    "安い|お金がかからない|費用が少なくて済む|安く済む|節約できる|予算を抑えられる|お金をあまり使わない|値段が安い|出費が少ない|安上がりだ",
    "早く済む|時間がかからない|すぐ終わる|時間を節約できる|短時間で済む|すぐにできる|所要時間が短い|時間を取られない|早い",
    "疲れにくい|楽にできる|体力を使わない|体の負担が小さい|あまり疲れない|体力がなくてもできる|体が楽だ|体力を温存できる|体が疲れない",
    "雨でも平気だ|雨が降っても困らない|天気を気にしなくていい|天気に左右されない|雨の日も大丈夫だ|天候を選ばない|天候に関係なくできる|雨でもできる",
    "混まない|人が少ない|人混みを避けられる|すいてる|あまり混雑しない|静かに過ごせる|混雑を避けられる|人があまりいない|空いている",
    "準備がいらない|予約なしでいい|準備が楽だ|手ぶらで行ける|前もってすることがない|用意が簡単だ|ほとんど準備せずに済む|準備するものが少ない")
CON=(
    "費用がかかる|ちょっと高い|お金がかかる|予算を超える|値段が高い|出費が増える|費用が高い|割高だ|料金が高い",
    "時間がかかる|終わるのが遅い|待ち時間が長い|時間を取られる|長い時間が必要だ|所要時間が長い|時間が結構かかる|かなり時間が必要だ",
    "体力を使う|疲れる|体に負担がかかる|体力が必要だ|ずいぶん疲れる|体力がいる|運動量が多い|体が疲れる",
    "雨だと困る|悪天候に弱い|雨が降ると大変だ|天気に左右される|雨だと無理だ|天気が悪いとできない|雨の日は難しい|天気が心配だ",
    "人が多い|混雑する|すごく混む|人混みが気になる|人が多すぎる|混みやすい|混んでいる|人が多くてにぎやかだ",
    "準備が大変だ|予約がいる|事前の手続きが多い|用意に手間がかかる|準備に手間がかかる|支度が面倒だ|準備する物が多い|予約が必要だ")
PRIORITY=(
    "費用を一番に考えたい|節約したい|安い方がいい|出費を抑えたい|お金を使いたくない|予算が大事だよ|なるべく安く済ませたい|値段を重視したい|お金を節約したい|費用の少なさを優先したい",
    "時間を優先したい|早く済ませたい|所要時間を重視するよ|時間を節約したい|早い方がいい|時間がかからない方にしたい|短時間で済むことが大事|あまり時間をかけたくない",
    "体力を残したい|なるべく疲れたくない|体の楽さを優先したい|疲れにくい方がいい|体に負担をかけたくない|体力を使いたくない|体力の節約が大切だな|体の負担が少ない方を選びたい",
    "雨でもできる方がいい|雨の心配をしたくない|天気を気にしたくない|雨が降ってもいい方を選びたい|天候に左右されたくない|天候を気にしたくない|雨でも大丈夫な方がいい",
    "人混みは苦手だな|人が少ないのを優先したい|空いてる方がいい|混雑を避けたい|混まないことが大事|人の多いところを避けたい|人がいない方が好き|混んでいないのがいい",
    "準備が簡単な方にしたい|支度が楽なことが大事|予約なしがいい|準備をしたくない|準備の少なさを優先したい|手間をかけたくない|用意が楽な方がいい|前もって準備したくない")
FAVOR=("出費を抑えられる","短い時間で済む","体への負担が少ない","天気を気にせずに済む","人混みを避けられる","準備が簡単に済む")
CAVEAT=("費用がかかる","時間がかかる","体力を使う","天気に左右される","混雑しやすい","準備に手間がかかる")
CAUTION=("予算に余裕を持っておこう。","時間に余裕を持っておこう。","無理のないようにしよう。",
         "天気予報は確認しておこう。","人が多いことは覚えておいてね。","事前の準備を忘れないでね。")
PREFACE=("","ねえ、","うーん、","えっとね、","じゃあ、","うん、","それなら、")
FIRST=("候補が二つあって、一つは","迷ってるんだけど、候補は","一つ目は","最初の候補は","候補の一つは",
       "二つの案で迷ってるんだ。まずは","一つの案は","まず考えてるのは","最初に考えてるのは","一つは","候補は","")
MORE=("もう一方は","もう一つは","別の候補は","次の候補は","もう一つの案は","二つ目は","他の案は","それと、","別案は","ほかには","")
QUESTION=("どっちがいいかな？","どれを選ぶ？","おすすめは？","どちらがよさそう？",
          "どれにしよう？","どう思う？","どっちにすればいい？","決めてもらえる？","")
REVISE_Q=("やっぱり","気が変わった。今は","それよりも","考え直して、","条件を変えるよ。今度は",
          "あ、やっぱり","じゃあ今度は","今度は","ごめん、今は","それならさ、")
REVIEW_Q=("さっき勧めた案と注意点を教えて。","どれがよくて、何に注意するんだっけ？","今の案で気をつけることは？",
          "おすすめと理由をもう一度まとめて。","いま選んだのはどっちだっけ？","選んだ案の良いところと悪いところをおさらいしよう。")


@dataclass(frozen=True)
class Offer:
    name:str
    good:int
    bad:int


@dataclass(frozen=True)
class Turn:
    user:str
    offer:Offer
    intent:int
    response:str


def describe(r,offer,first):
    a,b=[r.choice(src[j].split("|")) for src,j in ((PRO,offer.good),(CON,offer.bad))]
    if r.random()<.35:
        a,b=b,a
    name=r.choice(FIRST if first else MORE)+offer.name
    if r.random()<.56:
        name+=r.choice(["だよ。","。","なんだ。","です。","でね、","にしようかな。"])
    else:
        name+=r.choice(["は","、","なら","だと"])
    join=r.choice(["けど","けど、","んだけど、","。でも","。ただ、","。その代わり、","けれど、","けど、"])
    if join=="んだけど、" and a.endswith("だ"):
        a=a[:-1]+"な"
    return name+a+join+b+r.choice(["。","ね。","よ。","","。","んだ。" if not b.endswith("だ") else "よね。"])


def question(r,goal,change=False):
    return (r.choice(REVISE_Q if change else PREFACE)+r.choice(PRIORITY[goal].split("|"))
            +r.choice(["。","！","。","。"])+r.choice(QUESTION))


def answers(offer,act):
    name,positive,negative=offer.name,FAVOR[offer.good],CAVEAT[offer.bad]
    if act==ADD:
        return [name+a+positive+b+negative+c for a in ("なら","だと")
                for b in ("けど、","一方で、") for c in ("んだね。","んだよね。")]
    if act==REVIEW:
        return [a+name+"だよ。"+positive+"けど、"+negative+e
                for a in ("今のおすすめは","さっき勧めたのは") for e in ("点には注意してね。","のが難点だね。")]
    lead=("それなら、","","今の条件なら、") if act==CHOOSE else ("じゃあ、","それなら、","今度は、")
    return [l+name+a+positive+b+c for l in lead for a in ("がよさそうだね。","を勧めるよ。","はどうかな。")
            for b in ("からね。","よ。") for c in (CAUTION[offer.bad],"ただ、"+negative+"ことは覚えておいてね。")]


def offers(r,n,names,held=False,marked=None):
    selected=[]
    while len(selected)<n:
        value=r.choice(names)
        if not any(s in value or value in s for s in selected):
            selected.append(value)
    out=[]
    for name,g in zip(selected,r.sample(range(len(AXES)),n)):
        candidates=[i for i in range(len(AXES)) if i!=g and C.withheld(g,i)==held]
        b=r.choice(candidates)
        use_quotes=marked if marked is not None else r.random()<.5
        if use_quotes:
            name="「"+name+"」"
        out.append(Offer(name,g,b))
    return out


def training(r,kind):
    terms=offers(r,2,NAMES)
    rows=[]
    def append(u,ref,k):
        rows.append(Turn(u,ref,k,r.choice(answers(ref,k))))
    for i,q in enumerate(terms):
        append(describe(r,q,i==0),q,ADD)
        if kind=="add" and (i or r.random()<.50):
            return rows
    r.shuffle(terms)
    chosen,other=terms
    append(question(r,chosen.good),chosen,CHOOSE)
    if kind=="choose":
        return rows
    if kind=="revise" or r.random()<.5:
        chosen=other
        append(question(r,chosen.good,True),chosen,REVISE)
    if kind=="review":
        append(r.choice(REVIEW_Q),chosen,REVIEW)
    assert ACTS[rows[-1].intent]==kind
    return rows


def encode(lx,doc,order,lang):
    book={}
    def encode_name(txt,term,slot):
        a,b=cut(txt,term)
        pieces=lx.encode(txt[:a])+[slot]+lx.encode(txt[b:])
        assert lx.decode(pieces,{slot:term})==txt
        return pieces

    records=[]
    for j,turn in enumerate(doc):
        o=turn.offer
        if turn.intent==ADD:
            assert o.name not in book
            book[o.name]=order[len(book)]
        slot=book[o.name]
        code=P.comparison(lang,slot,o.good,o.bad,turn.intent)
        if j+1<len(doc):
            records.extend(([],code))
    add=turn.intent==ADD
    u=encode_name(turn.user,o.name,slot) if add else lx.encode(turn.user)
    y=encode_name(turn.response,o.name,slot)
    bound=cut(turn.user,o.name) if add and not o.name.startswith("「") else None
    return (talk_prompt(records+[u],320),code+y+[END]),(turn.user,bound)

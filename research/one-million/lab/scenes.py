"""A small Japanese world for *training and evaluation only*.

Every request admits three options and several surface forms. No user
prompt names the gold option in a cold request. Not imported by the chat
runtime. The long turn depends on what was proposed in the preceding turn.
"""
from __future__ import annotations
from dataclasses import dataclass
import re


# Action, motivation and four ordered elements. Brackets delimit checkable
# substrings used in the evaluator, not language-model control tokens.
ITEMS = """
読書|物語にひたれる|気になる【本】を一冊選んでみよう|座りやすい【椅子】を用意してね|最初の【章】だけ読んでみて|気に入った一文に【しおり】を挟んでおこう
塗り絵|色を選ぶだけでも気分が変わる|好きな【絵柄】を一つ選ぼう|【色鉛筆】を三本ぐらい出してね|まずは【広い】ところから塗ってみて|最後に【細かい】ところを仕上げよう
映画鑑賞|自分のペースで楽しめる|観たい【作品】を一つ決めよう|【飲み物】を用意しておいてね|部屋の【明かり】を少し落とそう|観終わったら好きな【場面】を思い出してみて
ダンス|音楽に合わせると気持ちいい|周りの【物】を片づけよう|好きな【曲】を一つかけてみて|手拍子で【リズム】を取ってね|慣れてきたら【ステップ】も加えてみよう
卓球|短い時間でも体を動かせる|近くの【体育館】を調べよう|【ラケット】を借りられるか確認してね|まずはゆっくり【ラリー】を続けてみて|調子が出たら短い【試合】をしてみよう
ストレッチ|道具が少なくて済む|【マット】を広げよう|力を抜いて【深呼吸】してね|無理のない範囲で【肩】を回してみよう|最後は【ゆっくり】休もう
野鳥観察|季節の変化を感じられる|近くの【公園】に行ってみよう|木が見える【ベンチ】を探してね|静かに【鳴き声】を聞いてみて|見かけた鳥の【色】をメモしておこう
スケッチ|景色をじっくり楽しめる|小さな【ノート】を持って出かけよう|描きたい【景色】を決めてね|大まかな【輪郭】を描いてみて|仕上げに【影】を少し足してみよう
ピクニック|外の空気を感じながら休める|簡単な【お弁当】を用意しよう|【敷物】を持って出かけてね|公園で【木陰】を探そう|のんびり食べたら【ごみ】は持ち帰ろうね
ジョギング|自分のペースで走れる|走りやすい【靴】を履こう|短い【コース】を決めてね|最初は【歩く】くらいの速さでいいよ|終わったら【水分】をとろう
サイクリング|遠くまで足を延ばせる|【自転車】の調子を確認しよう|【ヘルメット】をかぶってね|走りやすい【道】を選んで出発しよう|疲れる前に【休憩】を入れようね
バドミントン|友達と一緒に楽しめる|風の弱い【広場】を選ぼう|【ラケット】と羽根を用意してね|軽く【打ち合う】ところから始めよう|慣れたら【距離】を伸ばしてみて
焼きおにぎり|香ばしい匂いが食欲をそそる|温かい【ご飯】を軽く握ろう|【フライパン】で両面を焼いてね|少しだけ【しょうゆ】を塗ろう|表面が【香ばしく】なったらできあがり
きのこ雑炊|ほっとする味になる|食べやすい大きさに【きのこ】を切ろう|鍋に【だし】を入れてきのこを煮てね|【ご飯】を加えて柔らかく煮よう|仕上げに【ねぎ】を散らしてね
カレーライス|好きな具を入れられる|食べやすく【野菜】を切ろう|鍋で【柔らかく】なるまで煮てね|火を止めて【ルー】を溶かしてから少し煮込もう|温かい【ご飯】にかけよう
きつねうどん|甘いお揚げとだしがよく合う|鍋で【つゆ】を温めよう|別の鍋で【うどん】をゆでてね|湯を切って【器】に盛ろう|つゆを注いで【お揚げ】をのせよう
塩ラーメン|あっさりしたスープを楽しめる|【野菜】を細く切ろう|鍋で【スープ】と野菜を温めてね|別の鍋で【麺】をゆでよう|湯を切って【どんぶり】に盛ろう
ナポリタン|昔ながらの味が楽しめる|【玉ねぎ】を細く切ろう|【パスタ】をゆでてね|野菜と【ケチャップ】を炒めよう|ゆでたパスタを【絡めて】仕上げよう
手まりずし|見た目も華やかになる|【酢飯】を作って冷まそう|【ラップ】を広げて具を置いてね|酢飯を一口分のせて【丸く】握ろう|ラップを外して【お皿】に並べてね
冷やし茶漬け|さらっと食べられる|【冷たい】お茶を用意しよう|ご飯を【水】で軽く洗ってね|水を切って【梅干し】をのせよう|お茶をかけて【のり】を散らしてね
冷や汁ご飯|さっぱりした風味が楽しめる|【きゅうり】を薄く切ろう|冷やしただしに【みそ】を溶いてね|【豆腐】ときゅうりを加えよう|盛りつけた【ご飯】にかけよう
ざるそば|のどごしがいい|【つゆ】を冷やしておこう|たっぷりのお湯で【そば】をゆでてね|【冷水】でしっかり締めよう|水を切って【ざる】に盛ろう
そうめん|短い時間で作れる|【薬味】を刻んでおこう|鍋に【お湯】を沸かしてね|【そうめん】をほぐしながらゆでよう|【冷たい水】でもみ洗いして水を切ろう
冷やし中華|いろいろな具を楽しめる|【きゅうり】を細く切ろう|【中華麺】をゆでてね|【氷水】で麺を冷やそう|具を並べて【たれ】をかけよう
ホットココア|甘くてほっとする|カップに【ココア】と砂糖を入れよう|少量の【お湯】で練ってね|温めた【牛乳】を少しずつ注ごう|よく【混ぜて】仕上げよう
ホットミルクティー|ミルクの香りに癒やされる|【紅茶】を濃いめにいれよう|【砂糖】を少し溶かしてね|【牛乳】を温めよう|紅茶に【注いで】よく混ぜよう
はちみつレモン|甘みと酸味がよく合う|カップに【はちみつ】を入れよう|【お湯】を少し注いで溶かしてね|【レモン汁】を加えよう|好みの【濃さ】に調整してね
ほうじ茶|香ばしい香りを楽しめる|【急須】を温めよう|【茶葉】を入れてね|熱い【お湯】を注ごう|香りが立ったら【湯のみ】に注いでね
玄米茶|ほのかな香ばしさを味わえる|【お湯】を沸かそう|急須に【玄米茶】を入れてね|お湯を注いで少し【待って】みよう|【湯のみ】に最後まで注いでね
ブラックコーヒー|豆の香りを楽しめる|【フィルター】をセットしよう|ひいた【豆】を入れてね|少量のお湯で【蒸らして】みよう|残りのお湯を【ゆっくり】注いでね
いちごミルク|果物の甘みを楽しめる|【いちご】を洗ってへたを取ろう|フォークで軽く【つぶして】ね|【砂糖】を少し混ぜよう|冷たい【牛乳】を注ごう
クリームソーダ|見た目も楽しい|背の高い【グラス】を用意しよう|【氷】をたっぷり入れてね|【ソーダ】を静かに注ごう|仕上げに【アイス】をのせよう
マンゴーラッシー|濃厚な味わいになる|【マンゴー】を刻もう|【ヨーグルト】を加えてね|牛乳と【砂糖】を少し入れよう|【なめらか】になるまで混ぜよう
麦茶|すっきりした味わいが楽しめる|【ポット】を用意しよう|水出し用の【パック】を入れてね|【水】を注ごう|冷蔵庫で【冷やして】おこう
無糖アイスティー|紅茶の風味を楽しめる|【紅茶】を濃いめにいれよう|グラスに【氷】を入れてね|紅茶を勢いよく【注いで】みよう|軽く【混ぜて】できあがり
炭酸水|爽快感がある|【グラス】を冷やそう|【氷】を入れてね|炭酸水を静かに【注ごう】|好みで【レモン】を添えてね
""".strip().splitlines()


@dataclass(frozen=True)
class Idea:
    idx: int
    domain: int
    a: int
    b: int
    name: str
    reason: str
    steps: tuple
    checks: tuple


def build():
    assert len(ITEMS)==36
    out=[]
    for i,s in enumerate(ITEMS):
        name,reason,*steps=s.split("|")
        tags=tuple(re.search("【(.+?)】",z).group(1) for z in steps)
        assert len(tags)==4
        out.append(Idea(i,i//12,(i//6)%2,(i//3)%2,name,reason,
                        tuple(z.replace("【","").replace("】","") for z in steps),tags))
    return tuple(out)


IDEAS=build()
NAMES=[u.name for u in IDEAS]


def compatible(d,a,b):
    return [u for u in IDEAS if (u.domain,u.a,u.b)==(d,a,b)]


# The last wording in each row is reserved for a paraphrase stress test.
CONDITION=[
    [
        ["屋内で過ごしたい|室内がいい|雨だから中がいい|外には出たくない|インドアの気分|建物の中で遊びたい",
         "外に出たい|屋外がいい|外の空気を吸いたい|外で過ごしたい|アウトドアがいい|青空の下がいい"],
        ["のんびりしたい|静かに過ごしたい|ゆっくり休みたい|くつろぎたい|激しい運動は避けたい|あまり疲れないのがいい",
         "体を動かしたい|運動したい|アクティブに過ごしたい|じっとしていたくない|少し汗をかきたい|なまった体をほぐしたい"],
    ],[
        ["温かいものがいい|あったかいのがいい|熱々がいい|冷たいものは避けたい|温かい料理がいい|湯気が立つものがいい",
         "冷たいものがいい|冷たいのが食べたい|ひんやりしたのがいい|熱いものは避けたい|冷たい料理がいい|暑いから冷やして食べたい"],
        ["お米が食べたい|ご飯ものがいい|お米がいい|ご飯の気分|麺じゃなくてご飯がいい|白いご飯を使いたい",
         "麺が食べたい|麺類がいい|麺がいい|麺の気分|ご飯じゃなくて麺がいい|つるっとした麺がいい"],
    ],[
        ["温かいのがいい|ホットがいい|あたたかいものがいい|冷たいのは避けたい|温かいものが飲みたい|手が温まるものがいい",
         "冷たいのがいい|冷えたものがいい|アイスがいい|ホットは苦手|冷たいものが飲みたい|喉を冷やしたい"],
        ["甘いのが好き|甘いものがいい|甘みがほしい|甘いのが飲みたい|甘くしてほしい|おやつ代わりになる甘さがいい",
         "甘くないのがいい|無糖がいい|砂糖はなしで|甘いものは避けたい|甘くないものが飲みたい|甘さはいらない"],
    ],
]
OPENINGS=[
    ["休日の過ごし方を相談したいな。","休みの日に何しよう？","今度の休み、何がいいかな？","週末の過ごし方を考えてるんだ。","休日にやることを決めたい。"],
    ["今日のご飯、何にしよう？","お昼のメニューを考えてるんだ。","夕飯を相談したいな。","食事の案がほしいな。","ランチは何がいいかな？"],
    ["飲み物は何にしよう？","何か飲みたいな。","飲み物を選びたいんだけど。","何を飲もうか迷ってるんだ。","飲み物のおすすめを教えて。"],
]
FOLLOW=[
    [["中と外、どっちがいい？","室内と屋外ならどっち？"],["ゆっくりしたい？それとも体を動かしたい？","運動する気分かな？"]],
    [["温かいものと冷たいもの、どっちがいい？","温かい料理がいいかな？"],["お米と麺ならどっちがいい？","ご飯ものにする？それとも麺類？"]],
    [["ホットとアイス、どっちがいい？","温かいものがいい？それとも冷たいもの？"],["甘いのと甘くないのならどっち？","甘いのが好き？無糖のほうがいい？"]],
]
QUESTIONS=["おすすめは？","何がいいかな？","何かいい案ある？","どうしようかな。","教えて。",""]
MORE=["詳しく教えて。","順番に教えてくれる？","それ、どうやって始めればいい？","もう少し詳しく説明して。","準備から順番にお願い。"]
REJECT=["それは昨日もやったよ。ほかの案は？","別の案はある？","それ以外がいいな。","ほかには？","ちょっと違うな。別のにして。"]


def suggest(rng,item):
    before=rng.choice(["それなら、","だったら、","じゃあ、","それなら",""])
    ask=rng.choice(["はどう？","なんてどうかな？","がよさそうだね。","がおすすめだよ。","はどうかな。"])
    reason=rng.choice(["よ。","と思うよ。","からね。"])
    return before+item.name+ask+item.reason+reason


def explain(rng,item):
    p1=rng.choice(["まず、","最初に、","まずは",""])
    p2=rng.choice(["次に、","それから、",""])
    p3=rng.choice(["そのあと、","",""]) if not item.steps[2].startswith(("最初","まず")) else ""
    p4=rng.choice(["最後に、","あとは、",""]) if not item.steps[3].startswith(("最後","あとは","仕上げ","終わったら")) else ""
    return "".join(p+s+"。" for p,s in zip((p1,p2,p3,p4),item.steps))


def scenario(rng,kind="single",split="train",fixed=None):
    """Return the visible history, reply and metadata for independent scoring.
    'pair' holds back the joint use of two *individually seen* expressions.
    """
    d,a,b=fixed or (rng.randrange(3),rng.randrange(2),rng.randrange(2))
    ids=[rng.randrange(5),rng.randrange(5)]
    if ids==[4,4]:
        ids[rng.randrange(2)]=rng.randrange(4)
    if split=="pair":
        ids=[4,4]
    elif split=="unseen":
        ids=[5,5]
    topic=rng.choice(OPENINGS[d])
    facts=[CONDITION[d][j][v].split("|")[ids[j]] for j,v in enumerate((a,b))]
    order=rng.randrange(2)
    if kind=="start":
        return [topic],rng.choice(FOLLOW[d][order]),{}
    if kind in ("single","single_detail") or (kind not in ("multi","half") and rng.random()<.4):
        hist=[topic+facts[order]+"。"+facts[1-order]+"。"+rng.choice(QUESTIONS)]
    else:
        hist=[topic,rng.choice(FOLLOW[d][order]),facts[order]+rng.choice(["。","。",""])]
        if kind=="half":
            return hist,rng.choice(FOLLOW[d][1-order]),{}
        hist.extend([rng.choice(FOLLOW[d][1-order]),facts[1-order]+"。"+rng.choice(QUESTIONS)])
    acceptable=compatible(d,a,b)
    item=rng.choice(acceptable)
    prior=None
    if kind=="reject":
        prior=item
        denial=rng.choice(["別の案はある？","それ以外がいいな。","ほかには？","ちょっと違うな。別のにして。",
                           item.name+"以外がいいな。"])
        hist += [suggest(rng,prior),denial]
        acceptable=[z for z in acceptable if z!=prior]
        item=rng.choice(acceptable)
    elif kind=="change":
        prior=item
        j=rng.randrange(2)
        a,b=(1-a,b) if j==0 else (a,1-b)
        new=CONDITION[d][j][(a,b)[j]].split("|")[rng.randrange(5) if split!="unseen" else 5]
        hist += [suggest(rng,prior),rng.choice(["やっぱり","ごめん、やっぱり","気が変わった。"])+new+"。"]
        acceptable=compatible(d,a,b)
        item=rng.choice(acceptable)
    if kind in ("detail","single_detail"):
        hist+=[suggest(rng,item),rng.choice(MORE)]
        y=explain(rng,item)
    else:
        y=suggest(rng,item)
    meta=dict(d=d,a=a,b=b,ids=ids,ok=[z.idx for z in acceptable],
              item=item.idx,previous=prior.idx if prior else None)
    return hist,y,meta


def scene_training(rng):
    cases=["single"]*3+["multi"]*3+["reject"]*3+["change"]*3+["detail"]*3+["start","half"]
    hist,y,_=scenario(rng,rng.choice(cases))
    return hist,y

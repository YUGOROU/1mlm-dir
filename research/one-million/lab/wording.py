"""Training-only Japanese paraphrase composition. No test vocabulary access."""
from __future__ import annotations
from . import language as L
from . import pairs

# Eight semantic roles in the plan language. The whole expression is drawn
# independently of the introductory and closing particles.
ROLES=(
    "日程|日取り|日にち|予定日|イベントの日|開催日|実施日",
    "集合時間|集合時刻|待ち合わせの時間|待ち合わせ時刻|集まる時間|会う時間|集合の時刻",
    "集合場所|待ち合わせ場所|集合地点|落ち合う場所|会う場所|集まる場所|合流場所",
    "同行者|一緒に行く人|一緒の人|同行する人|行く相手|連れ|相手",
    "持ち物|持っていくもの|用意するもの|持参する物|必要な物|持って行く物|持参品",
    "昼ごはん|お昼|ランチ|昼食|お昼ご飯|お昼のメニュー|昼に食べる物",
    "移動手段|交通手段|行き方|行く方法|使う乗り物|移動方法|移動の方法",
    "飲み物|飲むもの|飲む物|ドリンク|飲料|用意する飲み物|持参する飲み物")
WHERE=(
    "いつ|いつにする|何日|いつの予定|何日にする",
    "何時集合|何時に集合|何時に集まる|何時に会う|何時に行けばいい",
    "どこで集合|どこに集まる|どこで待ち合わせ|どこで会う|どこで合流する",
    "誰と行く|誰が来る|誰と一緒|誰が一緒に行く|誰と一緒に行く",
    "何を持っていく|何を用意する|何が必要|何を持って行く|何を持参する",
    "お昼は何|何を食べる|お昼に何を食べる|何が昼ごはん|何を食べに行く",
    "何で行く|どうやって行く|何に乗る|何で移動する|何に乗って行く",
    "何を飲む|飲み物は何|飲むのは何|何を飲む予定|何を飲むことになってる")
PREDICATES=(
    "{}|{}に開催|{}に実施",
    "{}に集合|{}の集合|{}に待ち合わせ|{}に集まる",
    "{}で集合|{}に集合|{}で待ち合わせ|{}で合流|{}に集まる",
    "{}と行く|{}と一緒|{}と一緒に行く|{}に同行してもらう",
    "{}を持って行く|{}を用意する|{}を持参する|{}を持っていく",
    "お昼に{}を食べる|昼食は{}|ランチに{}を食べる|昼は{}を食べる",
    "{}で行く|{}で移動|{}に乗る|{}で向かう",
    "{}を飲む|飲むものは{}|飲むのは{}")
QWORD=("いつ","何時","どこ","誰","何","何","何","何")
PREFACE="|||えっと、|ねえ、|ところで、|あのね、|そういえば|それと、|あ、|それから|悪いけど、|あの、|今度の|さて、"
BACK="最初|一番最初|当初|初め|はじめ|いちばん初め|もともと|元々|変更する前"
NOUN_PHRASES={
    L.SET:"{v}ね|{v}です|{v}でお願いします|{v}にしようよ|{v}にしたよ|{v}にします|{v}で決定|{v}に決まりました|{v}になった|{v}で確定|{v}に変えた|{v}に変更するね|{v}に決めました|{v}でよろしく|{v}にしてね",
    L.MAY:"{v}もありかな|{v}かもしれません|{v}にするかも|{v}を候補にしようかな|{v}も考え中|{v}になりそうだけど未定|{v}も候補にしたい|たぶん{v}かな|{v}もいい気がする|{v}にするか迷ってる|{v}で迷ってる",
    L.CLEAR:"取り消しておいて|一度キャンセルで|いったんなしにしよう|なしでお願いします|決まってたことは忘れてね|取りやめよう|一度白紙で|保留に戻してね|忘れてください|前の決定を取り消したい|白紙にして|一度取り消すね|未定に戻して|いったんキャンセルね",
    L.CHECK:"{v}にしたよね|{v}で大丈夫だよね|{v}で間違いない|{v}だったよね|{v}じゃなかったかな|{v}のはずだよね|{v}って言ってなかった|{v}でしたっけ|{v}だったか確認して|{v}ということで合ってる|{v}でいいんだっけ|{v}に決めたんだっけ",
    L.OFFER:"{v}ってどう|{v}でどうでしょうか|{v}はどうだろう|{v}にしませんか|{v}とかどう思う|{v}にしてはどうかな|{v}がいいと思うけどどう|{v}に変えない|{v}にするのはあり|{v}でもいいかな|{v}を提案したいけどどうかな",
}
ASK_END="ってなんだっけ|どうだったっけ|覚えてますか|言ってみて|聞いてもいい|どうなった|教えてくれる|もう一度教えて|知りたいな|何にしたっけ|教えてほしい|忘れたから教えて|どうなってました|確認したい|聞かせて|どう決めたか教えて|思い出せる"
Q_END="|だっけ|だったかな|だったっけ|だっけな|で決まったっけ|だったか教えて|か教えてください|だったか覚えてる|に決めてた|か聞いてもいい|だか忘れた"
CLAUSE_END={
    L.SET:"よ|んだ|ってことになった|ことにした|予定だよ|ということに決めた|という予定です|ことになりました",
    L.MAY:"かもしれないな|かもね|のもありかな|か迷ってる|のもいいかもしれない|のも候補だよ",
    L.CHECK:"んだよね|んだったよね|はずだよね|んだっけ|って決めてたっけ|ってことで合ってる",
    L.OFFER:"のはどう|っていうのはどうかな|のはどうだろう|方がいいと思うけどどう|ってどう思う"}
NOUN_END={
    L.SET:"だよ|だね|で決まったよ|にしようね|という予定だよ|にしたよ|で決まりです|に決定",
    L.MAY:"かも|も候補にしてる|もありかな|の予定だけど未定だよ",
    L.CHECK:"だっけ|だよね|のはずだよね|って決めたんだっけ|だったよね",
    L.OFFER:"はどうだろう|でどうかな|ってどう|にしない|でいいと思うけどどう"}
TRIGGERS={
    L.SET:"やっぱり|予定が変わった。|じゃあ|決めたよ。|ようやく決まった。|ごめん、やっぱ",
    L.CHECK:"確認させて。|確か|たしか|あれ、|記憶が正しければ、",
    L.CLEAR:"悪いけど、|予定を立て直そう。|ごめん、|変更したいから",
    L.MAY:"決定じゃないけど、|まだわからないけど|ひょっとすると|もしかしたら、|考え中なんだけど",
    L.OFFER:"提案なんだけど、|それなら|どうかな。|代わりに",
    L.ASK:"忘れちゃった。|ちょっと質問。|念のため聞くけど、|もう一度聞きたいんだけど、",
    L.FIRST:"昔の話だけど、|質問。|忘れちゃった。|聞きたいことがあるんだけど、"}


def draw(r,text):
    return r.choice(text.split("|"))


def compose(r,z,book):
    a,s,i,v=z
    j=i-L.BASE_R
    if s==L.IT:
        topic=r.choice(["それ","その予定","その件","その話","そこ"])
    else:
        topic=L.LEX[s]
    which=draw(r,ROLES[j]) if r.random()<.54 else L.LEX[i]
    val=book.get(v,L.LEX[v])
    pref=draw(r,PREFACE)
    if r.random()<.36:
        pref+=draw(r,TRIGGERS[a])
    pivot=r.choice(["は","の件は","、","のときは","について、","の話だけど、","の方は"])
    link=r.choice(["の","、","の","について、","の","のほうの"])
    part=r.choice(["、","は","を","って","は","については","なんだけど、","はね、"])
    name=topic+link+which
    if a in (L.FIRST,L.ASK):
        old=""
        form=r.randrange(3)
        prefix=""
        if a==L.FIRST:
            old=draw(r,BACK)
            old+="は" if old in ("もともと","元々") else r.choice(["は","に"])
            if r.random()<.4:
                prefix,old=old,""
        if form==0:
            body=prefix+topic+pivot+old+draw(r,WHERE[j])+draw(r,Q_END)
        elif form==1:
            body=prefix+name+r.choice(["、","って","は"])+old+QWORD[j]+draw(r,Q_END)
        else:
            if a==L.FIRST:
                modifier=r.choice(["最初の","もともとの","当初の","変更前の","元の","初めの"])
                body=modifier+name+r.choice(["、","は","のこと、"])+draw(r,ASK_END)
            else:
                body=name+r.choice(["、","は","のこと、"])+draw(r,ASK_END)
    elif a!=L.CLEAR and r.random()<.42:
        predicate=draw(r,PREDICATES[j]).format(val)
        is_noun=not predicate.endswith(("る","く","う")) or predicate==val
        ending=draw(r,(NOUN_END if is_noun else CLAUSE_END)[a])
        body=topic+pivot+predicate+ending
        if r.random()<.13:
            body=predicate+ending+"。"+topic+"の話ね"
    else:
        body=name+part+draw(r,NOUN_PHRASES[a]).format(v=val)
    if a in (L.MAY,L.CLEAR,L.SET):
        suffix=r.choice(["。","。","。","！","","。",""])
    else:
        suffix=r.choice(["？","？","？","?","。","","？"])
    return pref+body+suffix


# Hard negatives share vocabulary, not the plan speech act. Constructed for
# training only; no hand-written evaluation prompts are loaded here.
NEG_TOPIC="{}が好きなんだ|{}のことを話そうよ|{}が楽しみ|{}は得意なほう？|{}がとても楽しかった|{}のあとで疲れちゃった|{}ってどんな感じ？|{}っていいよね|{}は緊張するね|{}に行けなくて残念だった|{}の話をしない？|{}のことがちょっと心配|{}のこと考えてた"
NEG_LITERAL="{}って聞いたことがある|{}って言うと何を思い出す？|{}は好き？|{}が気になるんだ|{}っていいね|{}が苦手なんだ|{}のことを考えていたよ|{}の話をしよう|{}について話したい|{}のこと詳しい？|{}は好きじゃないな"
NEG_WORD="{}についての話があるんだ|{}のこと気にしすぎかな|{}がよくわからないな|{}の話ばかりでちょっと疲れた|{}を考えながら歩いてた|{}で困ってるんだ"


def negative(r):
    item=r.randrange(3)
    value=(r.choice(L.SUBJECTS[:40]),r.choice(r.choice(L.VALUES)[:20]),r.choice(L.PROPS))[item]
    word=draw(r,(NEG_TOPIC,NEG_LITERAL,NEG_WORD)[item])
    return draw(r,PREFACE)+word.format(value)+r.choice(["","。","！"])


def example(lx,draws,style,n,variant):
    seq=pairs.plan(draws,n)
    book=pairs.book_for(seq)
    # Keep the same underlying recording for the original and expanded
    # conditions. Only the input paraphrase changes.
    z="".join(compose(style,row,book) if variant and style.random()<.76 else
              style.choice(pairs.user_forms(row,book)[:-1]) for row in seq)
    return z,lx.encode(z,book),L.Grammar().encode(seq,False)

"""Parallel Japanese and plan text, for TRAINING and MEASUREMENT, never inference."""
from __future__ import annotations

from . import language as L
from . import episodes as E


def book_for(rows):
    return {j:f"「サンプル{j-L.OPEN}」" for *_,j in rows if j>=L.OPEN}


def user_forms(row,book):
    """The last form is held back entirely from the generator of training data."""
    a,s,r,v=row
    subj="その予定" if s==L.IT else book.get(s,L.LEX[s])
    prop=L.LEX[r]
    val=book[v] if v>=L.OPEN else L.LEX[v]
    root=f"{subj}の{prop}"
    alt=f"{subj}、{prop}"
    exact=L.render(row,book)
    question=["いつ","何時","どこ","誰","何","何","何","何"][r-L.BASE_R]
    where=["いつだっけ","何時に集合するんだっけ","どこで集合だっけ","誰と行くんだっけ",
           "何を持って行くんだっけ","お昼は何を食べるんだっけ","何で行くんだっけ",
           "何を飲むんだっけ"][r-L.BASE_R]
    utterance = ("それ" if s==L.IT else subj)+"は"+where+"？"
    natural=[f"{subj}は{val}にしよう。",f"{subj}は{val}に集合ね。",
             f"{subj}は{val}で待ち合わせね。",f"{subj}には{val}と行くよ。",
             f"{subj}には{val}を持って行くね。",f"{subj}のお昼は{val}にしよう。",
             f"{subj}には{val}で行くよ。",f"{subj}では{val}を飲むね。"][r-L.BASE_R]
    tail = {
        L.ASK:[f"{root}、覚えてる？",f"{alt}は{question}？",f"{root}を教えて。",utterance,
               f"{root}は{question}だった？",f"{root}は？",f"{root}が思い出せないんだけど。"],
        L.SET:[f"{root}は{val}で決まり。",f"{root}を{val}に変えよう。",f"やっぱり{alt}は{val}にするね。",
               f"{root}は{val}だよ。",natural,f"{alt}は{val}に決めた。",f"{root}、{val}ってことでお願い。"],
        L.MAY:[f"{root}は{val}かもしれない。",f"{alt}は{val}が候補だよ。",
               f"まだ未定だけど、{root}は{val}かな。",f"{root}は{val}のつもりだけど未定だよ。",
               f"{root}、{val}もありかもね。",f"{alt}は{val}かも。",f"{root}を{val}にするか迷うなあ。"],
        L.CLEAR:[f"{root}は取り消しね。",f"{alt}はまだ決めないことにしたよ。",f"{root}はいったん保留にしよう。",
                 f"{root}はリセットして。",f"{root}の件は取り消して。",f"{root}、いったん忘れて。",f"{root}を決め直したいから前のはなしね。"],
        L.CHECK:[f"{root}は{val}だったっけ？",f"{alt}は{val}でいいんだよね？",
                 f"{root}って{val}だっけ？",f"{root}は{val}で合ってるかな？",f"{alt}は{val}だよね？",
                 f"{root}は{val}だっけ？",f"{root}が{val}だって記憶してるけど合ってた？"],
        L.FIRST:[f"{root}、一番最初は{question}だっけ？",f"最初の{root}を教えて。",
                 f"{alt}はもともと{question}だった？",f"{root}、最初の予定を覚えてる？",
                 f"{root}は最初どうしてたっけ？",f"{root}、当初は{question}？",f"はじめに決めた{root}って{question}だったっけ？"],
        L.OFFER:[f"{root}は{val}にしない？",f"{root}、{val}はどうかな？",f"{alt}を{val}にしてみない？",
                 f"{root}は{val}にする？",f"{root}を{val}にしたいけどどう思う？",f"{alt}は{val}でどう？",
                 f"{root}の案なんだけど{val}はどう思う？"],
    }
    return [exact]+tail[a]


def voice_forms(row,book):
    a,s,r,v=row
    subj=book.get(s,L.LEX[s])
    prop=L.LEX[r]
    val=book[v] if v>=L.OPEN else L.LEX[v]
    root=f"{subj}の{prop}"
    forms={
        L.HEARD:[f"了解、{root}は{val}だね。",f"{root}は{val}で決まりだね。"],
        L.CHANGE:[f"わかった。{root}は{val}に変更だね。",f"{root}、今度は{val}だね。"],
        L.ALREADY:[f"そうだね、{root}は{val}のままだね。",f"{root}は予定どおり{val}だね。"],
        L.MAYACK:[f"{root}は{val}も候補に入れておこう。",f"{root}、{val}もありだね。"],
        L.DROP:[f"了解。{root}は取り消しだね。",f"{root}はいったん保留だね。"],
        L.VALUE:[f"たしか、{root}は{val}だよ。",f"{root}は{val}だったね。"],
        L.WAS:[f"{root}は最初は{val}だったよ。",f"もともと{root}は{val}だったね。"],
        L.YES:[f"そうだよ。{root}は{val}だね。",f"合ってるよ。{root}は{val}だよ。"],
        L.FIX:[f"違うよ。{root}は{val}だよ。",f"いや、{root}は{val}だったよ。"],
        L.BLANKED:[f"{root}は取り消しになったよ。",f"{root}はいったん保留にしたよね。"],
        L.UNKNOWN:[f"{root}はまだ聞いてないな。",f"ごめん、{root}はわからないよ。"],
        L.ACCEPT:[f"いいね、{root}は{val}にしようか。",f"{root}は{val}でどうかな。"],
        L.REMIND:[f"たしか{root}は{val}で決めてたよね。",f"{root}は{val}の予定だったよ。"],
    }
    return [L.render(row,book)]+forms.get(a,[])


def natural_user(rng,rows,book,held=False):
    return "".join(user_forms(z,book)[-1] if held else rng.choice(user_forms(z,book)[:-1]) for z in rows)


def natural_voice(rng,rows,book):
    return "".join(rng.choice(voice_forms(z,book)) for z in rows)


def plan(rng,n,mode="train"):
    # Standalone translation examples; long contexts are trained in the memory network.
    obs=[]
    for _ in range(n):
        act=rng.choice([L.ASK]*5+[L.CHECK]*4+[L.SET]*6+[L.MAY]*2+[L.CLEAR]*2+[L.FIRST]*3+[L.OFFER]*2)
        s,r=rng.choice(E.keys(mode))
        if act in (L.ASK,L.CHECK,L.FIRST,L.OFFER) and n==1 and rng.random()<.20:
            s=L.IT
        v=L.NONE if act in L.NOVALUE else E.value(rng,r,mode)
        obs.append((act,s,r,v))
    return obs


def acts(rng,n):
    out=[]
    for _ in range(n):
        a=rng.choice([L.HEARD,L.CHANGE,L.ALREADY,L.MAYACK,L.DROP,L.VALUE,L.WAS,L.YES,L.FIX,
                      L.BLANKED,L.UNKNOWN,L.ACCEPT,L.REMIND])
        s,r=rng.choice(E.keys("train"))
        v=L.NONE if a in L.NOVALUE else E.value(rng,r,"train")
        out.append((a,s,r,v))
    return out


def plan_pair(rng,n,reverse=False):
    if reverse:
        seq=acts(rng,n)
        book=book_for(seq)
        return natural_voice(rng,seq,book),seq,book
    seq=plan(rng,n)
    book=book_for(seq)
    return natural_user(rng,seq,book),seq,book


# The personal conversation material below was created for this experiment.
# Each answer is sampled from fragments rather than stored in the runtime.
SOCIAL=[
    (["こんにちは","はじめまして","やあ","初めまして"],["こんにちは！","はじめまして。","こんにちは。"],["今日はどんな一日だった？","何の話をしようか？","よろしくね。"]),
    (["おはよう","おはようございます","朝だね","早く目が覚めた"],["おはよう！","おはよう。"],["よく眠れた？","今日は何をする予定？","朝ごはんはもう食べた？"]),
    (["こんばんは","ただいま","今帰った","仕事が終わった"],["お疲れさま。","おかえり。"],["今日はどうだった？","ゆっくり休めそう？","少しのんびりできるといいね。"]),
    (["失敗しちゃった","仕事で失敗した","落ち込んでる","うまくいかなかった","仕事でミスした"],["それはつらかったね。","そっか、落ち込むよね。","それはしんどかったね。"],["話せそうなら聞かせて。","何があったの？","今は少し休めそう？"]),
    (["疲れた","もうくたくた","今日は忙しかった","仕事でへとへと","残業だった"],["お疲れさま。","大変だったね。","よく頑張ったね。"],["今日はゆっくりできそう？","無理しないでね。","少し休もうか。"]),
    (["今日は楽しかった","試験に受かった","やったよ","うまくいった","いいことがあった"],["よかったね！","やったね！","それはうれしいね。"],["どんな感じだった？","もう少し聞かせて。","一緒に喜びたいな。"]),
    (["ありがとう","ありがと","助かったよ","どうもありがとう","話を聞いてくれてありがとう"],["どういたしまして。","こちらこそありがとう。","うん。"],["また話そうね。","いつでも声をかけてね。",""]),
    (["おやすみ","おやすみなさい","そろそろ寝るね","もう寝るね"],["おやすみ。","おやすみなさい。"],["ゆっくり休んでね。","いい夢を。","また明日ね。"]),
    (["またね","じゃあね","さようなら","今日はここまでにするね","また明日"],["またね。","じゃあね。"],["話せてよかったよ。","また話そうね。",""]),
    (["今日は雨だね","雨が降ってきた","外は雨だよ","雨だね"],["雨なんだね。","そうなんだ。"],["今日は家でゆっくりするの？","出かけるなら傘があると安心だね。","何か予定はある？"]),
    (["どうしよう","ちょっと不安","緊張してる","心配なんだ","相談してもいい"],["うん。","そっか。","よかったら聞くよ。"],["何かあった？","何が気になってるの？","ゆっくりでいいよ。"]),
]
def social(rng):
    questions,body,extra=rng.choice(SOCIAL)
    q=rng.choice(["","ねえ、","",""])+rng.choice(questions)+rng.choice(["。","！","",""])
    return [q],rng.choice(body)+rng.choice(extra)

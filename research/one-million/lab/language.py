"""A minimal clause language for talking about shared plans.

A record is always (speaker+act, subject, property, literal). 'none' means
not expressed. Unknowns can be session-local quoted atoms. No execution,
state lookup or access to the conversation in the surface transducer.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import permutations
import re

SPECIALS = ["<pad>","<reply>","<end>","<input>","<history>","<none>","<it>","<blank>"]
PAD, BEG, END, IN, HIST, NONE, IT, BLANK = range(len(SPECIALS))
# A distinction between inviting a thought, making a commitment, and asking.
ACTS = [
    "SET","MAY","CLEAR","ASK","CHECK","FIRST","OFFER","CHAT","GREET",
    "HEARD","MAYACK","DROP","CHANGE","ALREADY","VALUE","YES","FIX","WAS",
    "UNKNOWN","BLANKED","ACCEPT","REMIND","ASKBACK","LIKE","LOOK","HELLO",
    "TOPIC","HOW","EARLY","WORRY","CHEER","JOY","SHARE","THANK","WELCOME",
]
(SET,MAY,CLEAR,ASK,CHECK,FIRST,OFFER,CHAT,GREET,HEARD,MAYACK,DROP,CHANGE,
 ALREADY,VALUE,YES,FIX,WAS,UNKNOWN,BLANKED,ACCEPT,REMIND,ASKBACK,LIKE,LOOK,
 HELLO,TOPIC,HOW,EARLY,WORRY,CHEER,JOY,SHARE,THANK,WELCOME) = range(len(SPECIALS),len(SPECIALS)+len(ACTS))
# Independent identities. Last eight are held out from the training sampler.
SUBJECTS = """花見 映画 読書会 ピクニック 遠足 食事会 散歩 写真撮影 水族館巡り 美術館巡り
お祝い お泊まり会 音楽会 練習 登山 ライブ お買い物 お出かけ バーベキュー キャンプ
紅葉狩り 日帰り旅行 ドライブ 送別会 お見舞い 釣り カフェ巡り 同窓会 忘年会 お茶会
歓迎会 温泉旅行 お祭り 星の観察 お芝居 お正月の集まり 交流会 誕生会 遊園地巡り スケッチ会
観戦 陶芸体験 試食会 お月見 リハーサル 展覧会 お散歩会 工場見学""".split()
PROPS = ["日程","集合時間","集合場所","同行者","持ち物","昼ごはん","移動手段","飲み物"]
# The type of a previously unseen value is never inferred by the transducer.
LITERALS = [
    "月曜日 火曜日 水曜日 木曜日 金曜日 土曜日 日曜日 来週の月曜 来週の火曜 来週の水曜 来週の木曜 来週の金曜 来週の土曜 来週の日曜 明日 あさって 今週末 来週末 次の祝日 今月末 来月の初め 再来週の火曜 再来週の金曜 来月の三日",
    "朝の七時 七時半 八時 八時半 九時 九時半 十時 十時半 十一時 十一時半 お昼 十二時半 午後一時 午後二時 午後三時 午後四時 午後五時 夕方六時 夜七時 夜八時 朝の六時半 十時十五分 午後一時半 午後三時半",
    "駅前 北口 南口 公園の入口 噴水の前 改札前 バス停 図書館の前 東口 西口 駐車場 交番の前 時計台の下 川沿いのカフェ 商店街の入口 駅のホーム 正面玄関 広場 いつもの店 橋のたもと 中央口 太陽通り 藤見坂 青葉駅",
    "母 父 姉 兄 妹 弟 祖父 祖母 友達 同僚 先輩 後輩 いとこ 叔母 叔父 幼なじみ 息子 娘 夫 妻 ユイさん ヒロさん マキさん ナオさん",
    "傘 タオル 地図 カメラ 帽子 水筒 着替え おやつ 財布 充電器 折り畳み傘 上着 日焼け止め 筆記用具 ハンカチ 切符 チケット 敷物 お弁当 雨具 双眼鏡 懐中電灯 予備の電池 救急セット",
    "おにぎり サンドイッチ カレー パスタ そば うどん すし ラーメン ハンバーグ お弁当セット ピザ オムライス グラタン サラダ 定食 パンケーキ お好み焼き 焼きそば おかゆ スープ タコス お茶漬け シチュー ナポリタン",
    "電車 バス 車 自転車 徒歩 タクシー 地下鉄 レンタカー 高速バス 路面電車 シャトルバス 新幹線 モノレール レンタサイクル 送迎バス 急行列車 普通列車 特急列車 乗り合いバス 送迎車 観光バス ケーブルカー フェリー 夜行バス",
    "水 お茶 麦茶 紅茶 コーヒー 牛乳 炭酸水 オレンジジュース りんごジュース レモネード 緑茶 スポーツドリンク 烏龍茶 ミルクティー ココア カフェラテ アイスティー ほうじ茶 ジンジャーエール トマトジュース 白湯 ハーブティー 豆乳 ぶどうジュース",
]
VALUES = [s.split() for s in LITERALS]
assert len(SUBJECTS)==48 and all(len(x)==24 for x in VALUES)
LEX = SPECIALS + ACTS + SUBJECTS + PROPS + sum(VALUES, [])
assert len(LEX)==len(set(LEX)), [s for s in set(LEX) if LEX.count(s)>1]
BASE_S = len(SPECIALS)+len(ACTS)
BASE_R = BASE_S+len(SUBJECTS)
BASE_V = BASE_R+len(PROPS)
OPEN = len(LEX)
# Local literal indices. Surface values may be many characters, e.g. proper names.
LEX += [f"<quote{i}>" for i in range(64)]
VOCAB = len(LEX)
ID = {t:i for i,t in enumerate(LEX)}
S_RANGE = range(BASE_S,BASE_R)
R_RANGE = range(BASE_R,BASE_V)
V_RANGE = range(BASE_V,VOCAB)
USER_ACTS = {SET,MAY,CLEAR,ASK,CHECK,FIRST,OFFER,CHAT,GREET,EARLY,WORRY,JOY,THANK}
REPLY_ACTS = set(range(len(SPECIALS),BASE_S)) - USER_ACTS
NOARG = {GREET,HELLO,THANK,WELCOME}
SUBJONLY = {CHAT,LIKE,LOOK,TOPIC,HOW,WORRY,CHEER,JOY,SHARE}
NOVALUE = {CLEAR,ASK,FIRST,DROP,UNKNOWN,BLANKED,ASKBACK}
CLAUSE = tuple[int,int,int,int]
ORDERS = tuple("".join(p) for p in permutations("ASRV"))


def validate(row, session=None):
    if len(row)!=4:
        raise ValueError("arity")
    a,s,r,v = row
    if a not in USER_ACTS and a not in REPLY_ACTS:
        raise ValueError("act")
    if a in NOARG:
        if (s,r,v)!=(NONE,NONE,NONE):
            raise ValueError("surplus argument")
        return
    if s not in S_RANGE and s!=IT:
        raise ValueError("subject")
    if a in SUBJONLY:
        if (r,v)!=(NONE,NONE):
            raise ValueError("surplus modifier")
        return
    if r not in R_RANGE:
        raise ValueError("property")
    if a in NOVALUE:
        if v!=NONE:
            raise ValueError("surplus value")
    elif v not in V_RANGE:
        raise ValueError("value")
    if v>=OPEN and session is not None and v not in session:
        raise ValueError("unbound quote")


@dataclass(frozen=True)
class Grammar:
    """Independent order for interlocutor and response. 24^2 actions."""
    user: str = "ASRV"
    reply: str = "ASRV"

    def __post_init__(self):
        if self.user not in ORDERS or self.reply not in ORDERS:
            raise ValueError("order")

    @property
    def code(self):
        return f"{self.user}-{self.reply}"

    @staticmethod
    def from_code(code):
        u, a = code.split("-")
        return Grammar(u,a)

    def permutation(self, response):
        return tuple("ASRV".index(k) for k in (self.reply if response else self.user))

    def encode(self, rows, response, validate_rows=True):
        ids = []
        p = self.permutation(response)
        for row in rows:
            if validate_rows:
                validate(row)
            ids.extend(row[i] for i in p)
        return ids+[END]

    def parse(self, ids, response):
        if not ids or ids[-1]!=END or len(ids)%4!=1:
            raise ValueError("end or alignment")
        p = self.permutation(response)
        out = []
        for j in range(0,len(ids)-1,4):
            row = tuple(ids[j+p.index(i)] for i in range(4))
            validate(row)
            out.append(row)
        return out


# The strings below are individual morphemes and argument slots. No access
# to other clauses or to any facts/queries; no checking or fixing here.
TEMPLATES = {
    SET:"{s}の{r}は{v}にしよう。", MAY:"{s}の{r}は{v}がいいかも。",
    CLEAR:"{s}の{r}はいったん白紙に戻すね。", ASK:"{s}の{r}は何だっけ？",
    CHECK:"{s}の{r}って{v}で合ってる？", FIRST:"{s}の{r}、最初は何だった？",
    OFFER:"{s}の{r}、{v}にするのはどう？", CHAT:"{s}が楽しみだね。", GREET:"こんにちは。",
    HEARD:"{s}の{r}は{v}だね。", MAYACK:"{s}の{r}は{v}が候補だね。",
    DROP:"{s}の{r}はまた決めよう。", CHANGE:"じゃあ、{s}の{r}は{v}に変更だね。",
    ALREADY:"うん、{s}の{r}は予定どおり{v}だね。", VALUE:"{s}の{r}は{v}だよ。",
    YES:"うん、{s}の{r}は{v}で合ってるよ。", FIX:"ううん、{s}の{r}は{v}だよ。",
    WAS:"最初に話していた{s}の{r}は{v}だったよ。", UNKNOWN:"{s}の{r}はまだ聞いてないよ。",
    BLANKED:"{s}の{r}はいったん白紙に戻したよ。", ACCEPT:"{s}の{r}、{v}でいいと思うよ。",
    REMIND:"{s}の{r}は{v}で決めてたよ。", ASKBACK:"{s}の{r}はどうする？",
    LIKE:"私も{s}が楽しみだよ。", LOOK:"{s}、待ち遠しいね。", HELLO:"こんにちは！",
    TOPIC:"{s}の話をしない？", HOW:"{s}の準備は進んでる？",
    EARLY:"{s}の{r}は{v}にしておきたいな。", WORRY:"{s}のこと、ちょっと不安なんだ。",
    CHEER:"{s}のことで気になることがあれば、一緒に考えよう。", JOY:"{s}、うまくいったよ！",
    SHARE:"{s}、うまくいってよかったね！", THANK:"ありがとう。", WELCOME:"どういたしまして。",
}
assert set(TEMPLATES)==USER_ACTS | REPLY_ACTS
QUESTIONS = ["いつ","何時","どこ","誰","何","何","何","何"]


def render(row, session=None):
    session = session or {}
    validate(row,session)
    a,s,r,v = row
    f = TEMPLATES[a]
    if a in (ASK,FIRST):
        f = f.replace("何",QUESTIONS[r-BASE_R])
    subject = "その予定" if s==IT else session.get(s,LEX[s])
    return f.format(s=subject,r=LEX[r],v=session[v] if v>=OPEN else LEX[v])


def text(rows, session=None):
    return "".join(render(z,session) for z in rows)

import random
from lab.spoken import Codec,VOC,BASE
from lab.eval_spoken import KANA
from lab.retaining import replace_dialog,PREFIXES
from lab.real_words import eligible,contains


def test_replacement_preserves_position_count():
    chars="".join(dict.fromkeys(KANA+PREFIXES+"紅茶"))
    c=Codec(chars+"".join(chr(0x3400+i) for i in range(VOC-BASE-len(chars))))
    d=[[0,"映画を見るよ"],[1,"いいね。"],[0,"紅茶を飲むよ"],[1,"おいしそうだね"],
       [0,"明日は遠足だよ"],[1,"おやつはあるの"],[0,"飲み物だけだよ"],[1,"紅茶を飲むんだね"]]
    seq,n=replace_dialog(c,d,random.Random(42))
    assert n==2 and len(c.encode_dialog(d))==len(seq)
    changed=c.decode_dialog(seq)
    assert changed[2][1][:2]==changed[7][1][:2] and changed[2][1][0] in PREFIXES
    assert "紅茶" not in "".join(s for _,s in changed)
    assert contains(c.encode(d[2][1]),c.encode("紅茶"))


def test_distant_human_reuse():
    d=[[1,"美術館"],[1,"お休みですね"],[0,"ええ。"],[1,"お天気はどう？"],[0,"美術館は屋内なので平気"]]
    assert (4,0,"美術館") in list(eligible(d))
    d[3][1]="美術館の近くは？"
    assert not list(eligible(d))

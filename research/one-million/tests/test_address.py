import random
import torch
import pytest

from lab.alias_probe import swapped,erased
from lab import joint as J, language as L, protocol as P, binding
from lab.recurrence import Recurrence
from lab.memory import make,Config
from lab.net import counts
from lab.lexedit import construct


def simple():
    return J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])


def test_swapping_predicted_codes_does_not_touch_text_or_dictionary():
    order=tuple(random.Random(2).sample(range(L.OPEN,L.VOCAB),64))
    s=J.Session(order=order)
    for j,name in enumerate(["銀河通り","青い靴"]):
        raw="新しい呼び名は"+name
        tok=binding.splice(simple(),raw,(len("新しい呼び名は"),len(raw)),s.words,order)
        assert tok[-1]==order[j] and s.words[order[j]]==name
        s.transcript.extend([[],P.note(0,j,[tok[-1]])])
    s.transcript.extend([[],P.note(0,P.POSITIVE)])
    x=swapped(s)
    assert x.words==s.words and x.order==s.order
    assert x.transcript[1][3]==s.transcript[3][3]
    assert x.transcript[3][3]==s.transcript[1][3]
    assert x.transcript[5]==s.transcript[5]
    assert erased(x).words==s.words and erased(x).transcript==[]
    assert swapped(J.Session()) is None


def test_minimal_projection_and_persistence(tmp_path):
    m=J.Joint(J.JapaneseLM(),make(Config(size="small")),simple())
    m.records.read.register_buffer("history_delta",torch.zeros(len(L.ACTS),8))
    binding.attach(m.speech)
    J.add_adapters(m.speech)
    m.speech.recurrence=Recurrence(torch.randn(224),"plan")
    freq={k:1 for k in list(L.S_RANGE)[:40]+list(L.V_RANGE)[:110]}
    m.speech.lexical=J.LexicalSharing(construct(freq,"subject"))
    e=m.speech.core.emb.weight
    prev=m.speech.lexical.table(e)
    binding.subjects_only(m.speech.lexical)
    torch.testing.assert_close(prev,m.speech.lexical.table(e),rtol=0,atol=0)
    assert counts(m)["total"]==999907
    m.focus="address"
    m.view="summary"
    m.memo=True
    m.save(tmp_path/"ready.pt")
    n=J.Joint.load(tmp_path/"ready.pt")
    assert n.focus==m.focus and n.view==m.view
    torch.testing.assert_close(n.speech.lexical.table(n.speech.core.emb.weight),prev,rtol=0,atol=0)
    assert counts(m)==counts(n)
    with pytest.raises(ValueError):
        binding.subjects_only(J.LexicalSharing(construct(freq,"one")))

"""An invertible 3-field language. No option names, attribute labels or policy."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import permutations, product

ORDERS=tuple("".join(x) for x in permutations("RGB"))
SIZES=(6,6,2,2,2)
ATTRIBUTES=6
SCHEMES=tuple(product(*(range(n) for n in SIZES)))
# Code with common attribute symbols (the negative meaning is positional)
# and identical orders, chosen before scoring any language.
HAND="GRB.GRB.011"


@dataclass(frozen=True)
class Scheme:
    spec:tuple

    def __post_init__(self):
        if len(self.spec)!=5 or any(not 0<=x<n for x,n in zip(self.spec,SIZES)):
            raise ValueError("unknown language")

    @classmethod
    def parse(cls,name):
        old,new,bits=name.split(".")
        return cls((ORDERS.index(old),ORDERS.index(new),*map(int,bits)))

    @property
    def name(self):
        i,j,*bits=self.spec
        return ".".join((ORDERS[i],ORDERS[j],"".join(map(str,bits))))

    def structure(self,answer,origin):
        i,j,separate,good,bad=self.spec
        offset={"R":0,"G":origin,"B":origin+separate*ATTRIBUTES}
        if answer:
            if not good:
                offset["G"]=origin+2*ATTRIBUTES
            if not bad:
                offset["B"]=origin+3*ATTRIBUTES
        return ORDERS[j if answer else i],offset

    def encode(self,register,good,bad,answer=False,origin=128):
        order,offset=self.structure(answer,origin)
        if not (0<=good<ATTRIBUTES and 0<=bad<ATTRIBUTES):
            raise ValueError("attribute outside code")
        fields=dict(R=register,G=good,B=bad)
        return [fields[c]+offset[c] for c in order]

    def decode(self,ids,answer=False,origin=128):
        order,offset=self.structure(answer,origin)
        role={c:k-offset[c] for c,k in zip(order,ids,strict=True)}
        result=role["R"],role["G"],role["B"]
        if self.encode(*result,answer,origin)!=list(ids):
            raise ValueError("bad comparison code")
        return result


def withheld(g,b):
    return (b-g)%ATTRIBUTES==1

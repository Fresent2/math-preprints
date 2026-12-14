"""Asymmetric classes and certified histograms for the oriented benchmark."""
from __future__ import annotations
import argparse, time
from pathlib import Path
from .database import DB,read_lines,write_lines,save,SELECT
from .colour import group_data
from .homogeneous import pgamma,OrbitRibbon
from .native import histogram


def semi16():
    """PΓL(2,16) acting on the line. The modulus is X^4+X+1."""
    def mul(a,b):
        v=0
        for i in range(4):
            if b>>i&1:v^=a
            a=(a<<1)^(19 if a&8 else 0)
        return v
    return [tuple([i^1 for i in range(16)]+[16]),
            tuple([mul(i,2) for i in range(16)]+[16]),
            tuple([16]+[next(j for j in range(1,16) if mul(i,j)==1)for i in range(1,16)]+[0]),
            tuple([mul(i,i)for i in range(16)]+[16])]


# Each name is a local index into this explicit list, not a library number.
ROOTS={
    'M6':(1,2,3,4,5,6,7,8,9,10,0),
    'M3':(0,2,1,4,5,10,8,6,3,7,9),
    'M0':(0,1,2,4,9,8,10,3,6,7,5),
    'T6':(1,2,4,5,3,7,0,8,6),
    'T2':(0,2,1,4,8,6,7,3,5),
    'T0':(0,1,2,6,7,4,8,5,3),
    'V0':(0,1,2,4,5,16,12,11,9,6,13,14,8,10,15,7,3),
    'V7':(0,2,3,13,5,9,16,14,6,7,15,10,1,8,11,4,12),
    'V10':(1,0,6,11,15,13,14,4,9,2,16,12,3,7,5,10,8),
    'Y0':(0,1,2,4,5,3,8,6,7,16,17,15,11,9,10,12,13,14,23,21,22,24,25,26,19,20,18,27),
    'Y3':(0,2,3,19,14,1,20,22,10,21,27,5,11,9,18,8,17,15,23,24,26,16,4,6,25,12,7,13),
    'E11':(1,2,3,16,24,21,23,0,9,19,8,10,4,12,7,20,18,25,22,15,17,26,5,27,13,6,14,11)
}


def group(code):
    return {'T':lambda:pgamma(2),'V':semi16,'M':lambda:group_data('M11')[0],
            'Y':lambda:pgamma(3),'E':lambda:pgamma(3,True)}[code[0]]()


def make(code):
    return OrbitRibbon(code,group(code),ROOTS[code])


def scan(code,q,rows,lib,check):
    start=time.monotonic()
    for j,row in enumerate(rows):
        name,n,w=row['name'],row['n'],row['word']
        if j%250==0:print(code,j,name,round(time.monotonic()-start,2),flush=True)
        a=histogram(q,n,w,lib)
        b=histogram(q,n,w[::-1],lib)
        if check or name in SELECT:
            if lib:
                assert a==q.histogram(n,w) and b==q.histogram(n,w[::-1])
            if q.q**(n-1)<=600000:
                assert a==q.direct(n,w) and b==q.direct(n,w[::-1])
            m=histogram(q,n,[-u for u in w],lib)
            assert m==b[:1]+b[:0:-1]
        yield [name,a,b]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('codes',nargs='*')
    p.add_argument('--lib')
    p.add_argument('--out',type=Path,default=DB/'oriented')
    p.add_argument('--selected',action='store_true')
    a=p.parse_args()
    pre='selected_' if a.selected else ''
    rows=list(read_lines(DB/(pre+'classical.jsonl')))
    a.out.mkdir(exist_ok=True,parents=True)
    for code in a.codes or ROOTS:
        q=make(code)
        print(code,q.q,q.r,flush=True)
        assert q.generator_check()
        save(a.out/(code+'.json'),q.meta)
        write_lines(a.out/(pre+code+'.jsonl'),scan(code,q,rows,a.lib,a.selected))
        del q


if __name__=='__main__':
    main()

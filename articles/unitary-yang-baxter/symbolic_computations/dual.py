"""Additional audit using mirrored words, new arc numbers and an independent
closure construction on strand ends. Reuses the finite group and native kernel.
A mismatch is a failure, not a licence to identify knots from their values.
"""
import argparse, json, time, hashlib
from collections import Counter
from pathlib import Path
from .database import read_lines,DB,ROOT,save
from .oriented import make
from .native import histogram
from .colour import relations
from .atlas import CODES


def strand_relations(n,w):
    """No oriented Gauss traversal. One fresh index at every underpass."""
    slots=list(range(n))
    parent=list(range(n+len(w)))
    eq=[]
    for z,s in enumerate(reversed(w),n):
        i=abs(s)-1
        assert 0<=i<n-1
        a,b=slots[i:i+2]
        if s>0:
            slots[i:i+2]=z,a
            eq.append((a,b,z))
        else:
            slots[i:i+2]=b,z
            eq.append((b,z,a))
    def find(k):
        while k!=parent[k]:
            k=parent[k]
        return k
    for i,v in enumerate(slots):
        parent[find(i)]=find(v)
    # Number in order of first occurrence at a relation, including untouched
    # components after all crossings.
    labels={}
    def rename(x):
        x=find(x)
        return labels.setdefault(x,len(labels))
    equations=tuple(tuple(rename(k) for k in rel) for rel in eq)
    for i in range(n):
        rename(i)
    return len(labels),equations


def audit_arcs(n,w):
    a,b=strand_relations(n,w)
    c,d=relations(n,w)
    assert a==c and len(b)==len(d)==len(w)
    mapping={}
    for x,y in zip(b,d):
        for u,v in zip(x,y):
            assert mapping.setdefault(u,v)==v
    assert len(set(mapping.values()))==len(mapping)
    return a,b


def dual_words(row):
    w=[-x for x in row['word']]
    return w,w[::-1]


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--lib',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--selected',action='store_true')
    p.add_argument('codes',nargs='*')
    opt=p.parse_args()
    pre='selected_' if opt.selected else ''
    rows=list(read_lines(DB/(pre+'classical.jsonl')))
    stream=[]
    for row in rows:
        w=row['word']
        n=row['n']
        for v in (w,w[::-1]):
            audit_arcs(n,v)
        for v in dual_words(row):
            stream.append((n,v,audit_arcs(n,v)))
    opt.out.mkdir(exist_ok=True,parents=True)
    for code in opt.codes or CODES:
        start=time.monotonic()
        Q=make(code)
        assert Q.generator_check()
        assert json.loads(json.dumps(Q.meta))==json.loads((DB/'oriented'/(code+'.json')).read_text('utf8'))
        h=hashlib.sha256()
        table=list(read_lines(DB/'oriented'/(pre+code+'.jsonl')))
        assert len(table)==len(rows)
        for j,(key,f,g) in enumerate(table):
            assert key==rows[j]['name']
            if j%250==0:print(code,j,key,round(time.monotonic()-start,1),flush=True)
            for ell,target in enumerate((g,f)):
                n,v,pr=stream[2*j+ell]
                value=histogram(Q,n,v,opt.lib,pr)
                assert value==target[:1]+target[:0:-1],(code,key,ell,value,target)
                h.update(json.dumps([key,ell,value],separators=(',',':')).encode()+b'\n')
        cert=dict(code=code,count=2*len(rows),mirror_histograms_sha256=h.hexdigest())
        save(opt.out/(pre+code+'.json'),cert)
        print('checked',cert,flush=True)
        del Q


if __name__=='__main__':
    main()


"""Exact link evaluations. A pair (a,b) always denotes a+b sqrt(2)."""
from __future__ import annotations
import argparse, csv
from functools import lru_cache
from itertools import product
from math import prod
from .colour import quandle, plan, relations
from . import polynomials as pol
from .database import DB, read_lines, write_lines, SELECT, save


def coordinates(n, word):
    """Component labels at input and signed crossings among components."""
    labels=list(range(n))
    for j in reversed(word):
        i=abs(j)-1
        if i<0 or i>=n-1:
            raise ValueError("bad generator")
        labels[i],labels[i+1]=labels[i+1],labels[i]
    index=[-1]*n
    m=0
    for i in range(n):
        if index[i]<0:
            while index[i]<0:
                index[i]=m
                i=labels[i]
            m+=1
    c=index.copy()
    lk=[[0]*m for _ in range(m)]
    for j in reversed(word):
        i=abs(j)-1
        a,b=c[i:i+2]
        if a!=b:
            lk[a][b]+=1 if j>0 else -1
            lk[b][a]+=1 if j>0 else -1
        c[i:i+2]=b,a
    assert c==index and all(k%2==0 for row in lk for k in row)
    return tuple(index),tuple(tuple(k//2 for k in row) for row in lk)


def subbraid(n, word, mask):
    index,_=coordinates(n, word)
    included=[bool((mask>>x)&1) for x in index]
    result=[]
    for j in reversed(word):
        i=abs(j)-1
        if included[i] and included[i+1]:
            result.append((1+sum(included[:i]))*(1 if j>0 else -1))
        included[i],included[i+1]=included[i+1],included[i]
    return sum(included),tuple(result[::-1])


def bell_trace(n, word):
    """Coefficient trace in the path Clifford algebra.

    P_j = X_j Z_{j+1}. Right multiplication in increasing normal order picks
    up (-1) precisely when P_{j+1} is already present. Maintain real integer
    coefficients of i^|mask| P^mask after clearing the sqrt(2)'s.
    """
    states={0:1}
    for j in word:
        bit=1<<(abs(j)-1)
        out=states.copy()
        for mask, c in states.items():
            key=mask^bit
            negative=(j<0)^bool(mask&(bit<<1))^bool(mask&bit)
            out[key]=out.get(key,0)+(-c if negative else c)
        states={m:c for m,c in out.items() if c}
    a=states.get(0,0)
    k,b=divmod(n-len(word),2)
    if k>=0:
        a*=2**k
    else:
        assert a%(2**(-k))==0
        a//=2**(-k)
    return (0,a) if b else (a,0)


def jones_bell(J):
    """sqrt(2)*V at x=-exp(pi i/4), x^2=i; V of unknot is 1."""
    # 2 times the real and imaginary parts, expressed in 1,sqrt(2).
    cos=[(2,0),(0,1),(0,0),(0,-1),(-2,0),(0,-1),(0,0),(0,1)]
    re,im=[0,0],[0,0]
    for (a,b),v in J.items():
        assert b==0
        for k in range(2):
            re[k]+=v*cos[(5*a)%8][k]
            im[k]+=v*cos[(5*a-2)%8][k]
    assert im==[0,0] and re[0]%2==0
    return re[1],re[0]//2


def evaluate_links(n, word, include_m11=True, check=True):
    """Direct component sum for the four enhanced operators.

    W has Bell crossing, P and M use conjugation, S is a trivial quandle.
    All distinct non-W sectors have ordinary flip between them. Monodromy
    of W with each other sector is -1, hence the linking sign.
    """
    index,lk=coordinates(n,word)
    comp=len(lk)
    allmask=(1<<comp)-1
    groups=['PSL']+(['M11'] if include_m11 else [])
    @lru_cache(None)
    def val(mask, block):
        if not mask:
            return (1,0) if block=='B' else 1
        s,w=subbraid(n,word,mask)
        if block=='B':
            v=bell_trace(s,w)
            if check:
                assert v==jones_bell(pol.bracket_jones(s,w))
            return v
        t=quandle(block)
        v=t.count(s,w)
        if check and t.q**(s-1)<=200000:
            assert v==t.direct(s,w)
        return v
    def total(names, singles):
        out=[0,0]
        for assignment in product(range(2+len(names)),repeat=comp):
            masks=[sum((1<<i) for i,v in enumerate(assignment) if v==c)
                   for c in range(2+len(names))]
            lk_sum=sum(lk[i][j] for i in range(comp) if assignment[i]==0
                       for j in range(comp) if assignment[j]!=0)
            weight=((-1 if lk_sum%2 else 1)*singles**masks[1].bit_count()
                    *prod(val(mask,g) for mask,g in zip(masks[2:],names)))
            block=val(masks[0],'B')
            for j in (0,1):
                out[j]+=weight*block[j]
        return tuple(out)
    v={g:val(allmask,g) for g in groups}
    v.update(Bell=val(allmask,'B'),I3=total([],1),I59=total(['PSL'],1),lk=lk)
    if include_m11:
        v.update(I727=total(['M11'],5),I787=total(groups,9))
    return v


def run(records, selected=False):
    for j,row in enumerate(records):
        if selected and row['name'] not in SELECT:
            continue
        n,w=row['n'],row['word']
        num,rel=relations(n,w)
        moves=plan(num,rel)
        seed_count=sum(t[0]=='seed' for t in moves)
        data=evaluate_links(n,w,check=selected)
        if j%100==0 or seed_count>=4:
            print('Traces',j,row['name'],seed_count,flush=True)
        assert data['Bell']==jones_bell(pol.parse(row['J']))
        if row['components']==1:
            assert data['I787']==(data['PSL']+data['M11']+9,data['Bell'][1])
        yield dict(name=row['name'],n=n,word=w,seeds=seed_count,**data)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--selected',action='store_true')
    ap.add_argument('--out',type=str)
    args=ap.parse_args()
    outfile=DB/(args.out or ('selected_values.jsonl' if args.selected else 'values.jsonl'))
    rows=read_lines(DB/('selected_classical.jsonl' if args.selected else 'classical.jsonl'))
    write_lines(outfile,run(rows,args.selected))
    print('Done',sum(1 for _ in read_lines(outfile)))


if __name__=='__main__':
    main()


"""One scalar on all fixed prime representatives, with fresh evaluations.

Each value is [a,b,c,d,e,f,g,h] in the Q-basis
[1,sqrt2,sqrt3,sqrt6,i,i*sqrt2,i*sqrt3,i*sqrt6].
Nothing in the evaluation uses knot names or tabulated polynomials.
"""
from __future__ import annotations
from functools import lru_cache
from itertools import product
import argparse, csv
from .amplify import expanded
from .benchmark import (from_group, permutations_for, generated, inverse, conj, primes)
from .links import subbraid, bell_trace, coordinates
from .twisted import evaluate as gauss
from .database import DB, read_lines, write_lines, save


EXTRA=(
    ('PGL',7,(0,1,4,7,6,2,3,5)),
    ('PSL',17,(0,2,17,11,13,8,14,4,3,12,6,7,1,10,9,16,5,15)),
    ('S',6,(1,0,3,4,5,2)),
    ('PGL',7,(0,2,7,1,3,6,4,5)),
    ('PSL',11,(1,2,4,10,11,8,3,5,6,0,7,9))
)
D=1823
PAD=9
BASIC=9
ONE=(1,0,0,0,0,0,0,0)


@lru_cache(None)
def blocks():
    old=list(expanded().values())
    extra=[]
    for j,(family,p,r) in enumerate(EXTRA):
        gens=permutations_for(family,p)
        G=generated(gens)
        t=from_group(family+str(p)+'x'+str(j),gens,r,G)
        t.meta['inverse_witness']=next(g for g in sorted(G) if conj(g,r)==inverse(r))
        extra.append(t)
    q=[old[j] for j in (0,1,3,4,6,7)]+extra[:3]+[old[2]]+extra[3:]
    assert [x.q for x in q]==[182,210,132,12,42,110,56,144,90,120,48,110]
    m,n=PAD+sum(x.q for x in q[:BASIC]),sum(x.q for x in q[BASIC:])
    assert m+3*n+2==D and all(D%k for k in range(2,43))
    assert ((m*m+8-27*n*n)**2-32*m*m)%D==945
    return q


def mul(u,v):
    t=[0]*8
    for a,x in enumerate(u):
        if x:
            for b,y in enumerate(v):
                if not y:continue
                c=a&b
                t[a^b]+=x*y*(2 if c&1 else 1)*(3 if c&2 else 1)*(-1 if c&4 else 1)
    return tuple(t)


def number(term):
    h,e=term
    assert e>=0
    v=[0]*8
    v[(h%2)*4+(e%2)*2]=(-1 if h>1 else 1)*3**(e//2)
    return tuple(v)


def compute(n,word,check=False):
    B=blocks()
    _,lk=coordinates(n,word)
    k=len(lk)
    d={0:(ONE,ONE,[1]*len(B))}
    for mask in range(1,1<<k):
        m,w=subbraid(n,word,mask)
        b=bell_trace(m,w)+(0,)*6
        g=number(gauss(m,w,[[1]],3)[0])
        colours=[t.count(m,w) for t in B]
        if check:
            for t,v in zip(B,colours):
                if t.q**(m-1)<=600000:
                    assert t.direct(m,w)==v
        d[mask]=(b,g,colours)
    total=[0]*8
    for f in product(range(len(B)+2),repeat=k):
        masks=[0]*(len(B)+2)
        for j,u in enumerate(f):masks[u]|=1<<j
        sign=sum(lk[i][j] for i in range(k) for j in range(k) if not f[i] and f[j])
        coeff=(-1 if sign%2 else 1)*PAD**masks[1].bit_count()
        term=d[masks[0]][0]
        for j,mask in enumerate(masks[2:]):
            if not mask:continue
            coeff*=d[mask][2][j]
            if j>=BASIC:
                term=mul(term,d[mask][1])
        for j,x in enumerate(term):
            total[j]+=coeff*x
    b,g,v=d[(1<<k)-1]
    if k==1:
        assert total==[a+(PAD+sum(v[:BASIC]) if i==0 else 0)+z*sum(v[BASIC:])
                       for i,(a,z) in enumerate(zip(b,g))]
    return dict(I1823=total,Gauss=g,counts=v)


def run(rows,selected):
    for i,r in enumerate(rows):
        if i%250==0:print('1823',i,r['name'],flush=True)
        n,w=r['n'],r['word']
        x=compute(n,w,selected)
        z=compute(n,[-k for k in w])
        y=compute(n,w[::-1])
        assert x==y and x['counts']==z['counts']
        assert z['I1823']==x['I1823'][:4]+[-t for t in x['I1823'][4:]]
        yield dict(name=r['name'],**x,reverse_equal=True,mirror=z['I1823'])


def report(rows,values):
    P=primes(rows)
    assert len(P)==2977
    codes=[(tuple(values[r['name']]['I1823']),r['name']) for r in P]
    codes.sort()
    diffs=[]
    with open(DB/'ordered1823.csv','w',encoding='utf8',newline='') as f:
        out=csv.writer(f)
        out.writerow(['name','1','sqrt2','sqrt3','sqrt6','i','i*sqrt2','i*sqrt3','i*sqrt6',
                      'first_different_index','positive_step'])
        prev=None
        for t,name in codes:
            if prev is not None:
                assert t>prev
                j=next(i for i in range(8) if t[i]!=prev[i])
                h=t[j]-prev[j]
                assert h>0
                diffs.append(h)
            else:j=h=''
            out.writerow([name,*t,j,h])
            prev=t
    # An ablation on the fixed knot sample. Removing a block does not
    # include retuning parameters or a new search for prime dimension.
    def missing(omit):
        unique=set()
        for t,name in codes:
            r=values[name]
            u=list(t)
            if omit==-1:u[1]=0
            elif omit>=0:
                z=ONE if omit<BASIC else r['Gauss']
                u=[x-y*r['counts'][omit] for x,y in zip(t,z)]
            unique.add(tuple(u))
        return len(unique)
    G=blocks()
    info=dict(dimension=D,representatives=len(P),distinct=missing(-2),
              mirror_changed=sum(values[name]['mirror']!=list(t) for t,name in codes),
              reverse_changed=0,without_Bell=missing(-1),without_group=[missing(j) for j in range(len(G))],
              lex_checks=len(diffs),filler=PAD,
              joint_distinct_with_mirrors=len({t for t,name in codes}|
                    {tuple(values[name]['mirror']) for t,name in codes}),
              blocks=[dict(name=t.name,gaussian=j>=BASIC,**t.meta) for j,t in enumerate(G)])
    assert info['distinct']==2977
    save(DB/'comparison1823.json',info)
    print({k:v for k,v in info.items() if k!='blocks'})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selected',action='store_true')
    a=p.parse_args()
    pre='selected_' if a.selected else ''
    rows=list(read_lines(DB/(pre+'classical.jsonl')))
    dst=DB/(pre+'values1823.jsonl')
    write_lines(dst,run(rows,a.selected))
    if not a.selected:
        report(rows,{r['name']:r for r in read_lines(dst)})


if __name__=='__main__':
    main()

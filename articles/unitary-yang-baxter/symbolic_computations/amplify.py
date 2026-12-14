"""A fixed integral combination achieving joint pair separation on the sample.

All data are 0-based permutations with products evaluated right to left.
The multiplicities are part of the operator, chosen on the benchmark.
"""
from __future__ import annotations
from .benchmark import (GROUPS,tables, primes, collisions,render,
                        permutations_for, from_group, conj, inverse, generated)
from .links import coordinates, subbraid, bell_trace
from .database import read_lines,write_lines,save,DB,SELECT
from functools import lru_cache
from itertools import product
import argparse, csv

MORE=(
    ('PSL',5,(0,2,5,4,1,3),1),
    ('S',5,(1,0,3,4,2),2),
    ('PSL',7,(1,2,7,5,6,4,3,0),1),
    ('PSL',11,(1,2,0,7,6,11,10,9,5,3,4,8),2)
)
WEIGHTS=[1,1,1,1]+[t[3] for t in MORE]
FILLER=7


@lru_cache(None)
def expanded():
    groups=tables().copy()
    for family,n,root,mult in MORE:
        key=family+str(n)+'o'+str(len(groups))
        gens=permutations_for(family,n)
        G=generated(gens)
        w=next(g for g in sorted(G) if conj(g,root)==inverse(root))
        g=from_group(key,gens,root,G)
        g.meta['inverse_witness']=w
        groups[key]=g
    assert [g.q for g in groups.values()]==[182,210,120,132,12,20,42,110]
    assert sum(t.q*w for t,w in zip(groups.values(),WEIGHTS))+FILLER+2==967
    assert all(967%i for i in range(2,32))
    return groups


def sublink_values(n,word,check=False):
    """Generate the complete table of component restrictions once."""
    _,lk=coordinates(n,word)
    k=len(lk)
    G=expanded()
    data={}
    for mask in range(1,1<<k):
        m,w=subbraid(n,word,mask)
        b=bell_trace(m,w)
        counts=[q.count(m,w) for q in G.values()]
        if check:
            for v,q in zip(counts,G.values()):
                if q.q**(m-1)<=900000:
                    assert q.direct(m,w)==v
        data[mask]=(b,counts)
    return lk,data


def component_sum(n,word,check=False):
    lk,data=sublink_values(n,word,check)
    k=len(lk)
    copies=[i for i,m in enumerate(WEIGHTS) for _ in range(m)]
    out=[0,0]
    for f in product(range(len(copies)+2),repeat=k):
        masks=[0]*(len(copies)+2)
        for j,v in enumerate(f):
            masks[v]|=1<<j
        a=FILLER**masks[1].bit_count()
        for group,mask in zip(copies,masks[2:]):
            if mask:a*=data[mask][1][group]
        b=data[masks[0]][0] if masks[0] else (1,0)
        if sum(lk[i][j] for i in range(k) for j in range(k) if not f[i] and f[j])%2:
            a=-a
        out[0]+=b[0]*a
        out[1]+=b[1]*a
    return out, data[(1<<k)-1][1]


def run(rows,base,selected):
    for i,r in enumerate(rows):
        name=r['name']
        if i%250==0:print('967',i,name,flush=True)
        n,w=r['n'],r['word']
        x,t=component_sum(n,w,selected)
        rev,u=component_sum(n,w[::-1])
        assert x==rev and t==u
        assert t[:4]==[base[name][k] for k in GROUPS]
        if r['components']==1:
            assert x[0]==FILLER+sum(a*b for a,b in zip(WEIGHTS,t))
            assert x[1]==base[name]['I647'][1]
        yield dict(name=name,counts=t,I967=x,reverse_equal=True)


def summary(rows,enhanced):
    data=primes(rows)
    witnesses={}
    totals={}
    for test in ('A','J','H','K','AJHK'):
        pairs=collisions(data,test)
        separated=0
        for a,b in pairs:
            witnesses.setdefault((a,b),[]).append(test)
            if enhanced[a]['I967']!=enhanced[b]['I967']:
                separated+=1
        totals[test]=dict(pairs=len(pairs),separated=separated)
    with open(DB/'pair_audit967.csv','w',encoding='utf8',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['first','second','equal fields','first value','second value','delta_integer','delta_sqrt2'])
        for (a,b),tests in sorted(witnesses.items()):
            x,y=enhanced[a]['I967'],enhanced[b]['I967']
            assert x!=y
            wr.writerow([a,b,','.join(tests),render(x),render(y),x[0]-y[0],x[1]-y[1]])
    totals.update(dimension=967,distinct_pairs=len(witnesses),
                  distinct_values=len({tuple(enhanced[r['name']]['I967']) for r in data}),
                  filler=FILLER,weights=WEIGHTS,
                  ordered_classes=[dict(name=k,**t.meta) for k,t in expanded().items()])
    save(DB/'comparison967.json',totals)
    print('separation',len(witnesses),totals['distinct_values'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--selected',action='store_true')
    args=ap.parse_args()
    pre='selected_' if args.selected else ''
    rows=list(read_lines(DB/(pre+'classical.jsonl')))
    base={r['name']:r for r in read_lines(DB/(pre+'values647.jsonl'))}
    target=DB/(pre+'values967.jsonl')
    write_lines(target,run(rows,base,args.selected))
    if not args.selected:
        summary(rows,{a['name']:a for a in read_lines(target)})


if __name__=='__main__':
    main()


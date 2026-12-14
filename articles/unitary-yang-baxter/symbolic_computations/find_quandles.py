"""Finite search of symmetric and projective conjugation quandles.

The successful representatives are recorded by generators and a basepoint.
Only permutation groups are used. No classification of permutation groups
or of all quandles is assumed.
"""
from __future__ import annotations
from itertools import combinations
from collections import defaultdict
from functools import lru_cache
from .database import DB,read_lines,write_lines
from .colour import generated, conj, mul, inverse, projective, from_group


def collisions(records, keys='AJHK'):
    classes=defaultdict(list)
    for v in records:
        classes[tuple(str(v[k]) for k in keys)].append(v['name'])
    return [pair for group in classes.values() for pair in combinations(group,2)]


def primes(records):
    return [k for k in records if k['name']==k['source'] and k['name']!='0_1']


def permutations_for(family,n):
    if family=='S':
        return [tuple(list(range(1,n))+[0]),tuple([1,0]+list(range(2,n)))]
    out=[projective(1,1,0,1,n),projective(0,-1,1,0,n)]
    if family=='PGL':
        g=next(i for i in range(2,n) if pow(i,(n-1)//2,n)==n-1)
        out.append(projective(g,0,0,1,n))
    return out


def types(groups,limit=400):
    for family,n in groups:
        gen=permutations_for(family,n)
        G=generated(gen)
        left=set(G)
        ident=tuple(range(len(gen[0])))
        left.discard(ident)
        while left:
            a=min(left)
            C={conj(g,a) for g in G}
            left-=C
            # Inverse classes need not be scanned for this exploratory list.
            left-={inverse(k) for k in C}
            if len(C)<=limit and len(C)>1:
                h,order=a,1
                while h!=ident:
                    h=mul(h,a)
                    order+=1
                yield family+str(n),order,gen,a,G,[a]+sorted(C-{a})


def scan(groups,limit=400):
    data=primes(read_lines(DB/'classical.jsonl'))
    pairs=collisions(data)
    names=sorted(set(a for t in pairs for a in t))
    rows={r['name']:r for r in data}
    for family,order,gens,x,G,C in types(groups,limit):
        t=from_group(family,gens,x,G,C)
        results={k:t.count(rows[k]['n'],rows[k]['word']) for k in names}
        wins=[j for j,(a,b) in enumerate(pairs) if results[a]!=results[b]]
        print(family,order,len(C),len(wins),x,flush=True)
        yield dict(group=family,period=order,root=x,generators=gens,degree=len(C),
                   inverse_in_class=inverse(x) in C,win_indices=wins,counts=results)


if __name__=='__main__':
    choices=[('S',n) for n in range(3,8)]
    choices.extend((g,p) for p in (5,7,11,13,17,19) for g in ('PSL','PGL'))
    write_lines(DB/'search.jsonl',scan(choices))


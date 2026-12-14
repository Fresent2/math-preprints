"""Exact SO(2) frame reduction for ordered conserved triples (2,2,s).
All symmetric traceless tensors are in Cartesian component coordinates.
Only the identity component of the spacetime conformal group is used.
"""
from functools import lru_cache
from itertools import combinations_with_replacement, product
import argparse,json
from pathlib import Path
from verify_currents import insert,update,require

@lru_cache(None)
def stt(rank):
    return tuple(t for t in combinations_with_replacement(range(3),rank) if t.count(2)<2)

@lru_cache(None)
def read(indices):
    a=tuple(sorted(indices))
    if a.count(2)<2:
        return {stt(len(a)).index(a):1}
    out={}
    for j in [0,1]:
        for i,c in read(a[:-2]+(j,j)).items():
            update(out,i,-c)
    return out

def slot(t,i,r):
    return t[:i]+(r,)+t[i+1:]

def generator(W,a,b):
    out={}
    for i,T in W:
        row={}
        for pos,t in enumerate(T):
            for k,u in enumerate(t):
                if u==a or u==b:
                    v=slot(t,k,b if u==a else a)
                    for l,c in read(v).items():
                        update(row,slot(i,pos,l),c if u==a else -c)
        out[i]=row
    return out

def ranks(s):
    spins=(2,2,s)
    triples=list(product(*(range(len(stt(j)))for j in spins)))
    W=[(t,tuple(stt(k)[x] for k,x in zip(spins,t)))for t in triples]
    table={}
    out=[len(W)]
    for row in generator(W,2,1).values():
        insert(table,row)
    out.append(len(table))
    D=[{t:{t:s-5} for t in triples},generator(W,1,0),generator(W,2,0)]
    for n in [0,1]:
        for t in triples:
            if t[n]>=3:continue
            row={}
            for a in range(3):
                for i,c in read((a,t[n])).items():
                    for k,u in D[a][slot(t,n,i)].items():
                        update(row,k,c*u)
            insert(table,row)
    out.append(len(table))
    # The map x -> e_0 + diag(-1,-1,1) x interchanges slots 1,2.
    for t,T in W:
        sign=(-1)**sum(v!=2 for j in T for v in j)
        row={t:1}
        update(row,(t[1],t[0],t[2]),-sign)
        insert(table,row)
    out.append(len(table))
    return out


def collinear(max_n=32):
    from fractions import Fraction as Q
    from math import prod, factorial
    tests=0
    for h in [Q(1,2),Q(3,2)]:
        def norm(k):
            return factorial(k)*prod(h+j for j in range(k))
        def lower(k):
            return k*(h+k-1)
        for n in range(max_n+1):
            v=[Q(1)]
            for i in range(n):
                v.append(-v[-1]*lower(n-i)/lower(i+1))
            require(all(v[n-i]==(-1)**n*v[i] for i in range(n+1)),'interchange')
            require(sum((-1)**i*x for i,x in enumerate(v))!=0,'non-descendant')
            scalar=[c*c*norm(i)*norm(n-i) for i,c in enumerate(v)]
            require(sum((2*i-n)*a for i,a in enumerate(scalar))==0,'dilation compression')
            if n:
                require(sum(v[i+1]*prev[i]*norm(i+1)*norm(n-1-i)
                            for i in range(n))<0,'raising on one factor')
            prev=v
            tests+=1
    return tests

def rotations():
    # In a basis starting with the two idempotents of equal norm, the
    # infinitesimal rotation sends them to x and -x, and x to f-e.
    tests=0
    for n in range(1,13):
        def apply(k,v):
            a=[0]*(n+2)
            a[0],a[1]=-v[k+2],v[k+2]
            a[k+2]=v[0]-v[1]
            return a
        for i in range(n):
            for j in range(i+1,n):
                for l in range(n+2):
                    v=[int(l==a) for a in range(n+2)]
                    L=apply(i,apply(j,v))
                    R=apply(j,apply(i,v))
                    target=[0]*(n+2)
                    target[i+2]=-2*v[j+2]
                    target[j+2]=2*v[i+2]
                    require([a-b for a,b in zip(L,R)]==target,'stabilizer bracket')
                    tests+=1
    return tests

def verify():
    from verify_currents import run
    ordered=run(False)
    result=[ranks(s)for s in (1,2,3)]
    require(result==[[75,62,72,75],[125,106,122,122],[175,152,172,175]],'ranks')
    return dict(precision='exact integers and rational numbers',
                ordered222=ordered,frame22s=result,
                collinear=collinear(),stabilizer_bracket=rotations())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--json',type=Path)
    args=parser.parse_args()
    txt=json.dumps(verify(),indent=2)+'\n'
    if args.json:args.json.write_text(txt,encoding='ascii')
    print(txt,end='')


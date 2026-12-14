"""Exact row-branch jets and a conditional primitive shifted coefficient extractor."""
from functools import lru_cache
from math import comb
from fractions import Fraction as F
import argparse
@lru_cache(None)
def parts(n,cap=None):
    if n==0:return ((),)
    cap=n if cap is None else min(n,cap)
    return tuple((r,)+p for r in range(cap,0,-1) for p in parts(n-r,r))
def kap(p):return sum(r*(r-2*i-1) for i,r in enumerate(p))
def jdiag(p):return sum(p)**2+sum((j-i)**2 for i,r in enumerate(p) for j in range(r))
def positions(w):
    while w:
        b=w&-w;yield b.bit_length()-1;w^=b
def signed_replace(w,a,b,c,d):
    sign=(w>>(a+1)).bit_count();w^=1<<a
    sign+=(w>>(b+1)).bit_count();w^=1<<b
    sign+=(w>>(d+1)).bit_count();w|=1<<d
    sign+=(w>>(c+1)).bit_count();w|=1<<c
    return w,(-1 if sign%2==0 else 1)*(a-b)*(c-d)
def matrix(n):
    ps=parts(n);L=n+2
    ws=[sum(1<<((p[i] if i<len(p) else 0)-i-1+L) for i in range(L)) for p in ps]
    lookup={w:i for i,w in enumerate(ws)};rows=[]
    for i,w in enumerate(ws):
        occ=list(positions(w));lo=next(j for j in range(2*L+1) if not ((w>>j)&1));hi=occ[-1]
        row=[(i,jdiag(ps[i]))] if jdiag(ps[i]) else []
        active=[a for a in occ if a+hi>=2*lo+1]
        for ia,b in enumerate(active):
            for a in active[ia+1:]:
                s=a+b
                for d in range(lo,(s-1)//2+1):
                    c=s-d
                    if ((w>>c)&1) or ((w>>d)&1):continue
                    v,amp=signed_replace(w,a,b,c,d)
                    row.append((lookup[v],amp))
        rows.append(row)
    assert all(len({j for j,a in row})==len(row) for row in rows)
    return ps,rows
def row_jets(n,M,p=0):
    # H=F2+eta J. Row eigenvalue n(n-1) is simple.
    ps,rows=matrix(n);d=len(ps);base=kap(ps[0]);gaps=[base-kap(x) for x in ps]
    assert all(g>0 for g in gaps[1:])
    mod=(lambda a:a%p) if p else (lambda a:a)
    inv=[0]+[pow(g,-1,p) if p else F(1,g) for g in gaps[1:]]
    vectors=[[1]+[0]*(d-1)];energies=[base]
    for m in range(1,M+1):
        w=vectors[-1];y=[mod(sum(a*w[j] for j,a in row)) for row in rows]
        e=y[0];energies.append(e)
        for l in range(1,m):
            v=vectors[m-l];el=energies[l]
            if el:
                for i in range(1,d):y[i]=mod(y[i]-el*v[i])
        vectors.append([0]+[mod(y[i]*inv[i]) for i in range(1,d)])
    vals=[mod(energies[m]*(pow(2*6**m,-1,p) if p else F(1,2*6**m))) for m in range(M+1)]
    if M:vals[1]=mod(vals[1]+(pow(2880,-1,p) if p else F(1,2880)))
    return vals
def differences(seq,d,p=0):
    out=sum((-1)**(d-n)*comb(d,n)*seq[n] for n in range(d+1))
    return out%p if p else out
def run(M,N,p):
    assert N>=M+2
    table=[]
    for n in range(N+1):
        table.append(row_jets(n,M,p));print('n',n,'dim',len(parts(n)),flush=True)
    print('m | primitive extractor | row-polynomial holdout failures')
    for m in range(M+1):
        seq=[r[m] for r in table];d=m+2
        a=differences(seq,d,p)
        bad=[i for i in range(d+1,N+1) if differences(seq,i,p)]
        print(m,a,bad,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--order',type=int,default=10);ap.add_argument('--grade',type=int,default=14);ap.add_argument('--prime',type=int,default=0);a=ap.parse_args();run(a.order,a.grade,a.prime)

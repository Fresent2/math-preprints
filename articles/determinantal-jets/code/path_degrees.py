"""Directional degree theorem on a hyperplane. Integers only, ranks over Q.
Leaves are [vertex, a, b]. Coordinates x_0,...,x_{n-2} are independent,
x_{n-1} is minus their sum. No filtration or algebra from the proof is used.
"""
from math import comb
from pathlib import Path
from random import Random
from itertools import combinations,combinations_with_replacement
from functools import cache
from time import perf_counter
import sys,json
from coefficients import update,eliminate,primitive,digest,check

@cache
def words(n,d):
    if not n:return ((),) if not d else ()
    return tuple((k,)+t for k in range(d+1) for t in words(n-1,d-k))

def rank(rows):
    A={}
    for v in rows:
        B=v.copy()
        while B:
            i=max(B)
            if i not in A:
                A[i]=primitive(B)
                break
            B=eliminate(B,A[i],i)
    return len(A)

def equations(L,ell,d):
    n=len(L);B=words(n-1,d)
    cols=[{} for _ in B]
    for i,j in combinations(range(n),2):
        v,a,b=L[i];w,c,e=L[j]
        k=sum(ell[min(v,w):max(v,w)])+min(a+e,b+c)+1
        if k<=0:return [{s:1}for s in range(len(B))]
        if k>d:continue
        for col,u in zip(cols,B):
            for r in range(k+1):
                l=k-r
                if u[i]<r or l and (j==n-1 or u[j]<l):continue
                y=list(u)
                y[i]-=r
                if l:y[j]-=l
                t=comb(u[i],r)*(-1)**l
                if l:t*=comb(u[j],l)
                update(col,(i,j,tuple(y)),t)
    rows={}
    for j,v in enumerate(cols):
        for i,t in v.items():rows.setdefault(i,{})[j]=t
    return list(rows.values())

def states(L,ell):
    # Enumeration on vertices, including unused vertices.
    low=[];high=[]
    for v in range(len(ell)+1):
        low.append(max(-b-sum(ell[min(v,w):max(v,w)])for w,a,b in L))
        high.append(min(a+sum(ell[min(v,w):max(v,w)])for w,a,b in L))
    def loop(h):
        i=len(h)
        if i==len(low):
            yield h
            return
        for j in range(low[i],high[i]+1):
            if i==0 or abs(h[-1]-j)<=ell[i-1]:yield from loop(h+(j,))
    return loop(())

def bounds(L,ell):
    V=set()
    for h in states(L,ell):
        p=tuple(min(a-h[i],b+h[i]) for i,a,b in L)
        q=tuple(d-abs(x-y)for d,x,y in zip(ell,h,h[1:]))
        V.add(p+q)
    return tuple(sorted(V))

def prod_rows(L,ell,d,bounds):
    n=len(L);W=words(n-1,d)
    I={k:i for i,k in enumerate(W)}
    factors=[(k,)for k in range(n-1)]+[tuple(range(n-1))]
    # Select the side of each edge which does not contain the last variable.
    for i in range(len(ell)):
        factors.append(tuple(j for j in range(n-1)if (L[j][0]<=i)!=(L[-1][0]<=i)))
    @cache
    def expand(P):
        if not any(P):return {(0,)*(n-1):1}
        j=next(i for i,x in enumerate(P)if x)
        A=expand(P[:j]+(P[j]-1,)+P[j+1:])
        B={}
        for v,t in A.items():
            for k in factors[j]:update(B,v[:k]+(v[k]+1,)+v[k+1:],t)
        return B
    def loop(P,r,bs):
        j=len(P)
        if j==len(factors):
            if not r:
                V=expand(P)
                if V:yield {I[k]:x for k,x in V.items()}
            return
        for i in range(r+1 if factors[j] else 1):
            b=tuple(t for t in bs if t[j]>=i)
            if not b:break
            yield from loop(P+(i,),r-i,b)
    return list(loop((),d,bounds))

def test(L,ell,D,allow=False):
    V=bounds(L,ell)
    stats=[]
    for d in range(D+1):
        eq=equations(L,ell,d)
        pts=prod_rows(L,ell,d,V)
        z=len(words(len(L)-1,d));h=z-rank(eq);t=rank(pts)
        piv={}
        for i,A in enumerate(eq):
            for j,x in A.items():piv.setdefault(j,[]).append((i,x))
        for row in pts:
            v={}
            for j,x in row.items():
                for i,y in piv.get(j,()):update(v,i,x*y)
            check(not v,(L,ell,d,'product fails'))
        if not allow:check(h==t,(L,ell,d,h,t))
        stats.append([z,h,t])
    return [L,ell,stats]

def run(quick=False):
    T=perf_counter();out=[]
    neg=test([(0,1,0),(0,1,0)],[],1,True)
    check(neg[2][1]==[1,1,0])
    A=[(0,0),(1,0),(0,1),(1,1),(0,2),(2,0),(-1,3),(3,-1)]
    for n in range(2,4 if quick else 5):
        for a in combinations_with_replacement(A,n):
            if sum((i+j)%2 for i,j in a)>1:continue
            for v in [0,1]:
                L=[(i*v,x,y)for i,(x,y) in enumerate(a)]
                out.append(test(L,[1]*(v*(n-1)),3 if quick else 5))
    rng=Random(11393)
    for t in range(25 if quick else 300):
        n=rng.randint(3,5 if quick else 6)
        ell=[rng.randint(0,2)for _ in range(rng.randint(1,4))]
        L=[]
        for i in range(n):
            u=rng.randint(-2,2)
            r=rng.randint(0,2)
            L.append((rng.randint(0,len(ell)),r+u,r-u+int(i==0 and t%2)))
        out.append(test(L,ell,3 if quick else 5))
    print('paths',len(out),sum(len(x[2])for x in out),round(perf_counter()-T,1))
    return dict(field='Q',columns='leaves,edges,[[ambient,system,products] by degree]',
                two_odd_counterexample=neg,tests=out)

if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'path_degrees.json').write_text(
          json.dumps(A,separators=(',',':'))+'\n',encoding='utf8')

"""Check a one-sided initial-ideal certificate in all mode degrees.

Read only successful S-pairs. A row with one number starts at the
corresponding nonzero original equation. A two-number row starts at
the S-polynomial of those previous rows. Perform deterministic division
over F_2 and verify the asserted leading monomial. Completeness of
the initial ideal does not enter this verification.
"""
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path
from time import perf_counter
import json,hashlib,sys

def require(t,data=None):
    if not t:raise ArithmeticError(data)

def add(A,B):
    return tuple(sorted(A+B,reverse=True))

def divides(a,b):
    return not (Counter(a)-Counter(b))

def quotient(a,b):
    return tuple(sorted((Counter(a)-Counter(b)).elements(),reverse=True))

def initial(L,m,h):
    pos={t:i for i,t in enumerate(L)}
    require(set(pos)==set(product(range(h),range(m),range(m))) and len(L)==len(pos))
    polys=[]
    for k,i,j in product(range(h),range(m),range(m)):
        f=set()
        for a,p in product(range(k+1),range(m)):
            mon=tuple(sorted([pos[a,i,p],pos[k-a,p,j]],reverse=True))
            f^={mon}
        if f:polys.append(f)
    return polys

def check_rows(model):
    L=list(map(tuple,model['variables']))
    F=initial(L,model['m'],model['jet'])
    G=[]
    U=[]
    ops=0
    incidence=[[] for _ in L]
    for r,d in enumerate(model['rows']):
        source=d['source']
        if len(source)==1:
            t,=source
            require(0<=t<len(F),('row index',r))
            p=set(F[t])
        else:
            i,j=source
            require(0<=j<i<r,('parents',r))
            a,b=U[i],U[j]
            u,v=quotient(b,a),quotient(a,b)
            require(add(u,a)==add(v,b),('lcm',r))
            p={add(u,z) for z in G[i]}^{add(v,z) for z in G[j]}
        out=set()
        while p:
            t=min(p)
            # Tuples list variables from largest subscript down.
            # Among monomials of a fixed length, the least tuple
            # is the leading term in graded reverse lexicographic order.
            c=Counter(t)
            idx=r
            for v in c:
                for k,A in incidence[v]:
                    if k>=idx:break
                    if all(c[s]>=e for s,e in A):
                        idx=k
                        break
            if idx==r:
                out.add(t);p.remove(t)
            else:
                q=quotient(t,U[idx])
                require(add(q,U[idx])==t)
                p.symmetric_difference_update(add(q,z) for z in G[idx])
                ops+=1
        require(out and len(out)==d['size'],('polynomial size',r))
        u=min(out)
        require(tuple(reversed(d['lead']))==u,('leading term',r))
        require(len({(len(x),sum(L[i][0] for i in x)) for x in out})==1,('grading',r))
        U.append(u)
        G.append(out)
        incidence[u[0]].append((r,tuple(Counter(u).items())))
    return U,L,ops

def plus(x,y,d,sign):
    v=list(x)+[0]*max(0,len(y)+d-len(x))
    for i,a in enumerate(y):v[i+d]+=a*sign
    while len(v)>1 and v[-1]==0:v.pop()
    return tuple(v)

def numerator(U,L):
    # Separate multiples of a monomial from monomials that avoid it.
    # For a variable y, P(I)=(1-q^w)P(I without y)+q^w P(I:y).
    weight=[a+1 for a,i,j in L]
    @cache
    def mask(t):return sum(1<<i for i in set(t))
    def prune(A):
        B=[]
        for x in sorted(set(A),key=lambda z:(len(z),z)):
            if any((mask(x)&mask(y))==mask(y) and divides(y,x) for y in B):continue
            B.append(x)
        return tuple(B)
    @cache
    def solve(A):
        if not A:return (1,)
        if not A[0]:return (0,)
        count=Counter(i for x in A for i in set(x))
        k,n=max(count.items(),key=lambda u:(u[1],u[0]))
        if n==1:
            p=(1,)
            for x in A:p=plus(p,p,sum(weight[i] for i in x),-1)
            return p
        low=tuple(x for x in A if k not in x)
        col=prune(tuple(x[:x.index(k)]+x[x.index(k)+1:] if k in x else x for x in A))
        u=solve(low)
        return plus(plus(u,u,weight[k],-1),solve(col),weight[k],1)
    P=solve(prune(U))
    f=solve.cache_info().misses
    solve.cache_clear()
    mask.cache_clear()
    return P,f

def run(quick=False):
    raw=Path(__file__).resolve().parents[1]/'data'/'leading.json'
    D=json.loads(raw.read_text(encoding='utf-8'))
    require(D['field']==2)
    res=[]
    for model in D['models']:
        clock=perf_counter()
        U,L,ops=check_rows(model)
        P,f=numerator(U,L)
        G=(1,)
        for a,i,j in L:
            if a%2:G=plus(G,G,a+1,-1)
        require(P==G,('numerator',P,G))
        out=dict(m=model['m'],jet=model['jet'],counts=sorted(Counter(map(len,U)).items()),
                  number_of_leads=len(U),reductions=ops,subproblems=f,numerator=P)
        print(model['m'],model['jet'],len(U),ops,f,round(perf_counter()-clock,3),flush=True)
        res.append(out)
    return dict(input_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),verified=res)

if __name__=='__main__':
    d=run()
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'leading_check.json').write_text(json.dumps(d,indent=1)+'\n',encoding='utf-8')

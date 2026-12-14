"""Exact homogeneous calculations for S(x)S(-x)=0. No power-series truncation.
The monomial key is an ordered tuple of (index,row,column) letters.
All elimination is over Q by primitive integer rows. Python 3.11+.
"""
from itertools import product,permutations,combinations
from functools import cache
from math import gcd
from collections import Counter,defaultdict
from heapq import heappop,heappush
from hashlib import sha256
import json

def check(x,what='check failed'):
    if not x:raise ArithmeticError(what)

def digest(row):
    return sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def update(A,i,n):
    a=A.get(i,0)+n
    if a:A[i]=a
    else:A.pop(i,None)

def total(P):
    r={}
    for A in P:
        for i,x in A.items():update(r,i,x)
    return r

def scaled(A,c):
    if not c:return {}
    return {i:v*c for i,v in A.items()}

def times(P):
    r={():1}
    for A in P:
        z={}
        for i,x in r.items():
            for j,y in A.items():update(z,tuple(sorted(i+j)),x*y)
        r=z
        if not z:break
    return r

def letter(a,i,j):return {((a,i,j),):1}
def theta(m):return total(letter(0,i,i) for i in range(m))

@cache
def eta(m,k):
    n=2*k+1
    return total(scaled(times([letter(n-i,a,b),letter(i,b,a)]),(-1)**i*(n-i))
                 for i in range(n) for a,b in product(range(m),repeat=2))

def minor(R,C,letters=letter):
    L=len(R)
    check(len(C)==L)
    return total(scaled(times(letters(0,i,C[s]) for i,s in zip(R,p)),
                        (-1)**sum(p[i]>p[j] for i,j in combinations(range(L),2)))
                  for p in permutations(range(L)))

def corner(m,lam):
    return times(minor(range(h),range(m-h,m))
       for i in range(1,max(lam,default=0)+1)
       for h in (sum(u>=i for u in lam),))

@cache
def words(m,d,e,w,lower=(0,0,0),tri=False):
    if sum(abs(y) for y in w)>2*d or d*lower[0]>e:return ()
    if not d:return ((),) if e==0 else ()
    A=[]
    for j in range(lower[0],e//d+1):
        for a,b in product(range(m),repeat=2):
            v=(j,a,b)
            if v<lower or (tri and a>b):continue
            z=list(w);z[a]-=1;z[b]+=1
            if d==1 and (j!=e or any(z)):continue
            for s in words(m,d-1,e-j,tuple(z),v,tri):A.append((v,)+s)
    return tuple(A)

def relations(m,d,e,w,tri=False):
    if d<2:return
    for u in range(e+1):
        for a,b in product(range(m),repeat=2):
            z=list(w);z[a]-=1;z[b]+=1
            g={}
            for k in range(m):
                if tri and not a<=k<=b:continue
                for s in range(u+1):
                    ij=tuple(sorted(((u-s,a,k),(s,k,b))))
                    update(g,ij,(-1)**s)
            if not g:continue
            for mon in words(m,d-2,e-u,tuple(z),tri=tri):
                yield {tuple(sorted(x+mon)):n for x,n in g.items()}

def primitive(A):
    if not A:return {}
    k=gcd(*A.values())
    return {i:a//k for i,a in A.items()} if k!=1 else A

def eliminate(B,A,k):
    if k not in B:return B
    u,v=A[k],B[k]
    g=gcd(u,v)
    if u!=g:B=scaled(B,u//g)
    for j,x in A.items():update(B,j,-(v//g)*x)
    return primitive(B)

class Quotient:
    """Use short equations and rarely used unknowns first.
    Store the triangular change of rows, preserving row numbers for verification.
    """
    def __init__(self,m,d,e,w,tri=False,extra=(),log=None):
        self.case=[m,d,e,list(w),tri]
        self.tri=tri
        self.col={u:i for i,u in enumerate(words(m,d,e,w,tri=tri))}
        self.table=[]
        self.pivs=[]
        self.position={}
        self.nnz=0
        self.nc=len(self.col)
        self.nr=0
        self.ops=0
        self.minor=[]
        self.sizes=[]
        self.rank=0
        A=list(relations(m,d,e,w,tri))
        A.extend(extra)
        self.add(A,log)
    def convert(self,p):
        return {self.col[x]:n for x,n in p.items() if not self.tri or all(i<=j for u,i,j in x)}
    def reduce(self,p):
        r=self.convert(p)
        index=self.position
        todo=[]
        visited=set()
        for k in r:
            if k in index:
                heappush(todo,index[k])
                visited.add(k)
        while todo:
            k,A=self.table[heappop(todo)]
            if k not in r:continue
            r=eliminate(r,A,k)
            for j in A:
                if j in index and j not in visited:
                    visited.add(j);heappush(todo,index[j])
        return r
    def add(self,P,log=None):
        R={}
        C=defaultdict(set)
        Q=[]
        nr=self.nr
        old=self.rank
        for i,p in enumerate(P,nr):
            self.nr+=1
            A=self.reduce(p) if old else self.convert(p)
            if not A:continue
            R[i]=A
            for k in A:C[k].add(i)
            heappush(Q,(len(A),i))
        while Q:
            n,i=heappop(Q)
            if i not in R or n!=len(R[i]):continue
            A=R.pop(i)
            k=min(A,key=lambda j:(len(C[j]),abs(A[j]),j))
            for j in A:C[j].remove(i)
            self.position[k]=len(self.table)
            self.table.append((k,A))
            self.pivs.append((i,k,A[k]))
            self.nnz+=len(A)
            self.rank+=1
            if log and self.rank%1000==0:log(self.rank,n,len(C[k]),self.ops)
            for h in sorted(C[k]):
                B=R[h]
                self.ops+=len(A)+len(B)
                before=set(B)
                B=eliminate(B,A,k)
                for j in before-B.keys():C[j].remove(h)
                for j in B.keys()-before:C[j].add(h)
                if B:
                    R[h]=B
                    heappush(Q,(len(B),h))
                else:del R[h]
        self.sizes.append((self.nr-nr,self.rank-old))
        return self.rank-old
    def dim(self):return self.nc-self.rank
    def summary(self):
        return dict(case=self.case,columns=self.nc,rows=self.nr,
                    rank=self.rank,dimension=self.dim(),blocks=self.sizes,
                    rational_pivots_sha256=digest(self.pivs),saved_entries=self.nnz)
    def clear(self):
        words.cache_clear()

if __name__=='__main__':
    import sys,time
    m,d,e=map(int,sys.argv[1:4])
    t=time.perf_counter()
    def log(*x):print(*x,round(time.perf_counter()-t,2),flush=True)
    x=Quotient(m,d,e,(0,)*m,log=log)
    log(x.summary())

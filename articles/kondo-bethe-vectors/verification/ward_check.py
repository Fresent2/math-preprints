"""Finite checks, coefficientwise in H,u. Polynomial arithmetic modulo 1000003.
Current products are built independently of the square factorization.
Run from any directory with numpy and the accompanying scripts.
"""
import numpy as np
from collections import defaultdict, Counter
from functools import cache
from itertools import product,permutations
from math import prod,factorial
from fractions import Fraction as Q
from frequency_check import read_b,read_u,slots
p=1000003

def red(q):
    q=Q(q);return q.numerator*pow(q.denominator,-1,p)%p

@cache
def words(n,q,j=0):
    if n==0:return ((),) if q==0 else ()
    if n<0 or abs(q)>n or n<1+j//3:return ()
    s=(1,-1,0)[j%3]; a=1+j//3
    return words(n,q,j+1)+tuple(((a,s),)+w for w in words(n-a,q-s,j))

@cache
def gram(w):return prod(a**k*factorial(k) for (a,s),k in Counter(w).items())

@cache
def pieces(w):
    c=Counter(w)
    r=[]
    for v in product(*(range(c[x]+1) for x in c)):
        left=tuple(x for x,j in zip(c,v) for _ in range(j))
        act=tuple(x for x,j in zip(c,v) for _ in range(c[x]-j))
        mult=prod(factorial(c[x])//factorial(j)*x[0]**(c[x]-j) for x,j in zip(c,v))
        r.append((left,act,mult))
    return r

@cache
def freq(orders,values):
    if len(orders)!=len(values):return 0
    return sum(prod(pow(i,k,p) for i,k in zip(v,orders)) for v in set(permutations(values)))%p

@cache
def parts(W):
    rows=defaultdict(list)
    for i,w in enumerate(W):
        for l,a,m in pieces(w):rows[l].append((i,a,m))
    return rows

def build(W,V,L):
    raw=defaultdict(list)
    for (i,j,sl),a in L.items():
        ex=tuple(tuple(k for t,k in sl if t==s) for s in (1,-1,0))
        raw[tuple(map(len,ex))].append(((i,j),red(a),ex))
    A=defaultdict(lambda:np.zeros((len(V),len(W)),dtype=np.int64))
    outer=parts(V)
    for l,R in parts(W).items():
        for col,inp,m in R:
            for row,out,_ in outer.get(l,()):
                fs=tuple(tuple(a for a,t in out if t==s)+tuple(-a for a,t in inp if t==-s)
                    for s in (1,-1,0))
                for key,c,ex in raw.get(tuple(map(len,fs)),()):
                    val=prod(freq(o,v) for o,v in zip(ex,fs))
                    if val:A[key][row,col]+=m*c*val%p
    return {k:v%p for k,v in A.items() if np.any(v%p)}

def plus(*d):
    A={}
    for B in d:
        for k,v in B.items():A[k]=(A.get(k,0)+v)%p
    return {k:v for k,v in A.items() if np.any(v)}

def scale(A,c=1,i=0,j=0):return {(a+i,b+j):v*red(c)%p for (a,b),v in A.items()}

def times(A,B):
    return plus(*({(i+a,j+b):(m@n)%p} for (i,j),m in A.items() for (a,b),n in B.items()))

def adj(A,W,V):
    lin=np.array([pow(gram(w),-1,p) for w in W],dtype=np.int64)
    out=np.array([gram(w) for w in V],dtype=np.int64)
    return {k:(v.T*lin[:,None]%p)*out[None,:]%p for k,v in A.items()}

def checkeq(A,B):
    D=plus(A,scale(B,-1))
    assert not D,[(k,np.count_nonzero(v)) for k,v in D.items()]

def d0(L,s):
    M=defaultdict(Q)
    for (i,j,sl),c in L.items():
        for r,t in enumerate(sl):
            if t==(s,0):M[i,j,sl[:r]+sl[r+1:]]+=c
    return M

def linear(A,h):return plus(scale(A,h),scale(A,j=1))
F={(0,0,slots([0],[-1,-1])):1,(1,0,slots([],[-1],[0])):-1}

def current(s,r):
    if s==1:return {(0,0,slots([0])):1}
    if s==0:return {(1,0,slots([],[],[0])):1,(0,0,slots([0],[-1])):-2}
    # f_r = (H-1-k*r)c_r + u(cb)_r - (ccx)_r
    return {(0,0,slots([],[-1])):2*r-1,(0,1,slots([],[-1])):1,
            (2,0,slots([],[-1])):Q(-r,2),
            (1,0,slots([],[-1],[0])):1,(0,0,slots([0],[-1,-1])):-1}

def main(stop):
    count=dim=0
    for n in range(1,stop+1):
        @cache
        def C(q,t,grade):
            return build(words(n,q),words(n-grade,q+t),current(t,grade))
        @cache
        def D(q,t,grade):
            return build(words(n-grade,q-t),words(n,q),current(t,-grade))
        def Ys(q,a,b,r):return times(D(q+a+b,a,r),C(q,b,r))
        @cache
        def down(q):return build(words(n,q),words(n,q-1),F)
        @cache
        def up(q):return adj(down(q+1),words(n,q+1),words(n,q))
        for q in range(-n,n+1):
            W=words(n,q); V=words(n,q-1)
            if not W:continue
            Y3={};Yp={}
            for r in range(1,n+1):
                c=Q(1,2*r)
                Y3=plus(Y3,scale(Ys(q,-1,1,r),c),scale(Ys(q,1,-1,r),-c))
                Yp=plus(Yp,scale(Ys(q,1,0,r),c),scale(Ys(q,0,1,r),-c))
            # The first modes in Y3,Yp cannot remove c0 produced on the right.
            checkeq(scale(Yp,2),up(q))
            K=scale(plus(linear(Y3,2*q+1),scale(times(down(q+1),Yp),-1)),2)
            M={(0,0):np.diag([red(sum(Q(1,a) for a,t in w if t)) for w in W]).astype(np.int64)}
            square=plus(linear(linear(M,2*q-1),2*q+1),
                         scale(linear(times(down(q+1),up(q)),2*q-1),Q(1,2)),
                         scale(linear(times(up(q-1),down(q)),2*q+1),Q(-1,2)))
            checkeq(K,square);checkeq(K,adj(K,W,W))
            for P in (read_b(),read_u()):
                P0=build(W,W,P); P1=build(V,V,P); Px=build(W,V,d0(P,1))
                checkeq(times(P0,K),times(K,P0))
                checkeq(times(P1,down(q)),plus(times(down(q),P0),linear(Px,2*q-1)))
            count+=1;dim+=len(W)
        print('grade',n,'cumulative',count,dim,flush=True)
        for f in (C,D,down,up):f.cache_clear()
    print('PASS direct currents vs charged squares, Ward identities and both commutators, all H,u coefficients mod',p)
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 6)


"""Independent unscaled finite-level affine PBW check of the exact Ward factorization.
Tests entire compressed dispersion matrices, including multiplicity off-diagonals.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent/'previous_reference'))
import wznw_simple_spectrum as aff
from neutral_schur import partitions
from functools import lru_cache
from collections import defaultdict
from certify import mm,inv,null
import numpy as np
from fractions import Fraction as F
P=1000033;aff.P=P;aff.k=47;aff.l=10

def mod(x):x=F(x);return x.numerator*pow(x.denominator,-1,P)%P

class Vir:
    def __init__(self,h,c):self.h=h;self.c=c
    @lru_cache(None)
    def act(self,m,w):
        if m<0 and (not w or -m>=w[0]):return {(-m,)+w:1}
        if not w:return {}
        r,tail=w[0],w[1:];out=defaultdict(int)
        for v,a in self.act(m,tail).items():
            for z,b in self.act(-r,v).items():out[z]+=a*b
        if m==r:out[tail]+=2*r*(self.h+sum(tail))+mod(F(r**3-r,12))*self.c
        elif m+r:
            for z,a in self.act(m-r,tail).items():out[z]+=(m+r)*a
        return {v:a%P for v,a in out.items() if a%P}
    @lru_cache(None)
    def form(self,mu,n,w,t):
        if sum(w)-sum(mu)!=n:return 0
        if not mu:
            if not w:return int(n==0)
            r=w[0];return ((t-1)*r+n)*self.form((),n-r,w[1:],t)%P
        m=mu[0];tail=mu[1:]
        return (sum(a*self.form(tail,n,v,t) for v,a in self.act(m,w).items())+((t-1)*m-n)*self.form(tail,n+m,w,t))%P
    def mats(self,j):
        ps=partitions(j);ids={w:i for i,w in enumerate(ps)};n=len(ps)
        G=np.array([[self.form(a,0,b,0) for b in ps] for a in ps],dtype=np.int64)
        C=np.array([[self.form(a,0,b,4) for b in ps] for a in ps],dtype=np.int64)
        M=mm(inv(G,P),C,P);V=np.zeros((n,n),dtype=np.int64)
        for i,w in enumerate(ps):
            for r in range(1,j+1):
                for v,a in self.act(r,w).items():
                    for z,b in self.act(-r,v).items():V[ids[z],i]=(V[ids[z],i]+2*a*b)%P
        return M,V
    def clear(self):self.act.cache_clear();self.form.cache_clear()

@lru_cache(None)
def basis(n,q):return tuple(w for w in aff.basis(n) if sum(1-t for r,t in w)==q) if n>=0 else ()
@lru_cache(None)
def L(m,n,q):
    src=basis(n,q);dst=basis(n-m,q);ids={w:i for i,w in enumerate(dst)};A=np.zeros((len(dst),len(src)),dtype=np.int64)
    for i,w in enumerate(src):
        for v,a in aff.L(m,w).items():
            if v in ids:A[ids[v],i]=a
    return A
@lru_cache(None)
def dispersion(n,q):
    bs=basis(n,q);ids={w:i for i,w in enumerate(bs)};A=np.zeros((len(bs),len(bs)),dtype=np.int64)
    for i,w in enumerate(bs):
        z={}
        for r in range(1,n+1):
            for a,b,c in [(1,1,F(1,3)),(0,2,F(2,3)),(2,0,F(2,3))]:
                aff.add(z,aff.applyJ((r,a),aff.J((-r,b),w)),mod(c*r*r/F(aff.k+2)))
        for v,a in z.items():
            if v in ids:A[ids[v],i]=a
    return A
@lru_cache(None)
def prim(n,q):
    bs=basis(n,q);ncol=len(bs)
    if not n:return np.eye(ncol,dtype=np.int64)
    A=np.vstack([L(r,n,q) for r in range(1,n+1)])
    return null(A,P) if A.shape[0] else np.eye(ncol,dtype=np.int64)
@lru_cache(None)
def dec(n,q):
    out=[];ranges={};i=0
    for d in range(n+1):
        v=prim(d,q);j=n-d;m=v.shape[1]
        if not m:continue
        cols=[]
        for part in partitions(j):
            W=v.copy();s=d
            # L_-part is a product with descending indices from left to right.
            for r in reversed(part):W=mm(L(-r,s,q),W,P);s+=r
            cols.append(W)
        # Order primary index first, descendant partition second.
        T=np.stack(cols,axis=2).reshape(len(basis(n,q)),m*len(cols))
        out.append(T);ranges[d]=(i,i+T.shape[1]);i+=T.shape[1]
    U=np.hstack(out) if out else np.zeros((0,0),dtype=np.int64)
    assert U.shape==(len(basis(n,q)),len(basis(n,q)))
    return U,inv(U,P),ranges

def run(N=7):
    h0=mod(F(aff.l*(aff.l+1),aff.k+2));c=mod(F(3*aff.k,aff.k+2));a=mod(F(-2,3))* (c+2)*pow((5*c+22)%P,-1,P)%P;b=8*pow((5*c+22)%P,-1,P)%P
    total=0;dims=0
    for n in range(N+1):
        for q in range(-n,n+1):
            U,Z,rg=dec(n,q);D=mm(mm(Z,dispersion(n,q),P),U,P)
            for d,(i,l) in rg.items():
                Up,Zp,rp=dec(d,q);x,y=rp[d];Dp=mm(mm(Zp,dispersion(d,q),P),Up,P)[x:y,x:y]
                h=(h0+d)%P;j=n-d;vir=Vir(h,c);M,V=vir.mats(j);J=len(M);I=np.eye(J,dtype=np.int64)
                R=(a*(h+j)*I+b*((h+j)**2%P*I+V)-(a*h+b*h*h)%P*M)%P
                expected=(np.kron(Dp,M)+np.kron(np.eye(len(Dp),dtype=np.int64),R))%P
                assert np.array_equal(D[i:l,i:l],expected),(n,q,d)
                if j==1:assert np.array_equal(D[i:l,i:l],((1+6*pow(h,-1,P))*Dp+mod(F(2,3))*np.eye(len(Dp),dtype=np.int64))%P)
                total+=1;dims+=l-i;vir.clear()
        print('grade',n,'compressed blocks',total,'cumulative dimensions',dims,flush=True)
    print('PASS full affine compression equals universal Ward formula',flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 7)

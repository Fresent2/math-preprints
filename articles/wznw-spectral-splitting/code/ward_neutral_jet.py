"""Exact small neutral-sector jets from Virasoro Ward identities.
No affine matrix at the total grade n is formed. All matrix entries are finite
field elements; all series are truncated at a mathematically sufficient order.
"""
from fractions import Fraction as F
from functools import lru_cache
from collections import defaultdict,Counter
import numpy as np
import sympy as S
from neutral_schur import partitions,kappa,tau,content,constant
from certify import mm,inv,null
from charged_pairwise import Pairwise
from ward_edge_certificate import word,grade

P=1000033 # prime, sqrt(2) exists
ORDER=6

def mod(x,p=P):
    x=F(x);return x.numerator*pow(x.denominator,-1,p)%p

class Ward:
    def __init__(self,d,gamma,p=P,order=ORDER):
        self.d=d;self.g=F(gamma);self.p=p;self.N=order
        self.z=(0,)*(order+1);self.o=self.const(1)
        # H = u^2 h, C=c, using exact shifted path h=(1-gamma^2*u^4)/(4*u^2*(1+2*gamma^2*u^2))+d.
        g=self.const(gamma*gamma);D=self.add(self.o,self.shift(self.scale(g,2),2))
        den=self.inv(D)
        self.H=self.add(self.scale(self.mul(self.add(self.o,self.shift(self.scale(g,-1),4)),den),F(1,4)),self.shift(self.const(d),2))
        self.C=self.scale(den,3)
        self.B=self.scale(self.inv(self.add(self.scale(self.C,5),self.const(22))),8)
        self.A=self.mul(self.scale(self.add(self.C,self.const(2)),F(-2,3)),self.scale(self.B,F(1,8)))
    def const(self,x):return (mod(x,self.p),)+(0,)*self.N
    def add(self,a,b):return tuple((x+y)%self.p for x,y in zip(a,b))
    def scale(self,a,x):x=mod(x,self.p);return tuple(y*x%self.p for y in a)
    def shift(self,a,k):return (0,)*k+a[:self.N+1-k] if k<=self.N else self.z
    def mul(self,a,b):return tuple(sum(a[j]*b[i-j] for j in range(i+1))%self.p for i in range(self.N+1))
    def inv(self,a):
        x=[pow(a[0],-1,self.p)]
        for i in range(1,self.N+1):x.append(-x[0]*sum(a[j]*x[i-j] for j in range(1,i+1))%self.p)
        return tuple(x)
    def put(self,out,w,a):
        if any(a):out[w]=self.add(out.get(w,self.z),a)
    def merge(self,out,src,fac):
        for w,a in src.items():self.put(out,w,self.mul(a,fac))
    @lru_cache(None)
    def act(self,m,w):
        # scaled A_m=u L_m; w is descending tuple of creation frequencies.
        if m<0 and (not w or -m>=w[0]):return {(-m,)+w:self.o}
        if not w:return {}
        r,tail=w[0],w[1:];out={}
        for v,a in self.act(m,tail).items():self.merge(out,self.act(-r,v),a)
        if m==r:
            a=self.add(self.scale(self.add(self.H,self.shift(self.const(sum(tail)),2)),2*r),self.shift(self.scale(self.C,F(r**3-r,12)),2))
            self.put(out,tail,a)
        elif m+r:
            self.merge(out,self.act(m-r,tail),self.shift(self.const(m+r),1))
        return {v:a for v,a in out.items() if any(a)}
    @lru_cache(None)
    def form(self,mu,n,w,weight):
        # <h| reverse(A_-mu)^* v_n A_-w |h>, normalized <h|v_0|h>=1.
        # Only grade-conserving matrix elements can be nonzero.
        if sum(w)-sum(mu)!=n:return self.z
        if not mu:
            if not w:return self.o if n==0 else self.z
            r=w[0]
            return self.shift(self.scale(self.form((),n-r,w[1:],weight),(weight-1)*r+n),1)
        m=mu[0];tail=mu[1:];a=self.z
        for v,x in self.act(m,w).items():a=self.add(a,self.mul(x,self.form(tail,n,v,weight)))
        a=self.add(a,self.shift(self.scale(self.form(tail,n+m,w,weight),(weight-1)*m-n),1))
        return a
    def arrays(self,j):
        ps=partitions(j);d=len(ps);I=np.eye(d,dtype=np.int64)
        G=[np.zeros((d,d),dtype=np.int64) for _ in range(self.N+1)]
        C=[a.copy() for a in G];W=[a.copy() for a in G];ids={w:i for i,w in enumerate(ps)}
        for k,w in enumerate(ps):
            for l,mu in enumerate(ps):
                for r,x in enumerate(self.form(mu,0,w,0)):G[r][l,k]=x
                for r,x in enumerate(self.form(mu,0,w,4)):C[r][l,k]=x
            for r in range(1,j+1):
                for v,a in self.act(r,w).items():
                    for z,b in self.act(-r,v).items():
                        for s,x in enumerate(self.scale(self.mul(a,b),2)):W[s][ids[z],k]=(W[s][ids[z],k]+x)%self.p
        M=[];G0=inv(G[0],self.p)
        for r in range(self.N+1):
            X=C[r].copy()
            for s in range(1,r+1):X=(X-mm(G[s],M[r-s],self.p))%self.p
            M.append(mm(G0,X,self.p))
        assert np.array_equal(M[0],I) and not M[1].any()
        assert np.array_equal(M[2],24*j*I%self.p),(j,M[2])
        assert np.array_equal(W[0],j*I%self.p)
        return M,W
    def matrix_jet(self,j,delta,e):
        M,W=self.arrays(j);p=self.p;D=len(M[0]);I=np.eye(D,dtype=np.int64)
        # u^2 A_j=(1+B)W + [u^2(A*j+B*j^2+x)+2B*H*j]I
        #       +(u^2*x-A*H-B*H^2/u^2)(M-I).
        x=self.add(self.const(delta),self.shift(self.const(e),2))
        scal=self.add(self.shift(self.add(self.add(self.scale(self.A,j),self.scale(self.B,j*j)),x),2),self.scale(self.mul(self.B,self.H),2*j))
        fac=self.add(self.shift(x,2),self.scale(self.mul(self.A,self.H),-1));pole=self.scale(self.mul(self.B,self.mul(self.H,self.H)),-1)
        M[0]=(M[0]-I)%p
        T=[]
        for i in range(5):
            R=W[i].copy()+scal[i]*I
            for s in range(i+1):R=(R+self.B[s]*W[i-s]+fac[s]*M[i-s])%p
            for s in range(i+3):R=(R+pole[s]*M[i+2-s])%p
            T.append(R%p)
        assert np.array_equal(T[0],j*I%p)
        return T
    def clear(self):self.act.cache_clear();self.form.cache_clear()

def sub(M,V,L,p=P):return mm(mm(L,M,p),V,p)

def eigenspaces(A,vals,p=P):
    d=len(A);I=np.eye(d,dtype=np.int64);V=[];dims=[]
    for x,m in sorted(Counter(vals).items()):
        N=null((A-x*I)%p,p);assert N.shape[1]==m,(x,m,N.shape)
        V.append(N);dims.append((x,m))
    V=np.hstack(V);L=inv(V,p);out={};i=0
    for x,m in dims:out[x]=(V[:,i:i+m],L[i:i+m,:]);i+=m
    return out

def reduce_inverse(blocks,x,p=P):
    V,L=blocks[x];R=np.zeros((V.shape[0],V.shape[0]),dtype=np.int64)
    for y,(W,K) in blocks.items():
        if x!=y:R=(R+pow((x-y)%p,-1,p)*mm(W,K,p))%p
    return R

def zeta(d,j,g,delta,e,part,p=P):
    W=Ward(d,g,p);T=W.matrix_jet(j,delta,e);W.clear()
    B0,B1,B2,B3=T[1:];s2=int(S.sqrt_mod(2,p));assert s2*s2%p==2
    c1=mod(F(3,2),p)*s2%p;mu1=mod(F(3,4),p)*s2%p
    ps=partitions(j);K=kappa(part);Tt=tau(part);b0=c1*K%p
    blocks=eigenspaces(B0,[c1*kappa(z)%p for z in ps],p);V,L=blocks[b0];G=reduce_inverse(blocks,b0,p)
    lab=[z for z in ps if kappa(z)==K]
    cval=lambda z:mod(delta+(4*d-2*g*g)*j+F(j*j,2)+F(j,6)+F(9,2)*tau(z),p)
    B1eff=sub(B1,V,L,p);bl=eigenspaces(B1eff,[cval(z) for z in lab],p);val=cval(part)
    R,K1=bl[val];assert R.shape[1]==1,('requires isolated tau',part,lab)
    G1=reduce_inverse(bl,val,p)
    # B0 resonance, through order u^3; denominator depends on first eigenvalue correction val.
    B1G=mm(B1,G,p);GB1=mm(G,B1,p)
    C2=sub((B2+mm(B1G,B1,p))%p,V,L,p)
    C3=sub((B3+mm(mm(B2,G,p),B1,p)+mm(B1G,B2,p)+mm(mm(B1G,(B1-val*np.eye(len(B1),dtype=np.int64))%p,p),GB1,p))%p,V,L,p)
    # Earlier order-u neutral coefficient, cross-check against closed content formula.
    co=content(part);mu=F(5,8)*sum(c**3 for c in co)+F(6*j+1,8)*sum(co)
    exp=(c1*mod((2*d-g*g-F(1,6))*kappa(part),p)+mu1*mod(mu,p))%p
    actual=int(sub(C2,R,K1,p)[0,0]);assert actual==exp,(part,actual,exp)
    return int(sub((C3+mm(mm(C2,G1,p),C2,p))%p,R,K1,p)[0,0])

def mixed(d,j,g,a,pa,b,pb,sign,p=P):
    from shifted_second_order import moments
    calc=Pairwise(g);out=[]
    for R,part in ((a,pa),(b,pb)):
        w=word(R,d,sign);C,S_=moments(w);delta=F(2,3)*(C+g*S_);e=calc.value(w)
        out.append(zeta(d,j,g,delta,e,part,p))
    return (out[0]-out[1])%p

# M_j = I + 24 j u^2 I + O(u^3) by the normalized Ward lemma.
# Consequently changing the primary value from zero to delta+e*u^2
# shifts the neutral u^2 coefficient by e+24*j*delta.
@lru_cache(None)
def universal_zeta(d,j,g,part,p=P):
    return zeta(d,j,g,F(0),F(0),part,p)

@lru_cache(None)
def _pairwise(g):return Pairwise(g)

def universal_mixed(d,j,a,pa,b,pb,sign,g=F(1,2),p=P):
    from shifted_second_order import moments
    calc=_pairwise(g);vals=[]
    for R,part in ((a,pa),(b,pb)):
        w=word(R,d,sign);C,S_=moments(w);delta=F(2,3)*(C+g*S_);e=calc.value(w)
        vals.append((universal_zeta(d,j,g,part,p)+mod(e+24*j*delta,p))%p)
    return (vals[0]-vals[1])%p

if __name__=='__main__':
    g=F(1,2);p=P;assert S.isprime(p)
    for j in range(1,5):
        for part in partitions(j):print('j',j,'partition',part,'order-u^2 coefficient mod',p,zeta(0,j,g,F(0),F(0),part,p),flush=True)
    a=((1,2),(1,2),(2,0),(2,2));b=((4,0),(4,2))
    for sign in (1,-1):
        v=mixed(8,8,g,a,(4,2,1,1),b,(3,3,2),sign,p)
        print('defect 16 grade 16 sign',sign,'difference mod',p,v,flush=True);assert v
        assert v==universal_mixed(8,8,a,(4,2,1,1),b,(3,3,2),sign)

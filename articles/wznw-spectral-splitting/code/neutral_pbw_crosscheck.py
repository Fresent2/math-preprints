"""Independent full affine Laurent-PBW crosscheck of the Schur asymptotics.
Constructs u^2 A through order u^3; uses nested spectral Schur complements.
All matrix arithmetic over a prime field, no numerical eigensolver.
"""
import numpy as np
import sympy as S
from fractions import Fraction as F
from collections import defaultdict,Counter
from shifted_second_order import Laurent,neutral,charged,moments,quotient,add
from perturb import basis
from certify import null,inv,cp,mm
from neutral_schur import partitions,kappa,tau,constant,J

def mod(x,p):
 x=F(x);return x.numerator*pow(x.denominator,-1,p)%p

def coeffs(n,bs,g,p):
    calc=Laurent(g);ids={w:i for i,w in enumerate(bs)};d=len(bs)
    T=[np.zeros((d,d),dtype=np.int64) for _ in range(4)]
    for j,w in enumerate(bs):
        c={}
        for r in range(1,n+1):
            for (v,a),f in calc.L(r,w).items():
                for (z,b),h in calc.L(-r,v).items():
                    if quotient(z):add(c,(z,a+b+2),2*f*h)
        for (v,h),x in c.items():
            for k in range(h,4,2):
                if k>=0:
                    l=(k-h)//2
                    T[k][ids[v],j]=(T[k][ids[v],j]+mod(x*(l+1)*(-2*g*g)**l,p))%p
        for k in (0,1):
            for v,x in calc.Dj(w,k).items():
                T[k+2][ids[v],j]=(T[k+2][ids[v],j]+mod(x,p))%p
    calc.clear()
    return T

def sub(M,I,J):return M[np.ix_(I,J)]
def restrict(M,V,L,p):return mm(mm(L,M,p),V,p)

def diagonalize(A,expected,p):
    # expected is a list of all eigenvalues, with multiplicity.
    d=len(A); I=np.eye(d,dtype=np.int64);V=[];dims=[]
    for x,m in sorted(Counter(expected).items()):
        N=null((A-x*I)%p,p)
        assert N.shape[1]==m,(x,m,N.shape)
        V.append(N);dims.append((x,m))
    V=np.hstack(V);L=inv(V,p)
    blocks={};a=0
    for x,m in dims:
        blocks[x]=(V[:,a:a+m],L[a:a+m,:]);a+=m
    return blocks

def run(N=6,p=1000033,g=F(1,7)):
    assert S.isprime(p);s2=int(S.sqrt_mod(2,p)); assert s2*s2%p==2
    c1=mod(F(3,2),p)*s2%p; mu1=mod(F(3,4),p)*s2%p
    total=0;counts=[0,0,0]
    for n in range(N+1):
        for q in range(-n,n+1):
            bs=[w for w in basis(n) if sum(1-t for r,t in w)==q];d=len(bs)
            if not d:continue
            T=coeffs(n,bs,g,p);js=[neutral(w) for w in bs]
            assert np.array_equal(T[0],np.diag(js))
            for j in sorted(set(js)):
                I=[i for i,x in enumerate(js) if x==j];O=[i for i,x in enumerate(js) if x!=j];e=len(I);d0=n-j
                labels=[(w,part) for w in charged(d0,q) for part in partitions(j)]
                assert len(labels)==e
                B1=sub(T[1],I,I);B2=sub(T[2],I,I)
                if O:
                    G=np.diag([pow(j-js[i],-1,p) for i in O]);U=sub(T[1],I,O);V=sub(T[1],O,I);UG=mm(U,G,p);GV=mm(G,V,p)
                    B2=(B2+mm(UG,V,p))%p
                b=[c1*kappa(part)%p for w,part in labels]
                for bval,(R,L) in diagonalize(B1,b,p).items():
                    counts[0]+=1
                    lab=[(w,part) for w,part in labels if c1*kappa(part)%p==bval]
                    vals=[mod(constant(j,d0,*moments(w),g,tau(part)),p) for w,part in lab]
                    C2=restrict(B2,R,L,p)
                    blocks=diagonalize(C2,vals,p);counts[1]+=len(blocks)
                    # Check the order-u coefficient of unscaled A in every residual cluster.
                    if not j: continue
                    B3=sub(T[3],I,I)
                    if O:
                        B3=(B3+mm(sub(T[2],I,O),GV,p)+mm(UG,sub(T[2],O,I),p)+mm(mm(UG,(sub(T[1],O,O)-bval*np.eye(len(O),dtype=np.int64))%p,p),GV,p))%p
                    # reduced inverse on complement of the bval block
                    G1=np.zeros((e,e),dtype=np.int64)
                    for v,(R2,L2) in diagonalize(B1,b,p).items():
                        if v!=bval:G1=(G1+mm(R2,L2,p)*pow((bval-v)%p,-1,p))%p
                    C3=restrict((B3+mm(mm(B2,G1,p),B2,p))%p,R,L,p)
                    for val,(R2,L2) in blocks.items():
                        expected=[]
                        for w,part in lab:
                            if mod(constant(j,d0,*moments(w),g,tau(part)),p)!=val:continue
                            k=kappa(part);mu=sum(F(a*a,k-kappa(v)) for v,a in J(part).items() if kappa(v)!=k)
                            expected.append((c1*mod((2*d0-g*g-F(1,6))*k,p)+mu1*mod(mu,p))%p)
                        assert cp(restrict(C3,R2,L2,p),p)==S.Poly.from_list([int(x)%p for x in S.Poly(S.prod(S.Symbol('x')-v for v in expected),S.Symbol('x')).all_coeffs()],S.Symbol('x'),modulus=p),(n,q,j,bval,val,expected)
                        counts[2]+=1
                total+=e
        print('grade',n,'cumulative full PBW roots',total,'first clusters, second clusters, third checked',counts,flush=True)
if __name__=='__main__':
 import sys
 run(int(sys.argv[1]) if len(sys.argv)>1 else 6)

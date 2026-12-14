"""Independent scaled-Verma Ward jet check of the fifth-content-order coefficient."""
from fractions import Fraction as F
import numpy as np
import sympy as S
from ward_neutral_jet import Ward,mod,sub,eigenspaces,reduce_inverse,P
from certify import mm
from neutral_schur import partitions,kappa,tau
from fifth_moments import Neutral
import sys

def jet(W,j):
    M,V=W.arrays(j); p=W.p; I=np.eye(len(M[0]),dtype=np.int64)
    scal=W.add(W.shift(W.add(W.scale(W.A,j),W.scale(W.B,j*j)),2),W.scale(W.mul(W.B,W.H),2*j))
    fac=W.scale(W.mul(W.A,W.H),-1); pole=W.scale(W.mul(W.B,W.mul(W.H,W.H)),-1)
    M[0]=(M[0]-I)%p
    T=[]
    for i in range(6):
        R=V[i].copy()+scal[i]*I
        for s in range(i+1):R=(R+W.B[s]*V[i-s]+fac[s]*M[i-s])%p
        for s in range(i+3):R=(R+pole[s]*M[i+2-s])%p
        T.append(R%p)
    assert np.array_equal(T[0],j*I%p)
    return T[1:]

def run(N):
    p=P;s2=int(S.sqrt_mod(2,p));slope=3*s2*pow(2,-1,p)%p;count=0
    for j in range(1,N+1):
        W=Ward(0,F(0),p,order=7); B0,B1,B2,B3,B4=jet(W,j); W.clear()
        ps=partitions(j);blocks=eigenspaces(B0,[slope*kappa(z)%p for z in ps],p); c=Neutral(j,p)
        I=np.eye(len(B0),dtype=np.int64)
        def prod(*A):
            r=A[0]
            for x in A[1:]:r=mm(r,x,p)
            return r
        ct=0
        for k in sorted({kappa(z) for z in ps}):
            b0=slope*k%p; V,L=blocks[b0];R=reduce_inverse(blocks,b0,p)
            lab=[z for z in ps if kappa(z)==k]
            a_of=lambda z:mod(F(j*j,2)+F(j,6)+F(9,2)*tau(z),p)
            C1=sub(B1,V,L,p); bl=eigenspaces(C1,[a_of(z) for z in lab],p)
            C2=sub((B2+prod(B1,R,B1))%p,V,L,p)
            for part in lab:
                a=a_of(part); U,K=bl[a]
                if U.shape[1]!=1:continue
                S1=reduce_inverse(bl,a,p);b=int(sub(C2,U,K,p)[0,0]);H=(B1-a*I)%p
                C3=sub((B3+prod(B2,R,B1)+prod(B1,R,B2)+prod(B1,R,H,R,B1))%p,V,L,p)
                C4=sub((B4+prod(B3,R,B1)+prod(B1,R,B3)+prod(B2,R,B2)+prod(B2,R,H,R,B1)+prod(B1,R,H,R,B2)+prod(B1,R,(B2-b*I)%p,R,B1)+prod(B1,R,H,R,H,R,B1))%p,V,L,p)
                E=(C4+prod(C3,S1,C2)+prod(C2,S1,C3)+prod(C2,S1,(C2-b*np.eye(len(C2),dtype=np.int64))%p,S1,C2))%p
                actual=int(sub(E,U,K,p)[0,0]);w=c.bits(part);v=c.tvec(w);d4=c.b4(w,w,v,v)
                exp=s2*(6*d4+mod(F(1,2),p)*c.bdiag(w)-mod(F(k,48),p))%p
                assert actual==exp,(j,part,actual,exp)
                ct+=1
        c.clear();count+=ct;print('grade',j,'checked',ct,'cumulative',count,flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 8)

"""Conformal descendant tests in a polynomial model, entirely over Q.

Build matrices of P, K, M for scalars and vectors. Recover the contravariant
Gram form from P^* = K and test its inertia including the shortening cases.
No division by a null eigenvalue or use of a pseudoinverse is needed.
"""
from fractions import Fraction as Q
from math import comb
from functools import cache
import sympy as s
from gram_exact import inertia


@cache
def powers(n,d):
    if n<0:
        return ()
    if d==1:
        return ((n,),)
    return tuple((a,)+r for a in range(n+1) for r in powers(n-a,d-1))


def move(a,i,amount):
    r=list(a)
    r[i]+=amount
    assert r[i] >= 0
    return tuple(r)


def test(d,spin,h,maximum=3):
    h=s.Rational(h)
    mult=d if spin else 1
    lab={n:[(a,k) for a in powers(n,d) for k in range(mult)] for n in range(-1,maximum+2)}
    index={n:{v:i for i,v in enumerate(ls)} for n,ls in lab.items()}
    def spin_action(r,t,k):  # S_{r,t} v_k
        if not spin or r==t:
            return ()
        if t==k:
            return ((r,1),)
        if r==k:
            return ((t,-1),)
        return ()
    @cache
    def P(n,i):
        A=s.zeros(len(lab[n+1]),len(lab[n]))
        for col,(a,k) in enumerate(lab[n]):
            A[index[n+1][move(a,i,1),k],col]=1
        return A
    @cache
    def K(n,i):
        A=s.zeros(len(lab[n-1]),len(lab[n]))
        for col,(a,k) in enumerate(lab[n]):
            if a[i]:
                A[index[n-1][move(a,i,-1),k],col]+=2*(h+n-1)*a[i]
            for v in range(d):
                if a[v]>=2:
                    b=move(move(a,v,-2),i,1)
                    A[index[n-1][b,k],col]-=a[v]*(a[v]-1)
                if a[v]:
                    for ell,sgn in spin_action(v,i,k):
                        A[index[n-1][move(a,v,-1),ell],col]+=2*sgn*a[v]
        return A
    @cache
    def M(n,i,j):
        A=s.zeros(len(lab[n]))
        if i==j:
            return A
        for col,(a,k) in enumerate(lab[n]):
            for r,t,sign in ((i,j,1),(j,i,-1)):
                if a[t]:
                    A[index[n][move(move(a,t,-1),r,1),k],col]+=sign*a[t]
            for ell,sgn in spin_action(i,j,k):
                A[index[n][a,ell],col]+=sgn
        return A
    G=s.eye(mult)
    out=[]
    total=0
    for n in range(maximum+1):
        dim=len(lab[n])
        R=s.zeros(dim)
        C=s.zeros(dim)
        if n:
            old=G
            G=s.zeros(dim)
            for i in range(d):
                value=old*K(n,i)
                for idx,(a,k) in enumerate(lab[n-1]):
                    b=index[n][move(a,i,1),k]
                    G[b,:]=value[idx,:]
            assert G==G.T
            for i in range(d):
                assert P(n-1,i).T*G==old*K(n,i)
        for i in range(d):
            R+=P(n-1,i)*K(n,i)
            for j in range(d):
                if i<j:
                    C-=M(n,i,j)**2
                    if n>=2:
                        assert K(n-1,i)*K(n,j)==K(n-1,j)*K(n,i)
                assert K(n+1,i)*P(n,j)-P(n-1,j)*K(n,i)==(
                    2*M(n,j,i)+2*int(i==j)*(h+n)*s.eye(dim))
                total+=1
        assert R==C+(n*(n+2*h-d)-spin*(d-1))*s.eye(dim)
        assert G*R==R.T*G
        # Parity decomposition is exact, checked also on omitted cross blocks.
        groups={}
        for idx,(a,k) in enumerate(lab[n]):
            parity=tuple((ai+int(spin and j==k))%2 for j,ai in enumerate(a))
            groups.setdefault(parity,[]).append(idx)
        inertia_sum=[0,0,0]
        size=0
        for idx in groups.values():
            piece=G.extract(idx,idx)
            size+=piece.nnz() if hasattr(piece,"nnz") else sum(x!=0 for x in piece)
            sig=inertia([[Q(int(x.p),int(x.q)) for x in row] for row in piece.tolist()])
            inertia_sum=[x+y for x,y in zip(inertia_sum,sig)]
        assert size==sum(x!=0 for x in G)
        expected=0
        if spin and h==d-1 and n>=1:
            expected=comb(n+d-2,d-1)
        if not spin and h==s.Rational(d-2,2) and n>=2:
            expected=comb(n+d-3,d-1)
        assert inertia_sum==[dim-expected,0,expected],(d,spin,h,n,inertia_sum)
        rec={"depth":n,"dimension_before_quotient":dim,"inertia":inertia_sum}
        if spin and n==1:
            z=s.zeros(dim,1)
            for k in range(d):
                z[index[n][move((0,)*d,k,1),k],0]=1
            r=2*(h-d+1)
            assert R*z==r*z
            assert (z.T*G*z)[0]==d*r
            rec["divergence_R"]=str(r)
        out.append(rec)
    return {"d":d,"spin":spin,"weight":str(h),"commutator_matrix_checks":total,
            "levels":out}


def run():
    return [test(d,spin,h) for d in (3,4) for spin,h in
            [(0,s.Rational(d-2,2)),(0,s.Rational(5*d+6,10)),
             (1,d-1),(1,s.Rational(1000*d-999,1000))]]


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))

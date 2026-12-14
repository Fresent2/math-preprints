"""Symbolic proof certificate for the two-particle projection of [T,O].
All identities in the variables x,y,z (pair half-differences and centered
spectator position) are rational identities. The finite sums use Faulhaber.
The harmonic boundary limit is proved in the manuscript; no fitting.
"""
import sympy as S
from fractions import Fraction as F
from neutral_schur import partitions, J, kappa,tau


def symbolic():
    x,y,z,L,m,h=S.symbols('x y z L m h');A=[x,-x];C=[y,-y]
    def V(i,j,z):
        a,b=A[i],A[1-i];c,d=C[j],C[1-j];delta=b-c;f=z+delta
        return S.cancel((-1)**(i+j)*(b-z)*(c-f)*(a-f)*(d-z)/(4*x*y)*(1/(a-z)+1/(c-z))/(2*delta))
    def U(z):return 2*z*z/(z*z-y*y)+2*z*z/(z*z-x*x)
    for i in range(2):
        for j in range(2):
            delta=A[1-i]-C[j]
            assert S.cancel(V(i,j,z)+V(1-i,1-j,z+delta))==0
    assert S.cancel(sum(V(i,j,z) for i in range(2) for j in range(2))-U(z)+S.Rational(5,2))==0
    print('PASS all four spectator antisymmetries and sum V-U=-5/2',flush=True)
    polynomials=[];terms=[]
    for j,K in [(0,x+y),(1,x-y)]:
        num,den=S.fraction(V(0,j,z));P,R=S.div(num,den,z)
        assert S.degree(R,z)<S.degree(den,z)
        polynomials.append(S.factor(P))
        terms.append(S.summation(S.expand(P.subs(z,-L-m+h)),(h,0,K-1)))
    assert S.cancel(sum(terms)-S.Rational(3,4)*(2*L+2*m+1))==0
    print('PASS boundary polynomials',polynomials,flush=True)
    print('PASS lower-sea boundary sum = 3(2L+2m+1)/4',flush=True)
    # U rational parts: excluding both x and y from the symmetric harmonic
    # sum leaves 1+1-4*x^2/(y^2-x^2)-4*y^2/(x^2-y^2)=6.
    assert S.cancel(2-4*x*x/(y*y-x*x)-4*y*y/(x*x-y*y)-6)==0
    assert S.expand(4*L+4*m-3-S.Rational(5,2)*L-S.Rational(3,4)*(2*L+2*m+1)-S.Rational(5,4)*(2*m-3))==0
    print('PASS reference sea limit = 5(s_integer-3)/4',flush=True)


def check(N=14):
    checked=0
    for n in range(N+1):
        for p in partitions(n):
            a=kappa(p);col=J(p)
            for q,ampl in col.items():
                if q==p or q<p:continue
                b=kappa(q);other=J(q);assert a!=b
                res=F(0)
                for r,c in col.items():
                    if r==p or r==q or r not in other:continue
                    d=kappa(r)
                    # Each nonzero offdiagonal entry of J connects distinct kappa.
                    assert d!=a and d!=b
                    res+=c*other[r]*(F(1,b-d)-F(1,d-a))
                s=F(2*(tau(q)-tau(p)),b-a)
                assert res==F(5,4)*s*ampl,(p,q,res,s,ampl)
                checked+=1
        print('grade',n,'cumulative exact Schur edges',checked,flush=True)

if __name__=='__main__':
    import sys
    symbolic();check(int(sys.argv[1]) if len(sys.argv)>1 else 14)

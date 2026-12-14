"""Exact rational and symbolic checks for Theorem 25. No spectral cutoff."""
from fractions import Fraction as Q
from math import factorial as fac
from sympy import symbols, cancel, diff
def rising(x,n):
    t=Q(1)
    for k in range(n): t*=x+k
    return t

def run():
    z=symbols("z")
    def L(a,w):return (3*w+a)/(3+a*w)
    def g(a):return a*(1+a*z)/(3-a*z)
    maps=factors=mom=0
    for a in [-1,1]:
        for x,y in [(L(a,z/(2-a*z)),g(a)),
                    ((a+L(-a,z))/2,g(a)),
                    (L(-a,a/(2+a*L(-a,z))),-g(-a))]:
            assert cancel(x-y)==0 and cancel(diff(x,z)-diff(y,z))==0
            maps+=1
        p=(1+a*z)/2
        assert cancel(diff(g(a),z)-(2-p)**(-2))==0
        assert cancel(diff(g(a),z)*(1-z*z)/(1-g(a)**2)-p)==0
        factors+=2
    for lam in (Q(1,2),Q(2,3),Q(3,4),Q(9,10),Q(99,100),Q(999,1000)):
        gam=(max(Q(0),2*lam-1)+lam)/2
        assert 0<gam<lam and 2*lam-gam<1
        for n in range(36):
            # Coefficient after cancelling the Dirichlet total rising factorial.
            lhs=sum((-1)**j*rising(gam,n-j)*rising(gam,j)/fac(n-j)/fac(j) for j in range(n+1))
            rhs=Q(0) if n%2 else rising(gam,n//2)/fac(n//2)
            assert lhs==rhs
            mom+=1
    return {'weighted_coordinate_maps':maps,'barrier_identities':factors,'dirichlet_coefficients':mom}
if __name__=='__main__':print(run())

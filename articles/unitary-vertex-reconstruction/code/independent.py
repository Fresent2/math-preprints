"""Independent finite checks for the radial and operator arguments.

The tests with Fraction or integer polynomials are exact.  The Jacobi
transport test samples the profile at a few times and is diagnostic only.
It does not exponentiate a matrix or infer deficiency indices numerically.
"""
from fractions import Fraction as Q
from math import factorial, comb
import itertools
import numpy as np
import sympy as sy


def bisection():
    cases = steps = 0
    # Exact radii well inside the open half interval. The last path has
    # product times 2**depth bounded below independently of the depth.
    for depth in range(1, 73):
        for a in [Q(1, 3), Q(2, 5), Q(49, 100), None]:
            rs = [a if a else (1-Q(1, (i+2)**2))/2 for i in range(1, depth+1)]
            prod = Q(1)
            t = Q(1, 8)
            cost = Q(0)
            for i in range(depth, 0, -1):
                r = rs[i-1]
                assert t <= Q(1, 8*2**(depth-i))
                cost += Q(1, 2**(2*i-1))*t
                q, c = (2-t)/(2+t), 2/(2+t)
                delta = r / (1+(Q(1, 2)+r)*t)
                assert (1-q)==c*t and c==(1+q)/2
                assert delta == c*r/(1+c*t*r)
                assert q*delta/(c*r) <= 1
                t *= delta
                prod *= r
                steps += 1
            assert Q(3,32)*prod <= t <= prod/8
            assert cost <= Q(1, 4*2**depth)
            if a is None:
                assert 2**depth*prod == Q(2*(depth+3),3*(depth+2))
            cases += 1
    return {"paths":cases,"steps":steps}


def cycles():
    # Fix vertex 0 and identify the two directions of an undirected cycle.
    # Retain a cycle iff every initial segment is connected in that cycle.
    counts={}
    for n in range(3, 11):
        count=0
        for tail in itertools.permutations(range(1,n)):
            if tail[0] > tail[-1]: continue
            path=(0,)+tail
            if all(x==0 or path[i-1]<x or path[(i+1)%n]<x for i,x in enumerate(path)):
                count+=1
        assert count==2**(n-3)
        counts[str(n)]=count
    # Verify the cycle normalization for a rational test mixture.
    for length in range(3, 32):
        for lam in [Q(-5,7), Q(3,2),Q(1,4)]:
            mass=Q(7,13)
            col=8*mass/lam**2
            assert 2**length*col*(lam/4)**length == mass*lam**(length-2)/2**(length-3)
    return counts


def helicity():
    tested=jets=0
    for J in range(2,34,2):
        for n in range(15):
            for m in range(15):
                s=Q(J+1,2)
                minj=max(abs(s+Q(n-m,2)),abs(s-Q(n-m,2)))
                assert minj == s+Q(abs(n-m),2) and 2*minj>J
                jets+=1
        Delta=J+3
        for l in range(J+1):
            d=[Q(1)]
            for i in range(l):
                d.append(-d[-1]*Q((l-i)*(Delta+l-i-1),(i+1)*(Delta+i)))
            for i in range(l):
                assert (i+1)*(Delta+i)*d[i+1]+(l-i)*(Delta+l-i-1)*d[i]==0
            assert d[-1]==(-1)**l
            tested+=1
    return {"primary_recursions":tested,"spin_selections":jets}


def jets():
    """Boundary antidiagonal at a monomial zero and Hermite remainder."""
    # For a pure t**k coefficient the anti-diagonal matrix is explicit.
    # Inertia is counted by paired two-dimensional blocks. Non-central
    # blocks are nonsingular and each provides one sign of each kind.
    checked=0
    for L in range(1,31):
        for k in range(1,2*L+4):
            pairs=[(i,k-1-i) for i in range(min(k,L)) if 0<=k-1-i<min(k,L)]
            for sign in [-1,1]:
                got=set()
                for i,j in pairs:
                    phase=(-sy.I)**k/sy.I*(-1)**i
                    coeff=phase*factorial(i)*factorial(j)*sign
                    reverse=(-sy.I)**k/sy.I*(-1)**j*factorial(j)*factorial(i)*sign
                    assert coeff==sy.conjugate(reverse)
                    if i==j: got.add(int(sy.sign(coeff)))
                    elif i<j:
                        assert (-coeff*reverse)<0
                        got.update([-1,1])
                want=set() if k>=2*L else {-sign} if k in (1,2*L-1) else {-1,1}
                assert got==want
                checked+=1
    # Remainder on the first unmatched monomial of the endpoint rule.
    # Integral from 0 to 1 of x**l*(x-1)**l.
    for l in range(65):
        total=sum(Q((-1)**(l-j)*comb(l,j),l+j+1) for j in range(l+1))
        assert total==(-1)**l*Q(factorial(l)**2,factorial(2*l+1))
        # Fourier factor i/(−i)^(2l+1) turns this into a negative coefficient.
        assert sy.simplify(sy.I/(-sy.I)**(2*l+1)*sy.Rational(total))<0
    return {"monomial_inertia":checked,"quadrature":65}


def packet():
    """Jacobi transport residual with a C^3 compact profile, alpha=1.

    Use the exact coordinate s(x)=(log log log x)/2 plus a constant.
    The omitted additive constant cancels.  The continuum normalization
    follows by a beta integral. The support endpoints are known explicitly.
    """
    norm=(factorial(17)/factorial(8)**2)**0.5
    def a(x):return x*np.log(x)*np.log(np.log(x))
    def s(x):return np.log(np.log(np.log(x)))/2
    errors={}
    for N in [256,1024,4096,16384]:
        w=1/(8*np.log(np.log(N)))
        maxerr=maxnorm=0.
        for t in [0.,0.015,0.03]:
            upper=int(np.ceil(np.exp(np.exp(np.exp(2*(s(N)+w+t))))))+3
            x=np.arange(N-2,upper+1,dtype=float)
            y=(s(x)-s(N)-t)/w
            active=(y>0)&(y<1)
            y=np.clip(y,0,1)
            base=norm/np.sqrt(2*w*a(x))
            u=base*(y*(1-y))**4
            du=-base*4*(y*(1-y))**3*(1-2*y)*active/w
            Lu=a(x[1:-1]-0.5)*u[:-2]-a(x[1:-1]+0.5)*u[2:]
            e=float(np.sqrt(np.sum((du[1:-1]-Lu)**2)))
            maxerr=max(e,maxerr);maxnorm=max(maxnorm,float(abs(np.sum(u**2)-1)))
        errors[str(N)]={"l2_error":maxerr,"squared_norm_error":maxnorm}
    e=[x["l2_error"] for x in errors.values()]
    assert all(b<a for a,b in zip(e,e[1:])),e
    return errors

def run():
    return {"exact":{"bisection":bisection(),"cycle_counts":cycles(),
                     "helicity":helicity(),"boundary":jets()},
            "numerical":{"jacobi_transport":packet()}}
if __name__=="__main__":
    print(run())

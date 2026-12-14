"""Independent consistency checks for the fixed-spin estimates.

All finite-series equalities in exact_tests use rational or symbolic arithmetic.
floating_tests checks integrals and known generalized free coefficients numerically.
Neither test establishes a statement at infinite cutoff.
"""
from fractions import Fraction as Q
from math import comb, factorial
import mpmath as mp
import sympy as sy


def poch(x, n):
    v = Q(1)
    for k in range(n):
        v *= x + k
    return v


def hyp(a, b, c, n):
    return [poch(a, j)*poch(b, j)/(poch(c, j)*factorial(j)) for j in range(n+1)]


def conv(a, b, n):
    return [sum(a[k]*b[j-k] for k in range(j+1)) for j in range(n+1)]


def power(a, n):
    return [poch(a, j)/factorial(j) for j in range(n+1)]


def expand_k(a, f):
    """Solve the lower triangular system directly from the hypergeometric series."""
    v = list(f)
    for k in range(len(f)):
        u = a+k
        row = hyp(u, u, 2*u, len(f)-k-1)
        for j in range(k+1, len(f)):
            v[j] -= v[k]*row[j-k]
    return v


def gauge_calculation(h, nu, rmax):
    """Exact recursion before the large spin limit, rational in inverse b.
    Polynomials in v act by Legendre recurrence. Terms are sympy Laurent
    expansions evaluated here through their constant coefficient at infinity.
    The independent comparison is the closed series C(h,z).
    """
    # At infinity the shifts are the two Laurent monomials q^-1 and q/16.
    def mult_v(f):
        g = {}
        for j, x in f.items():
            g[j-1] = g.get(j-1, 0)+x
            g[j+1] = g.get(j+1, 0)+x/16
        return g
    def mult_xinv(f):
        g = mult_v(f)
        for j, x in f.items():
            g[j] = g.get(j, 0)+x/2
        return g
    # (u v-1/4)/(u-v)^2
    # z*(v - z*(v/2+1/4)) (1-z*(v+1/2))^-2.
    g = {0: Q(1)}
    for r in range(1, rmax+1):
        central_first = mult_v(g).get(0, Q(0))*r
        central_second = g.get(0, Q(0))*(r-1)/2
        assert central_first == central_second
        g = mult_xinv(g)
    s = h-nu
    central = [Q(1)]
    for r in range(1, rmax+1):
        central.append(central[-1]*(s+r-1)**2/(r*(2*s+r-1)))
    # Restore (u-v)^-nu coefficient by coefficient.
    restored = []
    for r in range(rmax+1):
        row = {}
        col = {0: Q(1)}
        for k in range(r+1):
            for j, x in col.items():
                row[j] = row.get(j, Q(0))+x*central[r-k]*poch(nu,k)/factorial(k)
            col = mult_xinv(col)
        assert all(x >= 0 for x in row.values())
        restored.append(sum(Q(4)**j*x for j,x in row.items()))
    assert restored == conv(hyp(s,s,2*s,rmax),power(nu,rmax),rmax)
    return rmax+1


def exact_tests():
    rmax = 10
    ns = sy.symbols("n", integer=True, positive=True)
    s = sy.symbols("s")
    def ratio(k):
        return (s+k-1)*(2*s+k-2)**2/(2*k*(2*s+2*k-3)*(2*s+k-1))
    u = s+ns-1
    beta = u**2/(4*(4*u**2-1))
    v = -sy.Rational(1,4)+(s+(2*s-1)*ns+ns**2)/2
    diff = v-beta*(2*s+ns-2)**2/ratio(ns)-(ns+1)**2*ratio(ns+1)
    goal = ns*(2*s-1)/(4*(2*s+ns)*(2*s+2*ns-1))
    assert sy.factor(diff-goal) == 0
    checks, gauge = 0, 0
    for a in map(Q, ["1/17", "1/3", "1/2", "11/20", "5/4", "3", "25/4", "31/12"]):
        d = expand_k(a,power(a,rmax))
        assert d == [poch(a,n)**2/(factorial(n)*poch(2*a+n-1,n)) for n in range(rmax+1)]
        for b in map(Q, ["1/4", "1/2","7/8","1","3/2","5","32/3"]):
            # Expand the logarithmic coefficient in z, with no recursion for P.
            f = conv(power(a-b,rmax),hyp(b,b,Q(1),rmax),rmax)
            p = expand_k(a, f)
            assert p[0] == 1 and p[1] == a/2+b*(b-1)
            if a > Q(1,2):
                assert all(x>0 for x in p)
            if a != Q(1,2):
                for n in range(1,rmax):
                    v = a+n-1
                    assert (n+1)**2*p[n+1] == (b*(b-1)+(a+(2*a-1)*n+n*n)/2)*p[n]-v**2/(4*(4*v*v-1))*(2*a+n-2)**2*p[n-1]
                    checks += 1
        for nu in map(Q,["1/2","1","3/2","6"]):
            gauge += gauge_calculation(a+nu,nu,rmax)
    # Hermite filters in exponent variable at powers q^alpha.
    x = sy.symbols("x")
    q = sy.Rational(1,2)
    filters = 0
    for order in (1, 3, 7):
        for n in range(order+1):
            zn = q**n
            l = sy.prod((x-q**k)/(zn-q**k) for k in range(order+1) if k!=n)
            v = sy.expand((1-2*sy.diff(l,x).subs(x,zn)*(x-zn))*l**2)
            j = sy.expand((x-zn)*l**2/zn)  # derivative in exponent divided by log q
            for k in range(order+1):
                assert v.subs(x,q**k) == int(k==n)
                assert j.subs(x,q**k) == 0
                assert sy.diff(v,x).subs(x,q**k) == 0
                assert q**k*sy.diff(j,x).subs(x,q**k) == int(k==n)
                filters += 1
    return {"hypergeometric_sign_recurrence":checks,"gauge_coefficients":gauge,
            "hermite_nodes":filters,"symbolic_ratio_identity":True}


def a_coeff(b):
    return 4**b/mp.beta(b,mp.mpf("0.5"))


def free_weight(d,delta,n,l):
    nu=mp.mpf(d)/2-1
    rf=mp.rf
    c=2*rf(delta-nu,n)**2*rf(delta,l+n)**2
    c/=mp.factorial(l)*mp.factorial(n)*rf(l+nu+1,n)*rf(2*delta+n-d+1,n)
    c/=rf(2*delta+2*n+l-1,l)*rf(2*delta+n+l-nu-1,n)
    return c*a_coeff(delta+n+l)


def floating_tests():
    mp.mp.dps = 50
    errors = []
    # Direct half-integral on the real axis, evaluating k in the x variable.
    for b in map(mp.mpf,["0.49","1.0","2.75","7.125"]):
        for t in map(mp.mpf,["0.23","1.6"]):
            x = 1/mp.cosh(t/2)**2
            lhs = x**b*mp.hyp2f1(b,b,2*b,x)
            # v=exp(t-u), then v=1-s^2, removes endpoint square root.
            rhs = a_coeff(b)*mp.exp(-b*t)*mp.quad(
                lambda s: 2*(1-s*s)**(b-1)/mp.sqrt(1-(1-s*s)*mp.exp(-2*t)),[0,1])
            errors.append(abs(lhs/rhs-1))
    # Inverse transform using derivative of k_B(4/(4+Y)).
    for b in map(mp.mpf,["0.31","1.75","3.125"]):
        t=mp.mpf("0.7")
        y=2*(mp.cosh(t)-1)
        def minus_derivative(s):
            x=4/(4+y+s*s)
            return (x*x/4)*b*x**(b-1)*mp.hyp2f1(b,b+1,2*b,x)
        v=4*mp.sinh(t)/mp.pi*mp.quad(minus_derivative,[0,1,mp.inf])
        exact=a_coeff(b)*mp.exp(-(b-mp.mpf(".5"))*t)
        errors.append(abs(v/exact-1))
    assert max(errors)<mp.mpf("1e-20")
    maxima = {}
    for l in (100,10000,1000000):
        errs=[]
        for d,delta in [(3,"0.518"),(3,"1.4"),(4,"2.3"),(6,"4")]:
            delta=mp.mpf(delta)
            h=delta-d/2+1
            for n in range(4):
                dn=mp.rf(h,n)**2/(mp.factorial(n)*mp.rf(2*h+n-1,n))
                target=8*dn/mp.gamma(delta)**2*l**(2*delta-1)
                errs.append(abs(free_weight(d,delta,n,l)/target-1))
        maxima[str(l)]=float(max(errs))
    assert maxima["1000000"]<0.0002 and maxima["1000000"]<maxima["10000"]<maxima["100"]
    return {"max_relative_discrepancy_Abel":float(max(errors)),
            "max_relative_discrepancy_free_asymptotic":maxima}


def run():
    return {"exact":exact_tests(),"numerical":floating_tests()}


if __name__=="__main__":
    print(run())


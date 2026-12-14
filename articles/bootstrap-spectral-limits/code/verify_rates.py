"""Exact replay for The cost of finite crossing on even twists.

Python 3.10+, NumPy (object arrays of Python integers), python-flint 0.9,
SymPy 1.14. The search for polynomials is unnecessary for verification.
No floating-point inference or sampling is used for the contour bound.
"""
import argparse
from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations
from math import comb
from pathlib import Path
import json
import flint as fl
import numpy as np
import sympy as sp

SMALL = [
    [-789, 749, 3669, 1905],
    [159, 2406],
]


LARGE = [
    [243, 6504, -7050, -45384, 50206, 72947, -47019, 6698],
    [5702, 17765, -51324, 8566, 144195, -27718],
    [9861, 681, -35754, 48565],
    [3407, -6831],
]


def check(ok, details):
    if not ok:
        raise ArithmeticError(details)


def contour_polynomial(sign, coeff, d, value_at_corner, num, den):
    a, u = sp.symbols("a u")
    r = (1-a)/(1+a)*(1+sp.I*u)/(1-sp.I*u)
    sigma = 1-2*a*a
    inv = (2-(1-sigma)*u*u-4*sp.I*a*u)/(2*sigma+(3+sigma)*u*u+4*sp.I*a*u)
    check(sp.cancel(inv-1/(8*r/(1+r)**2-1)) == 0, "Koebe parametrization")
    # q first in lexicographic order to reduce the square root correctly.
    ctx = fl.fmpz_mpoly_ctx.get(('q', 'sigma', 't', 'h'))
    q, s, t, h = ctx.gens()
    A = lambda u: 2-(1-s)*u*u-2*q*u
    B = lambda u: 2*s+(3+s)*u*u+2*q*u
    C = B(t)*B(sign*h)
    X, Y = A(t)*B(sign*h), -A(sign*h)*B(t)
    D = sum(p*(-X-Y)**i*(X*Y)**j*C**(d-i-2*j)*2**(d-i)
            for j, row in enumerate(coeff) for i, p in enumerate(row))
    conj = lambda f: f.compose(-q, s, t, h)
    f = (value_at_corner*den**d*2**d)**2*(C*conj(C))**d-num**(2*d)*s**(2*d)*D*conj(D)
    raw = (f % (q*q+2*(1-s))).to_dict()
    check(len(raw) > 0 and all(k[0] == 0 for k in raw), "radical reduction")
    data = {tuple(int(e) for e in k[1:]): int(value) for k, value in raw.items()}
    degrees = [max(k[i] for k in data) for i in range(3)]
    check(degrees == [6*d, 4*d, 4*d], degrees)
    # Direct checks via a separately evaluated rational circle.
    for d0, first, second in [(Q(1, 2), 1, 2), (Q(1, 3), 0, 5), (Q(), 3, 1)]:
        radius = 1-2*d0*d0
        a = sum(v*radius**i*first**j*second**k for (i, j, k), v in data.items())
        def reciprocal(arg):
            # Use the inverse Koebe map and a rational point on the unit circle.
            r = sp.cancel((1-d0)/(1+d0)*(1+sp.I*arg)/(1-sp.I*arg))
            return sp.cancel(1/(8*r/(1+r)**2-1))
        z, w = reciprocal(first), -reciprocal(sign*second)
        value = sp.expand(sum(p*(-(z+w)/2)**i*(z*w)**j
                              for j, row in enumerate(coeff) for i, p in enumerate(row)))
        norm = lambda t: (2*radius+(3+radius)*t*t)**2+8*(1-radius)*t*t
        b = (norm(first)*norm(second))**d*2**(2*d)*(
            (value_at_corner*den**d)**2-num**(2*d)*radius**(2*d)*sp.expand(value*sp.conjugate(value)))
        check(a == b, (sign, radius, first, second))
    print("sign", sign, "terms", len(raw), "direct comparisons passed", flush=True)
    return data


@lru_cache(None)
def conversion(m):
    return np.array([[comb(m-i, j-i) if i <= j else 0 for i in range(m+1)]
                     for j in range(m+1)], dtype=object)


@lru_cache(None)
def split(m, right):
    # Bernstein variables x=X/(1+X). Subdivision of x at 1/2 gives
    # X=Y/(2+Y) or X=1+2Y, with positive denominators cleared.
    C = conversion(m)
    L = C*np.array([1 << (m-j) for j in range(m+1)], dtype=object)[:, None]
    return L[::-1, ::-1] if right else L


def positive_leaves(arr, path, leaves):
    bottom = arr.min()
    if bottom >= 0 and arr.max() > 0:
        leaves.append(dict(path=path, positive=int(np.count_nonzero(arr)), min=str(bottom),
                           max=str(arr.max()), sum=str(arr.sum())))
        return
    axis = len(path) % 3
    check(len(path) < 12, (path, bottom))
    for right in range(2):
        m = arr.shape[axis]-1
        prod = np.tensordot(split(m, right), np.moveaxis(arr, axis, 0), axes=(1, 0))
        positive_leaves(np.moveaxis(prod, 0, axis), path+str(right), leaves)


def cube(polynomial, name):
    # Remove the common monomial and retain integer arrays throughout.
    positions = np.array(list(polynomial), dtype=int).T
    low = positions.min(1)
    size = positions.max(1)-low+1
    arr = np.zeros(size, dtype=object)
    arr[tuple(positions-low[:, None])] = list(polynomial.values())
    for axis in range(3):
        # Apply the unnormalized Bernstein transform in one variable.
        m = arr.shape[axis]-1
        prod = np.tensordot(conversion(m), np.moveaxis(arr, axis, 0), axes=(1, 0))
        arr = np.moveaxis(prod, 0, axis)
    leaves = []
    positive_leaves(arr, "", leaves)
    # At each transformed variable equal to one, a monomial contributes 2^(m-i).
    expected = sum(x << (sum(arr.shape)-3-sum(k)+int(low.sum())) for k, x in polynomial.items())
    check(type(arr.max()) is int and expected == arr.sum(), (name, 'integer checksum'))
    return dict(domain=name, size=size.tolist(), leaves=leaves,
                positive=sum(l['positive'] for l in leaves), checksum=str(expected))


def bernstein(coeff, d, corner, num, den):
    check(sum(map(sum, coeff)) == corner, 'P(-1,-1)')
    check([len(r) for r in coeff] == list(range(d+1, 0, -2)), 'degree')
    records = []
    for sign in (1, -1):
        p = contour_polynomial(sign, coeff, d, corner, num, den)
        for u, v, w in permutations(range(3)):
            terms = {(k[u], k[u]+k[v], sum(k)): c for k, c in p.items()}
            check(len(terms) == len(p), 'sector map')
            records.append(cube(terms, [sign, 'sector', u, v, w]))
        for i, j in [(0, 1), (1, 0), (1, 1)]:
            terms = {(s, 4*d-t if i else t, 4*d-h if j else h): c for (s, t, h), c in p.items()}
            check(len(terms) == len(p), 'inversion map')
            records.append(cube(terms, [sign, 'invert', i, j]))
    return records


def schur_check():
    p, x, v = sp.symbols('p Q V')
    A = 1+p*x+(p-p*x-2)*v/3
    D = (1-x+2*v)**2+16*x
    other = lambda f: f.subs({x: 1/x, v: -v/x}, simultaneous=True)
    t2 = -v*v/x
    bracket = (22*p+2+(245*p-17)*(x+1/x)+(72-1008*p)*t2
               +(156*p-12)*(x-1)*v/x)
    rem = lambda f: sp.rem(sp.expand(f), p**2-14*p+1, p)
    check(rem(sp.cancel(x**2*(A*other(A)-p**2*(D-A)*other(D-A)-2*t2*bracket/9))) == 0,
          'boundary norm')
    check(rem(sp.expand((p*(D-A)-x*A).subs(v, 0))) == 0, 'diagonal')
    exact = 7-4*sp.sqrt(3)
    b = 17-12*sp.sqrt(2)
    check(4656**2*3 > 8064**2, 'strict margin')
    check(sp.simplify((p+b-(5-2*sp.sqrt(6))*(1+p*b)).subs(p, exact)) == 0, 'rate')
    lower = 22*p+2-2*(245*p-17)-(1008*p-72)-2*(12-156*p)
    check(sp.expand(lower.subs(p, exact)) == 4656*sp.sqrt(3)-8064, 'sign bound')
    for item in [245*p-17, 1008*p-72, 12-156*p, sp.Rational(1, 10)-p]:
        check((item.subs(p, exact)).is_positive, item)
    r, s = sp.symbols('r s')
    z = lambda t: 4*t/(1+t)**2
    U, W = z(r)*z(s), (1-z(r))*(1-z(s))
    den = ((1-r*r)*(1-s*s))**2
    check(sp.cancel(den*(1+U+U/W)-D.subs({x: r*s, v: (r-s)/2})*D.subs(
        {x: r*s, v: (s-r)/2})) == 0, 'factorization')
    return dict(rate='5+2*sqrt(6)', bracket_lower='4656*sqrt(3)-8064', residual=0)


def d4_check():
    records = []
    for T, C in ((1, 1), (3, 1), (5, Q(2, 11))):
        for positive in (True, False):
            @lru_cache(None)
            def f(i, j):
                k, l = ((T+2*i+2*j, T-1+2*i) if positive else
                        (T+2*i, T+1+2*i+2*j))
                A, B = k*(k-1), l*(l-1)
                X = Q(4*(A-T*(T-1)), T*T)
                Y = Q(4*(B-(T-1)*(T-2)), T*T)
                R = 1+X*Y*(2+Q(4*(A-B-2*T-2), (T+2)**2))+C*Y*(X-2)
                return R if positive else -R

            values = [sum((-1)**(i+j-u-v)*comb(i, u)*comb(j, v)*f(u, v)
                          for u in range(i+1) for v in range(j+1))
                      for i in range(7) for j in range(7-i)]
            count = sum(a > 0 for a in values)
            check(values[0] > 0 and min(values) >= 0 and count == (20 if positive else 22), values)
            records.append(dict(T=T, order='k>l' if positive else 'k<l', nonzero=count,
                                constant=str(values[0]), coefficients=list(map(str, values))))
    return records


def tilt_check():
    count = 0
    for E in (1, 2, 5, 10, 100):
        for L in (1, 2, 5, 11, 22):
            for delta in [Q(1, 4), Q(1, 2), Q(2, 3)]:
                sigma = 1-2*delta*delta
                point = (1+sigma)/2
                rho = (1-delta)/(1+delta)
                k = max(E, L)+5
                terms = (Q(E, k)*comb(2*k, k-E)*point**k/4**k/rho**E
                         *comb(k, L)*sigma**L/(1+sigma)**k)
                prob = (Q(E, k)*comb(2*k, k-E)*((1-delta)/2)**(k-E)*((1+delta)/2)**(k+E)
                        *comb(k, L)*(sigma/(1+sigma))**L/(1+sigma)**(k-L))
                check(terms == prob, 'binomial identity')
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path)
    path = parser.parse_args().json
    data = dict(upper=schur_check(), newton=d4_check(), tilted_terms=tilt_check(),
                short=bernstein(SMALL, 3, 8099, 2, 1),
                contour=bernstein(LARGE, 7, 154260, 41, 20), lower='41/20')
    leaves = [leaf for r in data['contour'] for leaf in r['leaves']]
    print("leaf count", len(leaves), "depth", max(len(r["path"]) for r in leaves))
    if path is not None:
        path.write_text(json.dumps(data, indent=2)+'\n', encoding='utf8')
    print('PASS Schur identities, 6 Newton tables, 75 tilted terms and two sets of 18 Bernstein regions')
    print('positive Bernstein entries', sum(r['positive'] for r in data['contour']))
    print('lower', data['lower'], 'upper', data['upper']['rate'])


if __name__ == '__main__':
    main()

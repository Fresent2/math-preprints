"""Exact replay for Positive block expansions and finite crossing tests.

Python 3.10+, SymPy 1.14. No floating-point arithmetic. The symbolic
identities and finite ranges feed the all-spin argument in the paper.
ordinary() is an independent Fourier-Casimir check, adapted from the
earlier finite three-dimensional probe.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from math import comb
from pathlib import Path
import argparse
import json
import sympy as sp


def check(condition, details):
    if not condition:
        raise ArithmeticError(details)


@lru_cache(None)
def c(i):
    check(i >= 0, i)
    return Q(comb(2*i, i), 4**i)


@lru_cache(None)
def N(i):
    return i*c(i)


def Z(ell, s):
    return (2*ell+1)*c(ell)*c(s)/((2*(ell+s)+1)*c(ell+s))


def mix(b, n, ell, s):
    if not s or not b:
        return Q(1)
    if n-s == 1:
        return Q(0)
    j = n+ell
    v = N(j+s)*N(n-1-s)/(N(j)*N(n-1))
    if b is None:  # Reserved for the comparison weights.
        raise ValueError("use 'inf' for comparison weights")
    if b == 'inf':
        return v
    return v*N(j+b)*N(n-1+b)/(N(j+s+b)*N(n-1+b-s))


@lru_cache(None)
def raised(T, h):
    """Scaled f for odd h and g for even h at odd T."""
    check(T % 2 and h >= 0, (T, h))
    i = h//2
    v = c(i)**2/c(2*i)
    if h % 2 == 0:
        v *= Q(2*h-1, h-1)
    for j in range(1, T, 2):
        k = j if h % 2 else j-1
        v *= Q(4*(h*(h-1)-k*(k-1)), j*j)
    return v


def q(T, i):
    return 2*raised(T+2, i)-raised(T, i)


def source(T, h, t):
    check(h >= t >= T and (h-t) % 2 == 0, (T, h, t))
    k, l = (h, t-1) if h % 2 else (t-1, h)
    if T == 2:
        v = ((Q(25, 9)*raised(3, k)+raised(5, k)-2*raised(1, k))*raised(3, l)
             - 3*raised(3, k)*raised(5, l))
    else:
        v = -raised(T, k)*q(T, l)
    return (-1)**(h+1)*v


def term(T, b, n, ell, s):
    return Z(ell, s)*mix(b, n, ell, s)*source(T, n+ell+s, n-s)


def angular(T, b, n, ell, keep=True):
    return sum(term(T, b, n, ell, s) for s in range(n-T+int(keep)))


def step(t, ell, b):
    a = t+ell-b
    delta = 2*t+ell
    return Q(4*a*a, 4*a*a-1)*Q((2*b-1)*(delta-1-b), b*(2*delta-3-2*b))


def coefficient(T, t, ell):
    acc = Q(0)
    w = Q(1)
    for b in range(t-T+1):
        if b:
            w *= step(t, ell, b)
        acc += w*angular(T, b, t-b, ell)
    return acc/c(ell)/4**(2*t+ell-2)


def ordinary(T, cutoff, dimension=3):
    """Invert the ordinary expansion without using dimensional reduction."""
    if T < 1 or dimension not in (3, 4) or cutoff < 2*T:
        raise ValueError("invalid dimension or cutoff")
    d = dimension
    nu = Q(d-2, 2)
    remainder = defaultdict(Q)
    if T == 2:
        entries = [(0, 0, Q(7, 9)), (1, 0, 1), (-1, 0, 1), (0, 1, 1),
                   (0, -1, 1), (1, -1, 1), (-1, 1, 1)]
        monomials = [(3+i, Q(3, 2)-j, f) for i, j, f in entries]
    else:
        monomials = [(T, Q(T, 2), 1), (T+1, Q(T, 2), 1),
                     (T+1, Q(T, 2)+1, 1)]
    for power, exponent, factor in monomials:
        f = Q(factor)
        for m in range(cutoff+1-2*power):
            g = f
            for n in range(cutoff+1-2*power-m):
                remainder[power+m, power+n] += g
                g *= (exponent+n)/(n+1)
            f *= (exponent+m)/(m+1)

    def cas(E, j):
        return E*(E-d)+j*(j+d-2)

    @lru_cache(None)
    def angular(j):
        # Fourier weights of C_j^nu(eta) / C_j^nu(1).
        f = Q(1)
        for k in range(j):
            f *= (nu+k)/(2*nu+k)
        values = [f]
        for k in range(j):
            f *= (nu+k)*(j-k)/((k+1)*(nu+j-k-1))
            values.append(f)
        if sum(values) != 1 or min(values) <= 0:
            raise ArithmeticError("Gegenbauer normalization")
        return tuple(values)

    def subtract(delta, ell, weight):
        layer = {ell: weight}
        c0 = cas(delta, ell)
        for energy in range(delta, cutoff+1):
            new = defaultdict(Q)
            for j, value in layer.items():
                if not value:
                    continue
                for k, f in enumerate(angular(j)):
                    m = (energy+j)//2-k
                    remainder[m, energy-m] -= value*f
                if energy == cutoff:
                    continue
                up = (j+2*nu)*(energy+j)**2/(2*(j+nu))
                new[j+1] += value*up/(cas(energy+1, j+1)-c0)
                # The first downward step of a conserved current is absent.
                if j and energy-j-2*nu != 0:
                    down = j*(energy-j-2*nu)**2/(2*(j+nu))
                    new[j-1] += value*down/(cas(energy+1, j-1)-c0)
            layer = new

    result = {}
    for delta in range(2*T, cutoff+1):
        for ell in range(delta-2*T, -1, -2):
            leading = remainder[(delta+ell)//2, (delta-ell)//2]
            weight = leading/angular(ell)[0]
            if not weight:
                continue
            if delta % 2 or ell % 2:
                raise ArithmeticError("unexpected parity")
            result[delta, ell] = weight
            subtract(delta, ell, weight)
    if any(remainder.values()):
        raise ArithmeticError("nonzero polynomial remainder")
    return result


def positive_rational(expr, x, start):
    numerator, denominator = sp.fraction(sp.cancel(expr))
    record = []
    for piece in [numerator, denominator]:
        coeffs = sp.Poly(piece.subs(x, x+start), x).all_coeffs()
        check(min(coeffs) >= 0 and coeffs[-1] > 0, (start, coeffs))
        record.append([str(i) for i in coeffs])
    return record


def symbolic():
    h = sp.Rational(1, 2)
    b, ell, s, t, I, Y = sp.symbols("b ell s t i j")
    delta = 2*t+ell
    n = t-b
    J = n+ell
    i, j = n-s, n+ell+s
    R = lambda v: (v+h)/v
    gam = lambda v: v*v/(4*(4*v*v-1))
    g = lambda v: v*(2*v-2*delta+3)
    f = lambda v: v*(2*v+2*ell+1)
    S = s*(ell+s+h)/((s-h)*(ell+s))*R(i-1)/R(j-1)*R(j+b-1)/R(i+b-1)
    A = b*(2*delta-3-2*b)/((2*b-1)*(delta-1-b)*gam(J))*R(j)*R(i-1)/(R(J)*R(n-1))
    u = g(b)+f(s)
    v = (g(b-h)+f(s-h))*gam(i)*S*A.subs(s, s-1)
    w = (g(b)+f(s-h))*S
    x = (g(b-h)+f(s))*gam(j)*A
    check(sp.cancel((u-w).subs(b, 0)) == 0, 'angular axis')
    check(sp.cancel((u-x).subs(s, 0)) == 0, 'radial axis')
    tr = lambda e: sp.factor(e.subs({t: I+s+b, ell: Y-I-2*s}, simultaneous=True))
    check(sp.factor(tr(u)-tr(w)) == sp.factor(tr(x)-tr(v)), 'branching recurrence')
    # Check the determinant identities before use of the block basis.
    z, w = sp.symbols("z w")
    x, y = 1/z-h, 1/w-h
    u, v = z*w, (1-z)*(1-w)
    L, M = x*x-h*h, y*y-h*h
    bracket = lambda p, q: (x*M**(-p)*L**(-q)-y*L**(-p)*M**(-q))/(x-y)
    check(sp.cancel(1-2*bracket(0, 1)-1-u-u/v) == 0, 'degree two')
    check(sp.cancel(2+bracket(1, 0)-3*bracket(0, 1)-2*bracket(-1, 0)
                    -u-1/u-v-1/v-u/v-v/u) == 0, 'degree three')
    B, j = sp.symbols("B j")
    H = lambda x: x*(x+h)
    V = lambda x: (64*x*x+32*x-10+76/(4*x-3)-27/(x-1))/9
    bounds = {}
    for e in (0, 1):
        a = B+1+e
        S = sp.factor(sp.summation(H(a+j)*H(B-j), (j, 0, B-1))/H(a)/H(B))
        G = Q(49, 50)*64*(2*B+e+7*h)/(9*V(B+1))
        if e:
            margin = G*S*Q(6, 7)-Q(7, 8)
        else:
            r = lambda k: Q(2*k+1, 4*k+3)
            bounds['loss_correction'] = str(sum(r(12)-r(k) for k in range(12)))
            margin = G*(r(12)*S-sum(r(12)-r(k) for k in range(12)))-Q(11, 14)+Q(3, 10)
        bounds['D'+str(e)] = {'sum': str(S), 'coefficients': positive_rational(margin, B, 1 if e else 32)}
    ratio = (B-3)*(2*B-5)*(2*B-3)/(4*B*(B-2)**2)
    bounds['radial'] = positive_rational(ratio-Q(3, 5), B, 9)
    bounds['T1'] = positive_rational(80*B*(sp.Rational(1, 3)+3*(B-2)/7)-32*B*B, B, 19)
    z1 = (ell+1)/(2*ell+3)
    z2 = z1*sp.Rational(3, 4)*(ell+2)/(ell+2+h)
    # The numerator need only be nonnegative on even spins.
    check((1-z1+z2).subs(ell, 0) <= Q(7, 8), 'loss ell zero')
    bounds['loss'] = positive_rational(Q(7, 8)-1+z1-z2, ell, 2)
    # Z_s(2)=15(s+1)(s+2)/(2(2s+1)(2s+3)(2s+5)).
    val = 15*(s+1)**2*(s+2)/(2*(2*s+1)*(2*s+3)*(2*s+5))
    check(val.subs(s, 1) == Q(6, 7), 'ell two Z')
    bounds['Z'] = positive_rational(val-Q(6, 7), s, 3)
    return bounds

def finite_signs():
    p = lambda i: (2*i+Q(1, 2))*c(i)**2
    V1 = lambda i: 64*i*i-32*i+6+Q(20, 3*(4*i-3))+Q(1, 3*i)
    V3 = lambda i: (64*i*i+32*i-10+Q(76, 4*i-3)-Q(27, i-1))/9
    for T, V in [(1, V1), (3, V3)]:
        for i in range((T+1)//2, 100):
            value = N(2*i)*q(T, 2*i)/(N(2*i-1)*raised(T, 2*i-1))
            check(value == V(i), (T, i, 'pair ratio'))
    ones = [sum(p(B-1-j)*(V1(B+j+1)/(4*j+3)-V1(B-j)/(4*j+1))
                for j in range(B)) for B in range(1, 19)]
    check(min(ones) > 0, 'T1 small sums')
    threes = []
    small = {}
    for B in range(1, 32):
        n = 2*B+3
        div = abs(source(3, n, n))
        E = angular(3, 'inf', n, 0, False)/div
        check(E > -Q(3, 10), (n, 'comparison'))
        threes.append(E)
        if n <= 7:
            R = source(3, n-1, n-1)/div
            A = angular(3, 0, n, 0)/div
            m0 = A+step(n, 0, 1)*R
            m1 = E+Q(3, 4)*R
            check(m0 > 0 and m1 > 0 and A < 0, n)
            if n == 5:
                check(m0 == Q(632, 316305), m0)
            small[n] = {k: str(v) for k, v in dict(R=R, A=A, E=E, m0=m0, m1=m1).items()}
    exclusions = {T: coefficient(T, T+6, 0) for T in range(5, 49, 2)}
    check(len(exclusions) == 22 and max(exclusions.values()) < 0, 'exclusions')
    return {'T1': list(map(str, ones)), 'T3': list(map(str, threes)), 'tiny': small,
            'exclusions': {k: str(v) for k, v in exclusions.items()}}


def compare():
    records = []
    for T in [1, 2, 3, *range(5, 49, 2)]:
        degree = 32 if T <= 3 else 2*T+12
        for d in (3, 4):
            reference = ordinary(T, degree, d)
            count = 0
            negative = []
            for t in range(T, degree//2+1):
                for ell in range(0, degree+1-2*t, 2):
                    delta = 2*t+ell
                    a = reference.get((delta, ell), 0)
                    b = (coefficient(T, t, ell) if d == 3 else
                         (ell+1)*source(T, t+ell, t)/4**(delta-2))
                    check(a == b, (T, d, delta, ell, a, b))
                    if d == 3 and T <= 3:
                        check(a > 0, (T, d, delta, ell))
                    if a < 0:
                        negative.append([delta, ell])
                    count += 1
            if d == 4 and T % 2:
                check(negative, (T, d, 'missing negative control'))
            records.append(dict(T=T, d=d, degree=degree, positions=count, negative=len(negative)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path)
    path = parser.parse_args().json
    output = dict(symbolic=symbolic(), signs=finite_signs(), independent=compare())
    if path is not None:
        path.write_text(json.dumps(output, indent=2)+'\n', encoding='utf8')
    print('PASS exact branching and sign identities')
    print('T=1 minimum', min(map(Q, output['signs']['T1'])))
    print('T=3 minimum', min(map(Q, output['signs']['T3'])))
    print('small radial checks', output['signs']['tiny'])
    print('22 negatives at 2T+12')
    print('ordinary inversion comparisons', sum(r['positions'] for r in output['independent']))


if __name__ == '__main__':
    main()

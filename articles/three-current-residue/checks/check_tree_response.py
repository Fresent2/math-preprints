"""Independent checks of the two-ended rank-one boundary source response.

Exact Laurent-polynomial fourth-order Ward test and a Cauchy contour mean
sample for the kernel obtained by direct second source differentiation.
Run: Python 3 with sympy.
"""
from itertools import permutations
from cmath import exp, pi
from functools import lru_cache
import sympy as sp

x = sp.Symbol('x', nonzero=True)
i = sp.I

def R(f):
    return sp.expand(i*x*sp.diff(f, x))

def b(f, g):
    return sp.expand(2*(R(f)*g - f*R(g)))

q = (x+x**-1)/4 + (x**2+x**-2)/6

@lru_cache(None)
def P(f):
    return sp.expand(R(R(R(f))) - 4*q*R(f) - 2*R(q)*f)

def mean(f):
    return sp.expand(f).coeff(x, 0)

def omega(f, g):
    return mean(f*P(g))

def h(g, p):
    """First variation of P_q(g), direction p."""
    return sp.expand(-4*p*R(g) - 2*R(p)*g)

@lru_cache(None)
def ward(states):
    f, z = states[0]
    if len(states) == 2:
        g, w = states[1]
        return omega(f, g)/(z-w)
    value = 0
    for j in range(1, len(states)):
        g, w = states[j]
        rest = tuple(states[k] for k in range(1, len(states)) if k != j)
        value += ward(((b(f,g),w),) + rest)/(z-w)
    return sp.expand(value)

f = (x**2+x**-1, x**-5-2*x, x**3+x**-2, 1+x**3)
z = tuple(map(sp.Integer, (0, 2, 5, 8)))
states = tuple(zip(f, z))
for n in (2, 3, 4):
    values = {sp.simplify(ward(order)) for order in permutations(states[:n])}
    assert len(values) == 1
    print(f'all {sp.factorial(n)} permutations agree, normalized G{n} = {values.pop()}')

A = mean(f[0]*h(f[1],P(f[2])))
B = mean(f[0]*h(f[2],P(f[1])))
assert A == omega(b(f[0],f[1]),f[2])
assert B == omega(b(f[0],f[2]),f[1])
print('direct P_q variation angular coefficients A, B =', A, B)

# Each shell average of a rational holomorphic kernel over disjoint circles
# equals its value at the centers. The trapezoid test is independent of
# the Ward simplification; radii are deliberately unequal.
ns = 24
points = [[int(ctr) + r*exp(2j*pi*k/ns) for k in range(ns)]
          for ctr, r in zip(z[:3], (0.29, 0.41, 0.37))]
A, B = complex(A), complex(B)
value = sum(A/(v-w)/(w-u)+B/(v-u)/(u-w)
            for v in points[0] for w in points[1] for u in points[2])/ns**3
err = abs(value - complex(ward(states[:3])))
assert err < 1.e-10
print(f'triple Cauchy shell quadrature error = {err:.3e} ({ns**3} triples)')

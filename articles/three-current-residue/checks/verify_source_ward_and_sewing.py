"""Finite exact checks of the Ward connection and the spatial constraint pushforward.

Fourier differentiation below omits the common i in both directional derivatives;
all tested terms in each identity carry the same suppressed powers. Sources on a
two-torus check integration by parts without boundary terms.
"""
from fractions import Fraction as F
from itertools import product
import json


def add(*functions):
    ans = {}
    for fn in functions:
        for pt, val in fn.items():
            ans[pt] = ans.get(pt, 0) + val
    return {pt: val for pt, val in ans.items() if val}


def scale(fn, value):
    return {m: a * value for m, a in fn.items() if a * value}


def deriv(fn, axis, order=1):
    return {p: v*p[axis]**order for p, v in fn.items() if p[axis] or order == 0}


def multiply(a, b):
    out = {}
    for (r, z), x in a.items():
        for (t, w), y in b.items():
            key = (r+t, z+w)
            out[key] = out.get(key, 0) + x*y
    return {p: v for p,v in out.items() if v}


def lie(a,b):
    return add(multiply(a,deriv(b,0)),scale(multiply(b,deriv(a,0)),-1))


def action(par, src):
    return add(deriv(par,1), lie(par,src))


def WZ(par, src):
    return -multiply(par,deriv(src,0,3)).get((0,0),0)


def check_ward():
    labels = [(a,b) for a in range(-2,3) for b in range(-1,2)]
    n = 0
    for i,j in product(labels,repeat=2):
        eps, eta = {i:1}, {j:1}
        src = {(-i[0]-j[0],-i[1]-j[1]):3, (1,-2):F(2,3), (0,1):F(1,5)}
        star = lie(eta,eps)
        left = add(lie(eta,action(eps,src)),scale(lie(eps,action(eta,src)),-1))
        assert left == action(star,src)
        assert WZ(eta,action(eps,src))-WZ(eps,action(eta,src)) == WZ(star,src)
        n += 1
    return n


# S3 is used solely as a finite unimodular nonabelian group to audit the
# orientation and delta elimination. The proof in the paper applies to SL(2,C).
from itertools import permutations
group = list(permutations((0, 1, 2)))


def times(a,b):
    return tuple(a[i] for i in b)


def inv(a):
    return tuple(a.index(i) for i in range(3))


def step(v, u):
    return tuple(times(times(inv(u[i]),v[i]),u[(i+1)%len(v)]) for i in range(len(v)))


def check_links():
    pairs = list(product(group,repeat=2))
    # Sum over the entire intermediate circle-link layer for selected noncommuting boundaries.
    count = 0
    for v, u, w in product(pairs[1::12],pairs[2::8],pairs[3::9]):
        t = tuple(times(x,y) for x,y in zip(u,w))
        final = step(v,t)
        for end in pairs:
            direct = int(end == final)
            two = sum(int(mid == step(v,u) and end == step(mid,w)) for mid in pairs)
            assert two == direct
            count += 1
        assert times(*final) == times(times(inv(t[0]),times(*v)),t[0])
    return count


if __name__ == "__main__":
    print(json.dumps({"source_Ward_tests":check_ward(),"endpoint_delta_tests":check_links(),
                      "passed":True},indent=2))


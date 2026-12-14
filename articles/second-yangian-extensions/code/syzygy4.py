"""Verify identities on relation cochains in the free relative bimodule.
All letters denote J = 2 b - Q(g), or g (uppercase), as in table.py.
The mark between the two words carries Sym^3 or the dual Sym^3.
"""

from functools import cache

from identities import ALPH, basis_3, normal, outer, wt
from jsyz import JR
from linear import Q, accum, comb, inc, matrix, null, product, scale, sub, trans
from table import TABLE


def sourceweight(label):
    # S_+, S_- followed by a lowering word
    a, b = ((3, 2), (2, 3))[int(label[0])]
    c, d = wt(label[1:])
    return (a + c, b + d)


def words_of_wt(n, w):
    return ["".join(s) for s in product(ALPH, repeat=n) if wt("".join(s)) == w]


def rel_normalized():
    return {r: {w: (4 * t if w.isupper() else t) for w, t in f.items()} for r, f in JR.items()}


JREL = rel_normalized()


@cache
def reductions(n, weight):
    """Forward reductions of J words of fixed weight. Keep every correction."""
    P = {}
    for r, q in JREL.items():
        w = wt(next(iter(q)))
        residual = tuple(a - b for a, b in zip(weight, w))
        for u in words_of_wt(n - 2, residual):
            for i in range(n - 1):
                z = outer(u[:i], q, u[i:])
                while z:
                    k = min(z, key=lambda s: (-sum(a.islower() for a in s), s))
                    if not k.islower() or len(k) < n:
                        assert not reducepoly(z)
                        break
                    if k not in P:
                        P[k] = scale(Q(1, z[k]), z)
                        break
                    accum(z, -z[k], P[k])
    return P


@cache
def rewrite_j(w):
    n = sum(c.islower() for c in w)
    assert w[:n].islower() and not w[n:].islower() or n == 0
    if n < 2:
        return {w: 1}
    if len(w) > n:
        return outer("", rewrite_j(w[:n]), w[n:])
    T = reductions(n, wt(w))
    if w not in T:
        return {w: 1}
    patch = T[w]
    return reducepoly({k: -v for k, v in patch.items() if k != w})


def reducepoly(z):
    out = {}
    for w, t in z.items():
        accum(out, t, rewrite_j(w))
    return out


@cache
def act_r(a, label):
    m, k = label
    p = list(k)
    ans = {}
    matrix = basis_3()[a.lower()]
    if m == 1:
        matrix = scale(-1, trans(matrix))
    for (i, j), x in matrix.items():
        t = p.count(j)
        if not t:
            continue
        v = p.copy()
        v.remove(j)
        v.append(i)
        inc(ans, (m, tuple(sorted(v))), t * x)
    return ans


def desc(label):
    m = int(label[0])
    v = {(m, (m * 2,) * 3): 1}
    for a in label[1:]:
        v = comb([act_r(a, k) for k in v], v.values())
    return v


def through(g, r, s):
    # g is an already ordered string of Lie letters to move past the marker.
    if not g:
        return {(r, s): 1}
    out = {}
    for (label, w), t in through(g[1:], r, s).items():
        for x, c in act_r(g[0], label).items():
            inc(out, (x, w), t * c)
        for y, b in normal(g[0] + w).items():
            inc(out, (label, y), t * b)
    return out


def operate(z, u, v):
    """Multiply by u at left, v at right and push all Lie letters past the mark."""
    ans = {}
    for (l, r, s), x in z.items():
        for w, t in normal(u + l).items():
            n = sum(i.islower() for i in w)
            for (p, y), q in through(w[n:], r, s).items():
                for m, c in normal(y + v).items():
                    inc(ans, (w[:n], p, m), x * t * q * c)
    return ans


def act(x, z):
    return sub(operate(z, x, ""), operate(z, "", x))


def reducebimod(z):
    out = {}
    for (l, r, s), x in z.items():
        for w, t in rewrite_j(l).items():
            n = sum(i.islower() for i in w)
            for (p, y), q in through(w[n:], r, s).items():
                for m, c in rewrite_j(y).items():
                    inc(out, (w[:n], p, m), x * t * q * c)
    return out


@cache
def marked(label):
    ans = {}
    for w, r, c in TABLE[int(label[0])]:
        a = {("", k, ""): v for k, v in desc(r).items()}
        if w.isupper():
            a = operate(a, "", w)
        else:
            for k in reversed(w):
                a = act(k, a)
        accum(ans, c, a)
    for k in label[1:]:
        ans = act(k, ans)
    return ans


def weightmark(k):
    m, r = k

    def v(i):
        return (
            (Q(2, 3), Q(1, 3))
            if i == 0
            else (Q(-1, 3), Q(1, 3))
            if i == 1
            else (Q(-1, 3), Q(-2, 3))
        )

    return tuple((-1) ** m * sum(v(i)[j] for i in r) for j in range(2))


def outwt(k):
    l, r, w = k
    v = wt(l + w)
    a = weightmark(r)
    return tuple(x + y for x, y in zip(v, a))


def s_33():
    return [("b", "0", 4), ("e", "0D", -1), ("a", "1", -4), ("e", "1C", -1)]


def test_col(w, r):
    a = marked(r)
    if w.isupper():
        a = operate(a, "", w)
    else:
        for k in reversed(w):
            a = act(k, a)
    return a


def test_identity(L):
    y = {}
    for w, r, c in L:
        accum(y, c, test_col(w, r))
    assert len(set(map(outwt, y))) <= 1
    z = reducebimod(y)
    return len(y), z


def s6cols():
    # DCC is proportional to CDC, use CDC.
    labels = ["0", "0D", "0C", "0CD", "0DC", "0CDC"]
    for a in labels:
        i, j = sourceweight(a)
        v = (4 - i, 2 - j)
        for l in words_of_wt(2, v):
            yield l, a
        for n in range(3):
            for t in words_of_wt(n, v):
                if tuple(t) == tuple(sorted(t)):
                    yield t.upper(), a


def find6():
    keys = list(s6cols())
    A = matrix([reducebimod(test_col(w, r)) for w, r in keys])
    k = null(A)
    return keys, A, k

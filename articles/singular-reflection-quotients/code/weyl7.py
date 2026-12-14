"""RTT and full RE in a Weyl algebra, without cutting off the Fock space.
Q_i precedes P_i in each normal monomial. [P_i,Q_j] = delta_ij.
Exponents on u,v may be negative. No noncommutative term is commuted by fiat.
"""

from itertools import product
from functools import cache
from collections import defaultdict, Counter
from exterior import plus, scale


def term(a=0, b=0, q=(), p=(), c=1):
    return {(a, b, q, p): c} if c else {}


one = term()


@cache
def normal(p, q):
    if not p or not q:
        return {(q, p): 1}
    i = p[0]
    res = defaultdict(int)
    for (u, v), c in normal(p[1:], q).items():
        res[u, tuple(sorted(v + (i,)))] += c
        if i in u:
            z = list(u)
            z.remove(i)
            res[tuple(z), v] += c * u.count(i)
    return dict(res)


def mul(a, b):
    res = defaultdict(int)
    for (u, v, q, p), i in a.items():
        for (x, y, c, d), j in b.items():
            for (t, w), k in normal(p, c).items():
                res[u + x, v + y, tuple(sorted(q + t)), tuple(sorted(w + d))] += i * j * k
    return {k: x for k, x in res.items() if x}


def matrix(A):
    return {k: x for k, y in A.items() if (x := plus(*y))}


def mm(*terms):
    z = terms[0]
    for B in terms[1:]:
        c = defaultdict(list)
        for (i, k), a in z.items():
            for (h, j), b in B.items():
                if k == h:
                    c[i, j].append(mul(a, b))
        z = matrix(c)
    return z


def eye(n):
    return {(i, i): one for i in range(n)}


def matadd(A, B):
    return matrix({k: [A.get(k, {}), B.get(k, {})] for k in A.keys() | B.keys()})


def ms(c, A):
    return {k: scale(c, v) for k, v in A.items()}


def bar(A):
    return {
        k: {(a, b, q, p): ((-1 if a % 2 else 1) * x) for (a, b, q, p), x in M.items()}
        for k, M in A.items()
    }


def view(A):
    return {k: {(b, a, q, p): x for (a, b, q, p), x in M.items()} for k, M in A.items()}


def validate(A, n, rtt=False):
    B = view(A)
    X = mm(A, B)
    Y = mm(B, A)

    @cache
    def ab(i, j, k, l):
        return mul(A.get((i, j), {}), B.get((k, l), {}))

    @cache
    def ba(i, j, k, l):
        return mul(B.get((i, j), {}), A.get((k, l), {}))

    for i, j, k, l in product(range(n), repeat=4):
        m = plus(ab(i, j, k, l), scale(-1, ba(k, l, i, j)))
        p = plus(ab(k, j, i, l), scale(-1, ba(k, j, i, l)))
        if rtt:
            err = plus(mul(plus(term(1), term(0, 1, c=-1)), m), p)
        else:
            r = plus(
                X.get((i, l), {}) if k == j else {}, scale(-1, Y.get((k, j), {})) if i == l else {}
            )
            s = plus(X.get((k, l), {}), scale(-1, Y.get((k, l), {}))) if i == j else {}
            err = plus(
                mul(plus(term(2), term(0, 2, c=-1)), m),
                mul(plus(term(1), term(0, 1)), p),
                mul(plus(term(1), term(0, 1, c=-1)), r),
                s,
            )
        if err:
            raise AssertionError((i, j, k, l, len(err), list(err.items())[:3]))
    return n**4


def test(p, m, kind):
    assert m >= 2
    n = 2 * p + m
    w = p + m
    U = {(i, w + a): term(p=(i * p + a,)) for i in range(w) for a in range(p)}
    V = {(w + a, i): term(q=(i * p + a,)) for i in range(w) for a in range(p)}
    D = {(i, i): term(0 if i < w else -1) for i in range(n)}
    E = {(i, i): term(0 if i < w else 1) for i in range(n)}
    L = mm(matadd(eye(n), U), D, matadd(eye(n), V))
    R = mm(matadd(eye(n), ms(-1, V)), E, matadd(eye(n), ms(-1, U)))
    assert mm(L, R) == mm(R, L) == eye(n)
    r0 = validate(L, n, True)
    if kind == "sign":
        K = {(i, i): (-1 if i % 2 else 1) for i in range(m)}
        c = 1
    elif kind == "scalar":
        K = {(i, i): 1 for i in range(m)}
        c = 1
    elif kind == "nilpotent":
        K = {(i, m - m // 2 + i): 1 for i in range(m // 2)}
        c = 0
    else:
        raise ValueError(kind)
    H = {(i, w + i): term(-1, c=-1) for i in range(p)}
    H.update({(p + i, p + j): term(-1, c=v) for (i, j), v in K.items()})
    if c:
        H.update({(w + i, i): term(-1, c=-c) for i in range(p)})
    beta = 3
    H = matadd(H, {(i, i): term(-2, c=beta) for i in range(n)})
    T = mm(L, H, bar(R))
    z = plus(term(-2, c=-c), term(-4, c=beta**2))
    assert mm(T, bar(T)) == {(i, i): z for i in range(n)}

    def rho(i):
        return 1 if i < p else 0 if i < w else -1

    def select(j):
        return {
            (a, b): {(q, r): t for (u, v, q, r), t in A.items() if u == -j}
            for (a, b), A in T.items()
            if any(u == -j for (u, v, q, r) in A)
        }

    assert select(0) == {(i, w + i): {((), ()): 1} for i in range(p)}
    assert {(i - p, j - p): s for (i, j), s in select(1).items() if p <= i < w and p <= j < w} == {
        k: {((), ()): x} for k, x in K.items()
    }
    wt = Counter()
    for (i, j), A in T.items():
        for (u, v, q, r), z0 in A.items():
            assert u <= 0 and v == 0
            d = sum(1 - rho(k // p) for k in q) + sum(1 + rho(k // p) for k in r)
            gap = 2 * (-u - 1) + rho(i) - rho(j) - d
            assert gap >= 0 and gap % 2 == 0
            wt[gap] += 1
    # A mistaken inverse at u in place of -u violates the end-to-end check.
    wrong = mm(L, H, R)
    negative = None
    try:
        validate(wrong, n)
    except AssertionError as ex:
        negative = ex.args[0]
    assert negative
    return dict(
        n=n,
        p=p,
        m=m,
        type=kind,
        RTT=r0,
        reflection=validate(T, n),
        weights=dict(wt),
        wrong_inverse=negative,
    )

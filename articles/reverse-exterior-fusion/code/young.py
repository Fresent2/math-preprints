"""Young evaluation modules over Q and exact row operations.
All matrix keys are zero based. The standard tableau is read by rows.
Only Python integers and fractions or SymPy exact domains are used.
"""

from exterior import *
from fractions import Fraction as Fr
from itertools import product
import sympy as sp
from math import factorial, lcm, gcd


def nz(x):
    return x.numerator if x.denominator == 1 else x


def factor(y):
    a = lcm(*(z.denominator for z in y.values()))
    out = {i: int(z * a) for i, z in y.items() if z}
    if not out:
        return {}
    g = gcd(*out.values())
    if out[min(out)] < 0:
        g = -g
    return {i: t // g for i, t in out.items()}


def elim(rows, size):
    """Sparse exact forward elimination. Pivot rows can be replayed in order."""
    p = {}
    ind = []
    for k, row in enumerate(rows):
        y = dict(row)
        while y:
            i = min(y)
            if i not in p:
                a = y.pop(i)
                p[i] = {j: nz(Fr(t, a)) for j, t in y.items() if t}
                ind.append(k)
                break
            a = y.pop(i)
            for j, t in p[i].items():
                z = y.get(j, 0) - a * t
                if z:
                    y[j] = z
                else:
                    y.pop(j, None)
    null = []
    for j in sorted(set(range(size)) - set(p)):
        v = {j: 1}
        for k in sorted(p, reverse=True):
            z = -sum(v.get(a, 0) * t for a, t in p[k].items())
            if z:
                v[k] = z
        null.append(factor(v))
    return null, ind, list(p)


def addto(x, i, t=1):
    y = x.get(i, 0) + t
    if y:
        x[i] = y
    else:
        x.pop(i, None)


def digits(n, a):
    p = 0
    for i in a:
        p = p * n + i
    return p


def word(n, k, a):
    return tuple((a // (n**j)) % n for j in range(k - 1, -1, -1))


def contents(lam):
    return [j - i for i, r in enumerate(lam) for j in range(r)]


def addable(n, lam):
    a = list(lam) + [0] * (n - len(lam))
    return [r - i for i, r in enumerate(a) if i == 0 or a[i - 1] > r]


def tableau_filter(n, lam):
    """The Jucys--Murphy expression as a sequence of integer factors."""
    shape = [0] * n
    seq = []
    k = 0
    for i, r in enumerate(lam):
        for j in range(r):
            for c in addable(n, shape):
                if c != j - i:
                    seq.append((k, c))
            shape[i] += 1
            k += 1
    return seq


def trans(a, i, j):
    y = list(a)
    y[i], y[j] = y[j], y[i]
    return tuple(y)


def filter_word(a, seq):
    m = {a: 1}
    for j, c in seq:
        y = {}
        for b, t in m.items():
            addto(y, b, -c * t)
            for i in range(j):
                addto(y, trans(b, i, j), t)
        m = y
    return m


def weyl(n, lam):
    a = list(lam) + [0] * (n - len(lam))
    res = Fr(1)
    for i, j in combinations(range(n), 2):
        res *= Fr(a[i] - a[j] + j - i, j - i)
    assert res.denominator == 1
    return int(res)


def rows_dict(M):
    a = defaultdict(dict)
    for (i, j), t in M.items():
        a[i][j] = t
    return a


def lin(M, v):
    return plus(*(scale(t, M[i]) for i, t in v.items()))


@cache
def model(n, lam):
    k = sum(lam)
    seq = tableau_filter(n, lam)
    cols = {}
    for a in product(range(n), repeat=k):
        if max(a.count(i) for i in set(a)) > lam[0]:
            continue
        y = filter_word(a, seq)
        while y:
            j = min(y)
            if j not in cols:
                z = y[j]
                cols[j] = {i: nz(Fr(t, z)) for i, t in y.items()}
                break
            c = y[j]
            for i, t in cols[j].items():
                addto(y, i, -c * t)
    keys = sorted(cols)
    assert len(keys) == weyl(n, lam), (n, lam, len(keys))
    for c in reversed(keys):
        y = cols[c]
        for j in sorted(set(y) & set(keys) - {c}):
            if j in y:
                z = y[j]
                for i, t in cols[j].items():
                    addto(y, i, -z * t)
    ix = {a: i for i, a in enumerate(keys)}
    E = {(digits(n, a), j): z for j, c in enumerate(keys) for a, z in cols[c].items()}
    L = {(i, digits(n, a)): 1 for i, a in enumerate(keys)}
    assert mul(L, E) == ident(len(keys))
    A = {(u, v): {} for u in range(n) for v in range(n)}
    for j, c in enumerate(keys):
        for a, t in cols[c].items():
            for h, v in enumerate(a):
                for u in range(n):
                    b = a[:h] + (u,) + a[h + 1 :]
                    if b in ix:
                        addto(A[u, v], (ix[b], j), t)
    for i in range(n):
        for j in range(n):
            if i != j:
                a, b = A[i, j], A[j, i]
                assert plus(mul(a, b), scale(-1, mul(b, a))) == plus(A[i, i], scale(-1, A[j, j]))
    return dict(n=n, k=k, dim=len(keys), lam=lam, E=E, L=L, A=A, keys=keys, cs=contents(lam))


def comm(a, b):
    return plus(mul(a, b), scale(-1, mul(b, a)))


def flat(m, d):
    return {i * d + j: z for (i, j), z in m.items() if z}


def unflat(m, d):
    return {divmod(i, d): z for i, z in m.items() if z}


def liecomm(gens, d):
    vec = []
    I = ident(d)
    for X in gens:
        op = plus(kron(X, I, d), scale(-1, kron(I, tr(X), d)))
        vec.extend(rows_dict(op).values())
    V, ind, p = elim(vec, d * d)
    return [unflat(v, d) for v in V], ind, p


def Cmat(D):
    A = D["A"]
    d = D["dim"]
    return plus(*(kron({(i, j): 1}, G, d) for (j, i), G in A.items()))


def commJ(M, d, n, r):
    J = kron({(i, n - r + i): 1 for i in range(r)}, ident(d), d)
    return comm(J, M)


def graded(D, r, verbose=False):
    n = D["n"]
    d = D["dim"]
    k = D["k"]
    C = Cmat(D)
    J = kron({(i, n - r + i): 1 for i in range(r)}, ident(d), d)
    L = plus(mul(J, C), mul(C, J))
    gens = defaultdict(dict)
    for (i, j), t in L.items():
        gens[i // d, j // d][i % d, j % d] = t
    H, rows, piv = liecomm([gens[i] for i in sorted(gens)], d)
    w = [sum(a < r for a in t) for t in D["keys"]]
    sub = defaultdict(list)
    for M in H:
        deg = {w[i] - w[j] for i, j in M}
        assert len(deg) == 1
        sub[next(iter(deg))].append(M)
    graded = {}
    for a, Ms in sub.items():
        cols = []
        for M in Ms:
            X = kron(ident(n), M, d)
            assert not comm(L, X)
            A = mul(C, X)
            B = mul(X, C)
            c0 = comm(J, mul(A, C))
            c1 = comm(J, plus(A, B))
            cols.append([c0, c1])
        graded[a] = dict(basis=Ms, maps=cols)
    return dict(piv=piv, rows=rows, H=H, gr=graded, gens=gens)


def pencil(x):
    ms = x["maps"]
    L = len(ms)
    rs = defaultdict(dict)
    for i, (a, b) in enumerate(ms):
        for key, val in a.items():
            rs[key][i] = val
        for key, val in b.items():
            rs[key][i + L] = val
    _, ind, piv = elim(list(rs.values()), 2 * L)
    rows = list(rs.values())
    dr = [rows[k] for k in ind]
    A = sp.Matrix(len(dr), L, lambda i, j: dr[i].get(j, 0))
    B = sp.Matrix(len(dr), L, lambda i, j: dr[i].get(j + L, 0))
    return A, B


v = sp.Symbol("v")


def solvegr(x):
    from sympy.polys.matrices import DomainMatrix
    from sympy.matrices.normalforms import smith_normal_form

    A, B = pencil(x)
    R = A + v * B
    D = smith_normal_form(R, domain=sp.QQ.poly_ring(v))
    diag = [sp.factor(D[i, i]) for i in range(min(D.shape)) if D[i, i]]
    exc = sp.roots(sp.prod(diag), v)
    return dict(
        A=A, B=B, R=R, s=diag, gen=R.nullspace(), fixed={t: R.subs(v, t).nullspace() for t in exc}
    )


def fmat(ms, x):
    return sum(
        (
            c * sp.Matrix(sym_mat(1 + max(max(i, j) for M in ms for i, j in M), M))
            for M, c in zip(ms, x)
            if c
        ),
        sp.zeros(1 + max(max(i, j) for M in ms for i, j in M)),
    )

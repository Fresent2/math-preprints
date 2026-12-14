"""Independent Yangian subquotients and highest weights over Q.
T_ji(z) = delta_ij + g_ij/z + b_ij/(z*(z-s)).
Everything is reconstructed from Young words, without stored matrices.
"""

from young import *
from fusion5 import higher, primitive_poly, uniprod
from dataclasses import dataclass
from collections import Counter
import json
import hashlib
from typing import Any


def canon(x):
    if isinstance(x, dict):
        return {str(i): canon(y) for i, y in sorted(x.items(), key=lambda a: str(a[0]))}
    if isinstance(x, (list, tuple)):
        return [canon(t) for t in x]
    if type(x) in (str, int, float, bool) or x is None:
        return x
    if hasattr(x, "denominator") and x.denominator == 1:
        return int(x)
    return str(x)


def hsh(x):
    return hashlib.sha256(json.dumps(canon(x), sort_keys=True).encode("ascii")).hexdigest()


def vect(m):
    return [[int(i), int(j), str(v)] for (i, j), v in sorted(m.items()) if v]


def unit_entry(M):
    if not M:
        return None
    i, j = min(M)
    return [i, j, str(M[i, j])]


def scalar(M, x):
    return {k: scale(x, A) for k, A in M.items()}


def sm(*M):
    return {k: plus(*(A[k] for A in M)) for k in M[0]}


def asvec(A):
    return {(i, j, x, y): z for (i, j), M in A.items() for (x, y), z in M.items()}


def gsum(ms, x):
    return {ij: plus(*(scale(a, A[ij]) for A, a in zip(ms, x) if a)) for ij in ms[0]}


def generate(G, n, v):
    """Span by lowering, preserving individual weight vectors."""
    vs = []
    refs = {}

    def add(w):
        w = dict(w)
        while w:
            i = min(w)
            if i not in refs:
                refs[i] = factor(w)
                vs.append(refs[i])
                return
            z = Fr(w[i], refs[i][i])
            for j, c in refs[i].items():
                addto(w, j, -z * c)

    add(v)
    p = 0
    while p < len(vs):
        for i in range(n - 1):
            y = {}
            for (a, b), c in G[i + 1, i].items():
                if b in vs[p]:
                    addto(y, a, c * vs[p][b])
            add(y)
        p += 1
    return vs


def cols(Z):
    return {(i, j): v for j, m in enumerate(Z) for i, v in m.items()}


def gather_columns(A, d):
    c = [{} for _ in range(d)]
    for (i, j), v in A.items():
        c[j][i] = v
    return c


def act(A, w):
    return {i: c for (i, j), c in mul(A, {(k, 0): x for k, x in w.items()}).items()}


def inv(A, d):
    return {k: nz(Fr(x)) for k, x in sym_mat(d, A).inv().todok().items() if x}


def weight(G, n, c):
    return tuple(int(G[i, i].get((c, c), 0)) for i in range(n))


def highest(G, n, d):
    eqs = []
    for i in range(n - 1):
        eqs.extend(rows_dict(G[i, i + 1]).values())
    L, _, _ = elim(eqs, d)
    groups = defaultdict(list)
    for w in L:
        weights = {weight(G, n, x) for x in w}
        assert len(weights) == 1
        groups[next(iter(weights))].append(w)
    assert sum(weyl(n, k) * len(W) for k, W in groups.items()) == d
    return groups


@dataclass
class Mod:
    n: int
    d: int
    s: int
    g: dict
    b: dict
    name: str = "unknown"

    def weights(self):
        return [weight(self.g, self.n, i) for i in range(self.d)]

    def label(self):
        w = highest(self.g, self.n, self.d)
        wt = max(w)
        (h,) = w[wt]
        z = sp.Symbol("z")
        ev = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                assert not act(self.b[i, j], h)
            W = act(self.b[i, i], h)
            c = Fr(W.get(min(h), 0), h[min(h)])
            assert W == scale(c, h)
            ev.append(sp.factor(z * (z - self.s) + wt[i] * (z - self.s) + c))
        ps = []
        for x, y in zip(ev, ev[1:]):
            f = sp.cancel(x / y)
            num, den = sp.fraction(f)
            roots = Counter(sp.roots(den, z))
            roots.subtract(sp.roots(num, z))
            # mult_a(f)=m_{a+1}(P)-m_a(P)
            assert all(a.is_Integer for a in roots)
            p = 1
            acc = 0
            if roots:
                for a in range(int(max(roots)), int(min(roots)) - 1, -1):
                    acc += roots[a]
                    assert acc >= 0
                    p *= (z - a) ** int(acc)
            assert sp.cancel(sp.sympify(p).subs(z, z + 1) / p - f) == 0
            ps.append(str(sp.factor(p)))
        return dict(
            dimension=self.d,
            gl=[list(t) for t in sorted(w, reverse=True) for x in w[t]],
            highest=wt,
            numerators=list(map(str, ev)),
            denominator=str(z * (z - self.s)),
            Drinfeld=ps,
        )


def product_module(n, lam, mu, s, rev=False):
    L = model(n, lam)
    M = model(n, mu)
    a, b = L["dim"], M["dim"]
    A = {k: kron(t, ident(b), b) for k, t in L["A"].items()}
    D = {k: kron(ident(a), t, b) for k, t in M["A"].items()}
    U, V = (D, A) if rev else (A, D)
    g = sm(A, D)
    cross = {(i, j): plus(*(mul(U[k, j], V[i, k]) for k in range(n))) for i, j in g}
    return Mod(n, a * b, s, g, sm(cross, scalar(D, s)), str((lam, mu, s))), A, D, cross


def highest_copies(S, T, ad=False):
    """Highest vectors in Hom(T,S) of weight 0 or eps_1-eps_n.
    Both modules have equal scalar for the Lie centre."""
    n = S.n
    rt = tuple(int(ad) * ((i == 0) - (i == n - 1)) for i in range(n))
    W = [
        (i, j)
        for i, u in enumerate(S.weights())
        for j, v in enumerate(T.weights())
        if all(u[k] - v[k] == rt[k] for k in range(n))
    ]
    eqs = defaultdict(dict)
    for i in range(n - 1):
        a = rows_dict(tr(S.g[i, i + 1]))
        b = rows_dict(T.g[i, i + 1])
        for q, (x, y) in enumerate(W):
            for k, l in a[x].items():
                addto(eqs[i, k, y], q, l)
            for k, l in b[y].items():
                addto(eqs[i, x, k], q, -l)
    Y, _, _ = elim(eqs.values(), len(W))
    return [{W[i]: z for i, z in vec.items()} for vec in Y]


def dc(S, T, M):
    return plus(mul(S, M), scale(-1, mul(M, T)))


def inter(S, T, M):
    return {ij: dc(S[ij], T[ij], M) for ij in S}


def ad_maps(S, T):
    n = S.n

    def op(i, j, X):
        return dc(S.g[i, j], T.g[i, j], X)

    H = highest_copies(S, T, True)
    ms = []
    for e in H:
        M = {(0, n - 1): e}
        for i in range(1, n - 1):
            M[i, n - 1] = op(i, i - 1, M[i - 1, n - 1])
        for i in range(n - 1):
            for j in reversed(range(i + 1, n - 1)):
                M[i, j] = scale(-1, op(j + 1, j, M[i, j + 1]))
        D = {}
        for i, j in combinations(range(n), 2):
            D[i, j] = scale(-1, op(j, i, M[i, j]))
            M[j, i] = scale(Fr(1, 2), op(j, i, D[i, j]))
        M[0, 0] = scale(Fr(1, n), plus(*(D[0, j] for j in range(1, n))))
        for i in range(1, n):
            M[i, i] = plus(M[0, 0], scale(-1, D[0, i]))
        for k, l in [(j, j + 1) for j in range(n - 1)] + [(j + 1, j) for j in range(n - 1)]:
            for i, j in M:
                assert op(k, l, M[i, j]) == plus(
                    M[k, j] if l == i else {}, scale(-1, M[i, l]) if k == j else {}
                )
        ms.append(M)
    return ms


def restrict(A, L, R):
    return {k: mul(L, mul(X, R)) for k, X in A.items()}


def isolate(A, idx):
    rev = {j: i for i, j in enumerate(idx)}
    return {
        k: {(rev[i], rev[j]): x for (i, j), x in M.items() if i in rev and j in rev}
        for k, M in A.items()
    }


def subblock(A, idx, jdx):
    r = {j: i for i, j in enumerate(idx)}
    c = {j: i for i, j in enumerate(jdx)}
    return {
        k: {(r[i], c[j]): x for (i, j), x in M.items() if i in r and j in c} for k, M in A.items()
    }


def split(M, highest_groups):
    ordered = []
    parts = []
    parttypes = []
    indices = []
    for group in highest_groups:
        start = len(ordered)
        types = []
        for w in group:
            vs = generate(M.g, M.n, w)
            wt = weight(M.g, M.n, min(w))
            assert len(vs) == weyl(M.n, wt)
            types.append(list(range(len(ordered), len(ordered) + len(vs))))
            ordered.extend(vs)
        parttypes.append(types)
        indices.append(list(range(start, len(ordered))))
    E = cols(ordered)
    d = M.d
    assert len(ordered) == d
    L = inv(E, d)
    assert mul(L, E) == ident(d)
    G = restrict(M.g, L, E)
    B = restrict(M.b, L, E)
    for group, index in zip(highest_groups, indices):
        W = Mod(
            M.n,
            len(index),
            M.s,
            isolate(G, index),
            isolate(B, index),
            "+".join(str(weyl(M.n, weight(M.g, M.n, min(w)))) for w in group),
        )
        parts.append(W)
    # Lie splitting. Verify the triangular rational RTT actions on the flag.
    for j, idx in enumerate(indices):
        for k, jdx in enumerate(indices):
            if j != k:
                assert not any(subblock(G, idx, jdx).values())
            if j > k:
                assert not any(subblock(B, idx, jdx).values()), (j, k, M.name)
    # Check connectedness on every multiplicity-free subquotient.
    edges = []
    for blocks in parttypes:
        ed = [
            (i, j)
            for i in range(len(blocks))
            for j in range(len(blocks))
            if i != j and any(subblock(B, blocks[j], blocks[i]).values())
        ]
        for i in range(len(blocks)):
            at = {i}
            for _ in blocks:
                at.update({y for x, y in ed if x in at})
            assert len(at) == len(blocks)
        edges.append(ed)
    return parts, indices, B, G, E, L, edges


def vector_case(n, lam, s):
    M, A, D, C = product_module(n, (1,), lam, s)
    W = highest(M.g, n, M.d)
    add = list(lam) + [0] * (n - len(lam))
    i = next(i for i in range(n) if (not i or add[i - 1] > add[i]) and add[i] - i == s)
    add[i] += 1
    h = tuple(add)
    return split(M, [[a[0] for k, a in sorted(W.items(), reverse=True) if k != h], [W[h][0]]])


@cache
def adj_R():
    R, g = primitive_poly(higher(3, (2, 1), ident(64)))
    c = R[-1][0, 0]
    R = [scale(Fr(1, c), M) for M in R]
    assert R[-1] == ident(64)
    P = flip(8)
    G = [scale((-1) ** i, mul(P, mul(X, P))) for i, X in enumerate(R)]
    x = sp.Symbol("x")
    scalar0 = sp.Poly((9 - x * x) * (x * x - 1) ** 2, x)
    tmp = [scale(int(scalar0.nth(i)), ident(64)) for i in range(7)]
    assert uniprod(R, G) == tmp and uniprod(G, R) == tmp
    return R, G


def adj_case(s):
    M, A, D, C = product_module(3, (2, 1), (2, 1), s)
    F, G = adj_R()
    W = highest(M.g, 3, 64)
    t = (3, 2, 1)
    f = pval(F, s)
    g = pval(G, s)
    l = next(w for w in (act(g, x) for x in W[t]) if w)
    high = next(x for x in W[t] if act(f, x))
    assert not act(f, l)
    other = [W[k][0] for k in ((2, 2, 2), (4, 1, 1), (3, 3, 0))]
    big = [W[(4, 2, 0)][0]]
    if abs(s) == 1:
        mid = [[w] for w in other]
        low, up = ([l], big + [high]) if s > 0 else (big + [l], [high])
    else:
        mid = []
        low, up = (
            (other[:1] + [l], big + other[1:] + [high])
            if s > 0
            else (big + other[1:] + [l], other[:1] + [high])
        )
    Z = split(M, [low] + mid + [up])
    parts, idx, B, _, E, L, _ = Z
    core = set(idx[0])
    head = set(idx[-1])
    assert {i for i, j in mul(L, g)} == core and {j for i, j in mul(f, E)} == head
    if abs(s) == 1:
        for i in range(1, 4):
            for j in range(1, 4):
                if i != j:
                    assert not any(subblock(B, idx[i], idx[j]).values())
            assert any(subblock(B, idx[0], idx[i]).values()) and any(
                subblock(B, idx[i], idx[4]).values()
            )
    return Z

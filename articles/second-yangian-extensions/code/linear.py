"""Small exact linear algebra. Finite matrices are dictionaries of rational entries.
All indices in code and JSON are zero-based. Multiplication is composition.
"""

import hashlib
import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cached_property
from itertools import product
from pathlib import Path

import sympy as sp

if not __debug__:
    raise RuntimeError("Checks require normal Python without -O")
ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent / "yangian-resonances" / "data" / "certificate.json"
IJ = list(product(range(3), repeat=2))
E, F, H = (0, 1), (1, 2), (0, 2)
LOW = [(1, 0), (2, 1)]
ZERO = (0, 0, 0)
THETA = (1, 0, -1)
RWT = [(2, -1, -1), (1, 1, -2)]
SWT = [(3, -1, -2), (2, 1, -3)]
LABELS = ["A", "O", "C+", "C-", "D"]


def clean(x):
    return x.numerator if x.denominator == 1 else x


def inc(v, k, x):
    y = v.get(k, 0) + x
    if y:
        v[k] = clean(y)
    else:
        v.pop(k, None)


def accum(v, s, w):
    if s:
        for k, t in w.items():
            inc(v, k, s * t)
    return v


def comb(w, c):
    ans = {}
    for a, b in zip(w, c, strict=True):
        accum(ans, clean(Q(b)), a)
    return ans


def add(*args):
    ans = {}
    for x in args:
        accum(ans, 1, x)
    return ans


def sub(x, y):
    return accum(dict(x), -1, y)


def scale(s, x):
    return accum({}, s, x)


def mul(x, y):
    if not x or not y:
        return {}
    left = defaultdict(list)
    for (a, b), z in x.items():
        left[b].append((a, z))
    w = {}
    for (b, c), t in y.items():
        for a, z in left.get(b, ()):
            inc(w, (a, c), z * t)
    return w


def prodmat(*args):
    v = args[0]
    for w in args[1:]:
        v = mul(v, w)
    return v


def bracket(x, y):
    return sub(mul(x, y), mul(y, x))


def unit(n):
    return {(i, i): 1 for i in range(n)}


def trans(x):
    return {(j, i): a for (i, j), a in x.items()}


def dact(g, h, y):
    return sub(mul(g, y), mul(y, h))


def vec(X):
    return {(i, j, r, s): q for (i, j), x in X.items() for (r, s), q in x.items()}


def arrcomb(X, c):
    return {ij: comb([x[ij] for x in X], c) for ij in IJ}


def traceless(X):
    t = scale(Q(1, 3), add(*(X[i, i] for i in range(3))))
    return {(i, j): sub(X[i, j], t) if i == j else X[i, j] for i, j in IJ}


def readmat(U):
    return {(i, j): clean(Q(s)) for i, j, s in U if Q(s)}


def readarr(A):
    return {ij: readmat(A.get("%s,%s" % ij, ())) for ij in IJ}


def writemat(T):
    return [[i, j, str(t)] for (i, j), t in sorted(T.items()) if t]


def writearr(M):
    return {"%s,%s" % ij: writemat(x) for ij, x in sorted(M.items()) if x}


def dense(A):
    return dict(
        shape=list(A.shape), entries=[[str(A[i, j]) for j in range(A.cols)] for i in range(A.rows)]
    )


def unpack(d):
    return sp.Matrix(*d["shape"], lambda i, j: sp.Rational(d["entries"][i][j]))


def writejson(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf8"
    )


def hsh(data):
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    ).hexdigest()


def legacy(s=1):
    assert (
        hashlib.sha256(LEGACY.read_bytes()).hexdigest()
        == "a3ad2636c062f80c7a82235a2f51d3725c4b3922cde47db815b589b1cca6d4d6"
    )
    return json.loads(LEGACY.read_bytes())["models"][str(("W", s))]


def stack(xs, n=None):
    return sp.Matrix.hstack(*xs) if xs else sp.zeros(n, 0)


def null(A):
    return stack(A.nullspace(), A.cols)


def pivots(A):
    return list(A.rref()[1])


def matrix(V, keys=None):
    if keys is None:
        keys = sorted(set().union(*V))
    return sp.Matrix(len(keys), len(V), lambda i, j: V[j].get(keys[i], 0))


def coord(V, W):
    """Coordinates as columns. V independent, W arbitrary list in span."""
    keys = sorted(set().union(*V, *W))
    A = matrix(V, keys)
    B = matrix(W, keys)
    p = pivots(A.T)
    assert len(p) == len(V)
    X = A[p, :].inv() * B[p, :] if p else sp.zeros(0, len(W))
    assert A * X == B, (A.shape, B.shape)
    return X


def rankcert(A):
    P = pivots(A)
    I = pivots(A[:, P].T)
    det = A[I, P].det()
    K = null(A)
    assert det and K.cols + len(P) == A.cols and A * K == sp.zeros(A.rows, K.cols)
    return dict(rank=len(P), rows=I, cols=P, det=str(det), kernel=dense(K))


def basis(V):
    return [V[i] for i in pivots(matrix(V))]


def weight(X, n):
    return [tuple(int(X[k, k].get((i, i), 0)) for k in range(3)) for i in range(n)]


class Module:
    def __init__(self, name, n, g, b):
        self.name, self.n, self.g, self.b = name, n, g, traceless(b)
        self.full = b
        self.w = weight(g, n)
        for k in range(3):
            assert g[k, k] == {(i, i): x[k] for i, x in enumerate(self.w) if x[k]}
        assert all(sum(x) == 6 for x in self.w)

    def shift(self, t, name=None):
        return Module(
            name or f"{self.name}({t})", self.n, self.g, arrcomb([self.b, self.g], [1, t])
        )


def loaded(s=1):
    D = legacy(s)
    ix = list(range(5)) if s == 1 else [4, 1, 2, 3, 0]
    X = [
        Module(k, D["labels"][i]["dimension"], readarr(D["G"][i]), readarr(D["B"][i]))
        for i, k in zip(ix, LABELS)
    ]
    if s == 1:
        arrows = {
            (i, j): readarr(D["Yoneda"]["arrows"][str((i, j))])
            for i, j in product(range(5), repeat=2)
            if str((i, j)) in D["Yoneda"]["arrows"]
        }
    else:
        arrows = {
            (i, j): readarr(
                D["ext"][str((a, b))]["representatives"][0]["numerator_starting_at_two"][0]
            )
            for i, a in enumerate(ix)
            for j, b in enumerate(ix)
            if D["ext"][str((a, b))]["Ext"]
        }
    return X, arrows, D


def highest(S, T, w):
    keys = [
        (i, j)
        for i, u in enumerate(S.w)
        for j, v in enumerate(T.w)
        if tuple(x - y for x, y in zip(u, v)) == w
    ]
    out = []
    for k in keys:
        x = {}
        for a in [E, F]:
            for b, t in dact(S.g[a], T.g[a], {k: 1}).items():
                x[(a, b)] = t
        out.append(x)
    ker = null(matrix(out))
    return [comb([{k: 1} for k in keys], v) for v in ker.columnspace() if v.rows]


def adrep(S, T, u):
    """Recover a full covariant array using a fixed lowering tree."""

    def lo(i, j, v):
        return dact(S.g[i, j], T.g[i, j], v)

    m = {H: u, F: lo(1, 0, u), E: scale(-1, lo(2, 1, u))}
    d1 = scale(-1, lo(1, 0, m[E]))
    d2 = scale(-1, lo(2, 1, m[F]))
    m[0, 0] = comb([d1, d2], [Q(2, 3), Q(1, 3)])
    m[1, 1] = sub(m[0, 0], d1)
    m[2, 2] = sub(m[1, 1], d2)
    m[1, 0] = lo(1, 0, m[0, 0])
    m[2, 1] = lo(2, 1, m[1, 1])
    m[2, 0] = lo(2, 1, m[1, 0])
    return m


def covariant(S, T, m):
    assert not add(*(m[i, i] for i in range(3)))
    for a, b in [E, F] + LOW:
        for i, j in IJ:
            assert dact(S.g[a, b], T.g[a, b], m[i, j]) == sub(
                m[a, j] if b == i else {}, m[i, b] if j == a else {}
            )


def relpair(x, y):
    return [sub(mul(x[a], y[b]), mul(x[b], y[a])) for a, b in [(E, H), (H, F)]]


def pairvec(x):
    return {(k, i, j): z for k, X in enumerate(x) for (i, j), z in X.items()}


def cup(x, y):
    return pairvec(relpair(x, y))


def deriv(S, T, u):
    """Linearization of [a,e]+G_e a-e G_a and [e,b]+G_e b-e G_b."""
    l = relpair(S.b, u)
    r = relpair(u, T.b)
    return pairvec(
        [add(l[k], r[k], sub(mul(S.g[H], u[a]), mul(u[H], T.g[a]))) for k, a in enumerate([E, F])]
    )


def verify_mod(S):
    for i, j in IJ:
        for k, l in IJ:
            assert bracket(S.g[i, j], S.g[k, l]) == sub(
                S.g[i, l] if j == k else {}, S.g[k, j] if i == l else {}
            )
    covariant(S, S, S.b)
    r = relpair(S.b, S.b)
    for k, a in enumerate([E, F]):
        assert not add(r[k], sub(mul(S.g[H], S.b[a]), mul(S.b[H], S.g[a])))


class Pair:
    def __init__(self, S, T):
        self.S, self.T = S, T

    @cached_property
    def c0(self):
        return highest(self.S, self.T, ZERO)

    @cached_property
    def c1(self):
        return [adrep(self.S, self.T, x) for x in highest(self.S, self.T, THETA)]

    @cached_property
    def c2(self):
        return [[x, {}] for x in highest(self.S, self.T, RWT[0])] + [
            [{}, x] for x in highest(self.S, self.T, RWT[1])
        ]

    @cached_property
    def c3(self):
        return [[x, {}] for x in highest(self.S, self.T, SWT[0])] + [
            [{}, x] for x in highest(self.S, self.T, SWT[1])
        ]

    @cached_property
    def d0(self):
        return self.one([{a: dact(self.S.b[a], self.T.b[a], x) for a in IJ} for x in self.c0])

    @cached_property
    def d1(self):
        return self.two([deriv(self.S, self.T, u) for u in self.c1])

    def one(self, z):
        return coord(list(map(vec, self.c1)), list(map(vec, z)))

    def two(self, z):
        return coord(list(map(pairvec, self.c2)), z)

    def three(self, z):
        return coord(list(map(pairvec, self.c3)), z)

    def b1(self):
        v = pivots(self.d0.row_join(null(self.d1)))
        return [
            arrcomb(self.c1, null(self.d1)[:, j - self.d0.cols]) for j in v if j >= self.d0.cols
        ]

    def check(self):
        for x in self.c1:
            covariant(self.S, self.T, x)
        assert (self.d1 * self.d0).is_zero_matrix
        return [
            len(self.c0),
            len(self.c1),
            len(self.c2),
            len(self.c3),
            self.d0.rank(),
            self.d1.rank(),
            len(self.b1()),
            len(self.c2) - self.d1.rank(),
        ]


if __name__ == "__main__":
    X, A, D = loaded()
    for S in X:
        verify_mod(S)
    for i, j in [(1, 1), (4, 0), (0, 0), (2, 3)] + list(product(range(5), repeat=2)):
        p = Pair(X[i], X[j])
        x = p.check()
        mid = [m for m in range(5) if (i, m) in A and (m, j) in A]
        cu = p.two([cup(A[i, m], A[m, j]) for m in mid])
        v = p.d1.row_join(cu).rank() - p.d1.rank()
        assert v == D["Yoneda"]["ranks"][i][j] and x[-2] == D["matrix"][i][j]
        print(p.S.name, p.T.name, x, "P", v, "gap", x[-1] - v, flush=True)

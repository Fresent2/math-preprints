"""Independent model over Q from traceless 3 by 3 matrices.
No stored representation is required for construction. SymPy sparse matrices.
"""

from functools import lru_cache
from itertools import product

import sympy as s

if not __debug__:
    raise RuntimeError("assertions required")
Z = s.SparseMatrix.zeros
I = s.SparseMatrix.eye
M = s.SparseMatrix
Q = s.Rational
pairs = list(product(range(3), repeat=2))
U = (0, 1)
V = (1, 2)
W = (0, 2)
D = (1, 0)
C = (2, 1)
roots = [U, V, D, C]
diag = [(j, j) for j in range(3)]
e = {ij: M(3, 3, {ij: 1}) for ij in pairs}
basis8 = [e[W], e[U], e[V], e[0, 0] - e[1, 1], e[1, 1] - e[2, 2], e[D], e[C], e[2, 0]]
BASIS = ["e", "a", "b", "h", "k", "d", "c", "f"]
t3 = (1, 0, -1)
R3 = [(2, -1, -1), (1, 1, -2)]
zero = (0, 0, 0)
order = ["A", "O", "C+", "C-", "D"]
center = (2, 2, 2)


def wsub(a, b):
    return tuple(i - j for i, j in zip(a, b))


def wadd(a, b):
    return tuple(i + j for i, j in zip(a, b))


def ms(x):
    return [[int(i), int(j), str(a)] for i, j, a in x.row_list()]


def dump(X):
    return {f"{i},{j}": ms(A) for (i, j), A in X.items() if A.nnz()}


def smat(n, r, c=()):
    return M.hstack(*c) if c else Z(n, r)


def ker(B):
    return smat(B.cols, 0, B.nullspace())


def rk(B):
    return B.to_DM().rank()


def coords(Y):
    assert s.trace(Y) == 0
    return M([Y[W], Y[U], Y[V], Y[0, 0], -Y[2, 2], Y[D], Y[C], Y[2, 0]])


def lie8():
    return {
        ij: M.hstack(*(coords(x * z - z * x + z * int(ij[0] == ij[1])) for z in basis8))
        for ij, x in e.items()
    }


def kron(A, B):
    return M(s.kronecker_product(A, B))


@lru_cache(maxsize=1)
def tensorbase():
    G = lie8()
    A = {k: kron(x, I(8)) for k, x in G.items()}
    B = {k: kron(I(8), x) for k, x in G.items()}
    T = {k: A[k] + B[k] for k in A}
    K = {(i, j): sum((A[l, j] * B[i, l] for l in range(3)), Z(64, 64)) for i, j in pairs}
    return T, B, K


def weights(G):
    return [tuple(int(G[k, k][i, i]) for k in range(3)) for i in range(G[0, 0].rows)]


def select(G, w):
    return [i for i, t in enumerate(weights(G)) if t == w]


def highest(G, w):
    ids = select(G, w)
    H = ker(G[U][:, ids].col_join(G[V][:, ids]))
    return I(64)[:, ids] * H


def block(G, v):
    """A fixed basis of lowering words from a highest vector."""
    out = [v]
    i = 0
    tags = [""]
    while i < len(out):
        for r in [C, D]:
            u = G[r] * out[i]
            if u.nnz() and rk(M.hstack(*out, u)) > len(out):
                out.append(u)
                tags.append(tags[i] + ("c" if r == C else "d"))
        i += 1
    return M.hstack(*out), tags


def split_at(g, groups):
    return [[g[x, y] for y in groups] for x in groups]


def tr0(A):
    x = sum((A[k] for k in diag), Z(A[U].rows, A[U].cols)) / 3
    return {k: v - x if k in diag else v for k, v in A.items()}


class Mod:
    def __init__(self, G, B):
        self.G = G
        self.B = B
        self.g = tr0(G)
        self.b = tr0(B)
        self.weights = weights(G)
        self.n = G[U].rows
        assert all(sum(v) == 6 for v in self.weights)
        for k in range(3):
            assert self.G[k, k] == s.diag(*[v[k] for v in self.weights])

    def shifted(self, t):
        return Mod(self.G, {a: self.B[a] + t * self.G[a] for a in pairs})


def construct(sign):
    G, Y, K = tensorbase()
    B = {k: K[k] + sign * Y[k] for k in K}
    H = highest(G, (3, 2, 1))
    assert H.cols == 2
    ws = [(2, 2, 2), (4, 1, 1), (3, 3, 0), (4, 2, 0)]
    mid = [highest(G, w) for w in ws]
    assert all(w.cols == 1 for w in mid)
    # At +1 pick the adjoint highest solution killed by all raising modes.
    # At -1 project B_31(e_13 tensor e_13) to the adjoint isotypic component.
    inner = [block(G, t) for t in mid]
    if sign == 1:
        ker0 = ker(M.vstack(*(B[k] * H for k in [U, V, W])))
        assert ker0.cols == 1
        l = H * ker0
    else:
        aux = M.hstack(*[m[0] for m in inner], H)
        keys = select(G, (3, 2, 1))
        p = [j for j in range(aux.cols) if aux[keys, j].nnz()]
        low = (aux[keys, p].inv() * (B[2, 0] * mid[3])[keys, :])[-2:, :]
        l = H * low
        assert l.nnz()
    l = l / l[min(l.todok())]
    u = next(H[:, j] for j in range(2) if rk(l.row_join(H[:, j])) == 2)
    vA, vD = (l, u) if sign == 1 else (u, l)
    A, B8 = block(G, vA), block(G, vD)
    blocks = [A, *inner[:3], inner[3], B8]
    mat = M.hstack(*[m for m, _ in blocks])
    assert mat.shape == (64, 64)
    F = M(mat.inv())
    assert F * mat == I(64)
    g = {k: F * x * mat for k, x in G.items()}
    b = {k: F * x * mat for k, x in B.items()}
    idx = [list(range(i, j)) for i, j in zip([0, 8, 9, 19, 29], [8, 9, 19, 29, 64])]
    mods = []
    ar = {}
    for i in range(5):
        for j in range(5):
            U0 = {a: g[a][idx[i], idx[j]] for a in pairs}
            Z0 = {a: b[a][idx[i], idx[j]] for a in pairs}
            if i == j:
                mods.append(Mod(U0, Z0))
                continue
            assert not any(m.nnz() for m in U0.values())
            nonzero = any(m.nnz() for m in Z0.values())
            if not nonzero:
                continue
            assert (j - i) * sign > 0 and (i in [0, 4] or j in [0, 4])
            if {i, j} != {0, 4}:
                ar[i, j] = Z0
    assert len(ar) == 6
    assert any(x[:27, 27:].nnz() for x in mods[4].B.values()) and any(
        x[27:, :27].nnz() for x in mods[4].B.values()
    )
    proof = dict(
        change_of_basis=ms(mat),
        tags=[t for _, t in blocks],
        highest_vectors=[ms(m[:, 0]) for m, _ in blocks],
        adjoint_basis=ms(H),
        actual_edges=sorted(list(k) for k in ar),
    )
    return mods, ar, proof


def show(t):
    return [(BASIS[i // 8] + BASIS[i % 8], str(c)) for i, j, c in t.row_list()]


def flat(x):
    return x.reshape(x.rows * x.cols, 1)


def cv(x):
    return M.vstack(*(flat(m) for m in x))


def val(X, Y):
    return [X[a] * Y[b] - X[b] * Y[a] for a, b in [(U, W), (W, V)]]


def addvec(*xs):
    return [sum((x[j] for x in xs), Z(*xs[0][j].shape)) for j in range(len(xs[0]))]


def dR(S, T, x):
    return addvec(val(S.B, x), val(x, T.B), [S.G[W] * x[a] - x[W] * T.G[a] for a in (U, V)])


def ratio(x, y):
    k = min(y.todok())
    c = x[k] / y[k]
    assert x == c * y
    return c


def atboth():
    x, f, ex = construct(1)
    y, r, ey = construct(-1)
    L = [I(u.n) for u in x]
    L[4] = M.diag(I(27), -Q(16, 9) * I(8))
    R = [m.inv() for m in L]
    for i in range(5):
        assert x[i].G == y[i].G
        for a in pairs:
            assert (x[i].B[a] - x[i].G[a]) * L[i] == L[i] * y[i].B[a]
    arrows = dict(f)
    for (i, j), a in r.items():
        arrows[i, j] = {p: L[i] * a[p] * R[j] for p in pairs}
    quot = {
        (i, k): ratio(cv(val(arrows[i, 0], arrows[0, k])), cv(val(arrows[i, 4], arrows[4, k])))
        for i, k in product([1, 2, 3], repeat=2)
        if i != k
    }
    a = [0, 2, 1, 1]
    b = [0, Q(9, 16), Q(9, 8), Q(9, 8)]
    assert all(a[i] * quot[i, j] + b[j] == 0 for i, j in quot)
    assert len({a[i] * b[i] for i in [1, 2, 3]}) == 1
    c = [list(map(str, x[1:])) for x in (a, b)]
    for i in (1, 2, 3):
        arrows[i, 0] = {k: a[i] * m for k, m in arrows[i, 0].items()}
        arrows[4, i] = {k: b[i] * m for k, m in arrows[4, i].items()}
    for i in (0, 2, 3, 4):
        arrows[i, i] = x[i].g
    other = {(i, j): {p: R[i] * a[p] * L[j] for p in pairs} for (i, j), a in arrows.items()}
    return (
        x,
        y,
        arrows,
        other,
        dict(plus=ex, minus=ey, opposite_factor=str(c), intertwiners=[ms(u) for u in L]),
    )

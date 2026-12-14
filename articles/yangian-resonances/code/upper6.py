"""An independent upper bound from level two alone and Yoneda obstructions."""

from eval6 import *


def bracket(M, i, j, k, l):
    return plus(M[i, l] if j == k else {}, scale(-1, M[k, j]) if i == l else {})


def first(S, T, A, Y, i, j, k, l):
    return plus(
        dc(S.b[i, j], T.b[i, j], A[k, l]),
        scale(-1, dc(S.b[k, l], T.b[k, l], A[i, j])),
        mul(S.g[i, l], A[k, j]),
        scale(-1, mul(A[i, l], T.g[k, j])),
        scale(-1, bracket(Y, i, j, k, l)),
    )


def ker_rank(rows, d):
    ns, ids, _ = elim(rows, d)
    return [rows[j] for j in ids], ns


def rank(rows):
    return len(elim(rows, 0)[1])


def upper(S, T, paths=(), keep=False):
    """Columns Z2, traceless Z3, coefficients of products.
    Keep exact independent rows with their original indices."""
    H = highest_copies(S, T)
    n = S.n
    M = ad_maps(S, T)
    C = [asvec(inter(S.b, T.b, X)) for X in H]
    m = len(M)
    b = rank(C)
    assert b == len(H) - int(S is T)
    g0 = {k: {} for k in S.g}
    rows = []
    keys = []
    blocks = [[x, g0] for x in M] + [[g0, x] for x in M]
    # For highest-root equivariant maps t^3_0 the bracket part is injective.
    nn = 0
    for i, j, k, l in product(range(n), repeat=4):
        A = defaultdict(dict)
        for c, (X, Y) in enumerate(blocks):
            for q, z in first(S, T, X, Y, i, j, k, l).items():
                A[q][c] = z
        for u, (X, Y) in enumerate(paths):
            for q, z in plus(mul(X[i, j], Y[k, l]), scale(-1, mul(X[k, l], Y[i, j]))).items():
                A[q][2 * m + u] = z
        nn += len(A)
        rows.extend(A.values())
        keys.extend([(i, j, k, l) + q for q in A])
        _, inds, _ = elim(rows, 0)
        rows = [rows[c] for c in inds]
        keys = [keys[c] for c in inds]
    ns, _, _ = elim(rows, 2 * m + len(paths))
    forced = [[a.get(2 * m + j, 0) for j in range(len(paths))] for a in ns]
    proj = [list(map(str, w)) for w in sp.Matrix(forced).rowspace()] if paths and ns else []
    unforced = len(ns) - len(proj)
    info = dict(
        ad=m,
        gl=len(H),
        cob=b,
        nn=nn,
        upper=unforced - b,
        projection=proj,
        pivots=keys,
        equations=rows,
        kernel=ns,
        ad_basis=hsh(M),
    )
    if keep:
        return info, M, H, C
    return info


def yon(Z):
    M, ix, B, *_ = Z
    paths = [(subblock(B, ix[0], ix[i]), subblock(B, ix[i], ix[-1])) for i in range(1, len(M) - 1)]
    return upper(M[0], M[-1], paths)

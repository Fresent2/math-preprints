"""State-space propagation of the inhomogeneous RTT lifting problem."""

from ext6 import *


def paired(S, T, M, E, paths):
    n = S.n
    g0 = diagblock({}, n)
    m = len(M)
    v = len(E)
    blocks = [[x, g0, g0] for x in M + E] + [[g0, x, g0] for x in M] + [[g0, g0, x] for x in M]
    rows = []
    for i, j, k, l in product(range(n), repeat=4):
        A = defaultdict(dict)
        for c, (X, Y, Z) in enumerate(blocks):
            W = d_psi(S, T, X, Y, Z, i, j, k, l)
            for key, z in W.items():
                A[key][c] = z
        for c, (X, Y) in enumerate(paths):
            for key, z in plus(mul(X[i, j], Y[k, l]), scale(-1, mul(X[k, l], Y[i, j]))).items():
                A[key][len(blocks) + c] = z
        rows.extend(A.values())
        _, ind, _ = elim(rows, 0)
        rows = [rows[q] for q in ind]
    return rowcompress(rows, 3 * m + v + len(paths))


def statepath(S, T, paths):
    M = ad_maps(S, T)
    E = [diagblock(Y, S.n) for Y in tr0(S, T, highest_copies(S, T))]
    P = paired(S, T, M, E, paths)
    m = len(M)
    b = len(E)
    r = len(paths)
    s = S.s
    U = P[:, list(range(m, m + b)) + list(range(2 * m + b, 3 * m + b))]
    H = P[
        :, list(range(m)) + list(range(m + b, 2 * m + b)) + list(range(3 * m + b, 3 * m + b + r))
    ]
    ids = list(U.T.rref()[1])
    assert len(ids) == m + b
    A = -U[ids, :].inv() * H[ids, :] if ids else sp.zeros(0, 2 * m + r)
    Z = H + U * A
    F = A[b:, :].col_join(sp.zeros(m + r, m).row_join(s * sp.eye(m + r)))
    C = sp.eye(2 * m + r)[:m, :].col_join(A[:b, :])
    D = sp.eye(m + r)[:m, :].col_join(sp.eye(m + r))
    R = (C[m:, :] * D).col_join(Z * D)
    K = null(R)
    for q in range(1, F.rows):
        if not K.cols:
            break
        Z = Z * F
        K = K * null(Z * D * K)
    return M, E, F, C, D, K

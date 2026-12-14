"""Exact RTT extensions for simple subquotients with a common two-pole action.
X^1=g, X^p=s^(p-2) b (p>=2), and X^0=the identity auxiliary matrix.
Use the traceless second mode as input. Equal modules are passed by identity.
Actual pole degeneracies, including s=0, are permitted.
"""

from eval6 import *


def tr0(S, T, H):
    if S is not T:
        return H
    ans = []
    for M in H:
        a = Fr(sum(v for (i, j), v in M.items() if i == j), S.d)
        x = plus(M, scale(-a, ident(S.d)))
        if x:
            ans.append(x)
    if not ans:
        return []
    return [ans[i] for i in elim(ans, 0)[1]]


def diagblock(T, n):
    return {(i, j): T if i == j else {} for i, j in product(range(n), repeat=2)}


def bracket(M, i, j, k, l):
    return plus(M[i, l] if j == k else {}, scale(-1, M[k, j]) if i == l else {})


def d_psi(S, T, X, Y, Z, i, j, k, l):
    """Mixed two-pole recurrence from the (1,p) coefficient.
    X = Z_p, Y = s^(p-2) Z_2, Z = Z_{p+1} traceless.
    """
    return plus(
        dc(S.b[i, j], T.b[i, j], X[k, l]),
        scale(-1, dc(S.b[k, l], T.b[k, l], Y[i, j])),
        mul(S.g[i, l], X[k, j]),
        scale(-1, mul(X[i, l], T.g[k, j])),
        scale(-1, bracket(Z, i, j, k, l)),
    )


def rowcompress(rows, d):
    if not rows:
        return sp.zeros(0, d)
    _, ind, _ = elim(rows, 0)
    return sp.Matrix(len(ind), d, lambda i, j: rows[ind[i]].get(j, 0))


def null(Y):
    n = Y.nullspace()
    return sp.Matrix.hstack(*n) if n else sp.zeros(Y.cols, 0)


def krylov(F, c):
    K = c
    while K.cols <= F.rows:
        nxt = F * K[:, -1]
        trial = K.row_join(nxt)
        if trial.rank() == K.cols:
            coeff = K.gauss_jordan_solve(nxt)[0]
            assert K * coeff == nxt
            return K, coeff
        K = trial
    raise RuntimeError("dimension")


def matcombine(ops, z):
    return gsum(ops, [nz(Fr(c)) for c in z])

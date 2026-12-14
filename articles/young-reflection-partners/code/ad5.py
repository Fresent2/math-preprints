from young import *


def adjoint(n):
    lam = (2,) + (1,) * (n - 2)
    D = model(n, lam)
    d = n * n - 1
    assert D["dim"] == d
    E = sp.zeros(n * n, d)
    for (k, i), x in D["E"].items():
        a, *b = word(n, n, k)
        if len(set(b)) == n - 1:
            (c,) = set(range(n)) - set(b)
            E[a * n + c, i] += x * sign(b + [c])
    L = (E.T * E).inv() * E.T
    I = sp.eye(n)

    def action(y):
        return (
            sp.kronecker_product(y, I) - sp.kronecker_product(I, y.T) + sp.trace(y) * sp.eye(n * n)
        )

    for (u, w), A in D["A"].items():
        assert action(sym_mat(n, {(u, w): 1})) * E == E * sym_mat(d, A)
    J = sp.zeros(n)
    J[0, n - 1] = 1

    def outs(X):
        return [J * X, X * J, (J * X).trace() * I, J * X * J]

    M = [
        sp.Matrix.hstack(*(L * outs(E[:, i].reshape(n, n))[j].reshape(n * n, 1) for i in range(d)))
        for j in range(4)
    ]
    Y = sp.Matrix.hstack(*(A.reshape(d * d, 1) for A in M))
    return [A.todok() for A in M]

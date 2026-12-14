"""Second implementation using the adjoint tensor construction and the J table.
This file does not load the previous certificates or the main solver.
"""

import json
from collections import defaultdict
from pathlib import Path

from rebuild import (
    R3,
    C,
    D,
    I,
    M,
    Mod,
    Q,
    U,
    V,
    W,
    Z,
    atboth,
    cv,
    diag,
    dR,
    dump,
    ker,
    lru_cache,
    ms,
    pairs,
    product,
    rk,
    roots,
    s,
    t3,
    tensorbase,
    tr0,
    val,
    wadd,
    wsub,
    zero,
)
from table import TABLE

DIR = Path(__file__).resolve().parents[1]
names = {"a": U, "b": V, "e": W, "c": C, "d": D, "f": (2, 0)}
rootwt = {k: tuple(int(i == k[0]) - int(i == k[1]) for i in range(3)) for k in pairs}


def action(X, Y, Z):
    return X * Z - Z * Y


def ch(S, T):
    m = defaultdict(int)
    for a in S.weights:
        for b in T.weights:
            m[wsub(a, b)] += 1
    from itertools import permutations

    def coeff(l):
        # Weyl alternant using rho=(1,0,-1)
        return sum(
            (-1) ** sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3))
            * m[wsub(wadd(l, t3), tuple(t3[k] for k in p))]
            for p in permutations(range(3))
        )

    return coeff


def hw(S, T, w):
    """Linear equations for the kernel in a prescribed weight space."""
    keys = [
        (i, j) for i, x in enumerate(S.weights) for j, y in enumerate(T.weights) if wsub(x, y) == w
    ]
    blocks = [cv([action(S.g[a], T.g[a], M(S.n, T.n, {k: 1})) for a in [U, V]]) for k in keys]
    if not blocks:
        return []
    x = ker(M.hstack(*blocks))
    return [M(S.n, T.n, {k: x[i, j] for i, k in enumerate(keys) if x[i, j]}) for j in range(x.cols)]


def covariants(S, T):
    """Solve all simple-root intertwining equations on the nine unknowns at once."""
    variables = [
        (u, i, j)
        for u in pairs
        for i, x in enumerate(S.weights)
        for j, y in enumerate(T.weights)
        if wsub(x, y) == rootwt[u]
    ]
    equations = {}

    def insert(label, col, c):
        row = equations.setdefault(label, defaultdict(int))
        row[col] += c

    for ix, ((a, b), i, j) in enumerate(variables):
        if a == b:
            insert(("trace", i, j), ix, 1)
        for k, l in roots:
            for r, _, x in S.G[k, l][:, i].row_list():
                insert((k, l, a, b, r, j), ix, x)
            for _, t, x in T.G[k, l][j, :].row_list():
                insert((k, l, a, b, i, t), ix, -x)
            if a == k:
                insert((k, l, l, b, i, j), ix, -1)
            if b == l:
                insert((k, l, a, k, i, j), ix, 1)
    A = M(
        len(equations),
        len(variables),
        {(k, j): c for k, row in enumerate(equations.values()) for j, c in row.items() if c},
    )
    if not variables:
        return [], [0, 0, 0]
    ns = A.to_DM().nullspace().to_Matrix()
    assert (A * ns.T).is_zero_matrix
    values = []
    for i in range(ns.rows):
        y = {a: Z(S.n, T.n) for a in pairs}
        for j in range(len(variables)):
            a, p, q = variables[j]
            y[a][p, q] = ns[i, j]
        values.append(y)
    return values, [A.rows, A.cols, ns.rows]


def toletters(x):
    return {c: x[k] for c, k in names.items()} | {"h": x[0, 0] - x[1, 1], "k": x[1, 1] - x[2, 2]}


@lru_cache(maxsize=None)
def current(X):
    g = X.g
    Z0 = Z(X.n, X.n)
    q = {(i, j): sum((g[i, k] * g[k, j] for k in range(3)), Z0) for i, j in pairs}
    J = {k: 2 * X.b[k] - a for k, a in tr0(q).items()}
    for a, b in [(U, W), (W, V)]:
        assert (J[a] * J[b] - J[b] * J[a]) == (q[a] * q[b] - q[b] * q[a])
    return toletters(J)


def level(S, T, z):
    """Evaluate the two degree-four identities as nested commutators.
    Also accepts arbitrary upper triangular modules as either endpoint."""
    g, h = toletters(S.g), toletters(T.g)
    X, Y = current(S), current(T)

    def calc(row):
        value = Z(S.n, T.n)
        for w, r, b in row:
            a = z[int(r[0])]
            for k in r[1:]:
                c = k.lower()
                a = action(g[c], h[c], a)
            if w.isupper():
                for c in w.lower():
                    a = a * h[c]
            else:
                for c in w[::-1]:
                    a = action(X[c], Y[c], a)
            value = value + b * a
        return value

    return [calc(row) for row in TABLE]


def one_lift(S, T, x):
    g = {a: M.diag(S.G[a], T.G[a]) for a in pairs}
    b = {a: M.diag(S.B[a], T.B[a]) for a in pairs}
    for a in pairs:
        b[a][: S.n, S.n :] = x[a]
    Y = Mod(g, b)
    current(Y)
    return Y


def zeros(S, T):
    return {k: Z(S.n, T.n) for k in pairs}


def fill(A, B):
    if not A.cols:
        assert B.is_zero_matrix
        return Z(0, B.cols)
    p = A.T.rref()[1]
    u = Z(A.cols, B.cols)
    if p:
        q = A.rref()[1]
        t = A[p, q].inv() * B[p, :]
        for i, j in enumerate(q):
            u[j, :] = t[i, :]
    assert A * u == B
    return u


def lin(V, x, S, T):
    return {a: sum((m[a] * t for m, t in zip(V, x, strict=True)), Z(S.n, T.n)) for a in pairs}


def big(V, n):
    return M.hstack(*(cv(v) for v in V)) if V else Z(n, 0)


def compact(A):
    q = A.T.rref()[1]
    p = A.rref()[1]
    v = A[q, p].det()
    assert v != 0
    return {
        "ncols": A.cols,
        "rank": len(q),
        "row_ids": list(map(int, q)),
        "minor_columns": list(map(int, p)),
        "det": str(v),
        "rows": ms(A[q, :]),
    }


def full12(S, T, X, paths):
    """Stack all 81 mixed equations with independent traceless third mode."""

    def col(a, b, y, z):
        i, j = a
        k, l = b
        return (
            action(S.B[a], T.B[a], y[b])
            - action(S.B[b], T.B[b], y[a])
            + S.G[i, l] * y[k, j]
            - y[i, l] * T.G[k, j]
            - int(j == k) * z[i, l]
            + int(i == l) * z[k, j]
        )

    O = zeros(S, T)
    ix = {}
    for d, (y, z) in enumerate([(x, O) for x in X] + [(O, x) for x in X] + paths):
        for r, (a, b) in enumerate(product(pairs, repeat=2)):
            u = col(a, b, y, z) if d < 2 * len(X) else y[a] * z[b] - y[b] * z[a]
            for i, j, c in u.row_list():
                ix[(r * S.n + i) * T.n + j, d] = c
    B = M(81 * S.n * T.n, 2 * len(X) + len(paths), ix)
    return compact(B[:, : 2 * len(X)]), compact(B)


def certpair(x, ar, i, j, original=True):
    S, T = x[i], x[j]
    N = S.n * T.n
    V, size = covariants(S, T)
    q = ch(S, T)
    R = [[f, Z(S.n, T.n)] for f in hw(S, T, R3[0])] + [[Z(S.n, T.n), f] for f in hw(S, T, R3[1])]
    h = hw(S, T, zero)
    assert (len(h), len(V), len(R)) == (q(zero), q(t3), q(R3[0]) + q(R3[1]))
    lin1 = [dR(S, T, y) for y in V]
    d1 = big(lin1, 2 * N)
    d2 = big([level(S, T, z) for z in R], 2 * N)
    d0 = big([[action(S.B[a], T.B[a], m) for a in pairs] for m in h], 9 * N)
    rr = big(R, 2 * N)
    d1c = fill(rr, d1)
    assert (d2 * d1c).is_zero_matrix
    assert rk(d0) == len(h) - int(i == j)
    if (i, j) in ar:
        assert all(not a.nnz() for a in dR(S, T, ar[i, j]))
        assert rk(d0.row_join(cv([ar[i, j][a] for a in pairs]))) == rk(d0) + 1
    assert len(V) - rk(d1) - rk(d0) == int((i, j) in ar)
    mid = [k for k in range(5) if (i, k) in ar and (k, j) in ar]
    paths = [(ar[i, k], ar[k, j]) for k in mid]
    pu = big([val(a, b) for a, b in paths], 2 * N)
    upper = len(R) - rk(d1) - rk(d2)
    gain = rk(d1.row_join(pu)) - rk(d1)
    expected = 0 if i == j else len(paths) - 1
    assert expected == gain
    assert (d2 * fill(rr, pu)).is_zero_matrix
    assert rk(d1.row_join(pu * s.ones(len(paths), 1))) == rk(d1)
    out = dict(
        covariance=size,
        characters=[q(a) for a in (zero, t3, *R3, (3, -1, -2), (2, 1, -3))],
        d0=compact(d0),
        d1=compact(d1),
        d2=compact(d2),
        midpoints=mid,
        products=compact(d1.row_join(pu)),
        P=gain,
        E=int((i, j) in ar),
        full=upper,
    )
    if original:
        coeff, aug = full12(S, T, V, paths)
        assert coeff["rank"] == len(V) + rk(d1)
        assert aug["rank"] == coeff["rank"] + gain
        out.update(RTT12=coeff, RTT12_and_paths=aug)
    eta = None
    if i == j and i in (0, 4):
        Y = lin(V, fill(d1, -pu[:, mid.index(1)]), S, T)
        if i == 0:
            # An especially simple corner in the positive convention.
            Y = {k: Q(3, 4) * v for k, v in S.b.items()}
        a = ar[i, 1]
        b = ar[1, i]
        t = ar[i, i]
        assert (cv(dR(S, T, Y)) + cv(val(a, b))).is_zero_matrix
        eta = val(t, Y)
        assert rk(d1.row_join(cv(eta))) == rk(d1) + 1
        assert (d2 * fill(rr, cv(eta))).is_zero_matrix
        assert rk(d1.row_join(cv(eta) + cv(val(Y, t)))) == rk(d1)
        assert not any(u.nnz() for u in val(t, a) + val(b, t))
        out["new"] = dict(
            corner=dump(Y), value=[ms(m) for m in eta], witness=compact(d1.row_join(cv(eta)))
        )
    assert upper == gain + int(eta is not None)
    return out, d2, eta


def rtt(X, sign):
    """Clear z(z-sign) and check all nontrivial coefficients, including the trace."""
    W = I(X.n)
    H = {k: X.G[k] - int(k in diag) * sign * W for k in pairs}
    J = {k: X.B[k] - sign * X.G[k] for k in pairs}
    for (i, j), (k, l) in product(pairs, repeat=2):
        for Y in [H, J]:
            assert (
                action(H[i, j], H[i, j], Y[k, l]) == int(j == k) * Y[i, l] - int(i == l) * Y[k, j]
            )
        assert action(J[i, j], J[i, j], J[k, l]) + H[i, l] * J[k, j] - J[i, l] * H[k, j] == Z(
            X.n, X.n
        )


def central(X, sign):
    """Test the quantum determinant after clearing all denominators, degree <= 6."""
    from itertools import permutations

    check = []
    for v in range(-3, 4):
        num = []
        for z in (v, v + 1, v + 2):
            num.append(
                {
                    k: (z - sign) * X.G[k]
                    + X.B[k]
                    + (z * (z - sign) * I(X.n) if k in diag else Z(X.n, X.n))
                    for k in pairs
                }
            )
        D = Z(X.n, X.n)
        for a, b, c in permutations(range(3)):
            q = (-1) ** (int(a > b) + int(a > c) + int(b > c))
            D += q * num[0][0, a] * num[1][1, b] * num[2][2, c]
        target = s.prod((z + 2) * (z - 1) if sign == 1 else z * (z + 3) for z in [v, v + 1, v + 2])
        assert D == target * I(X.n)
        check.append(int(target))
    return check


def labels(x, sign):
    z = s.Symbol("z")
    dp = [
        (z - 1, z + 1),
        (1, 1),
        ((z - 1) * z * (z + 1), 1),
        (1, (z - 1) * z * (z + 1)),
        ((z + 1) * z, z * (z - 1)),
    ]
    answer = []
    for m, p in zip(x, dp):
        assert not any(m.B[k][:, 0].nnz() for k in [U, V, W])
        B = []
        g = []
        for k in diag:
            b = m.B[k][:, 0]
            assert not b[1:, :].nnz()
            B.append(int(b[0]))
            g.append(z * (z - sign) + (z - sign) * m.G[k][0, 0] + b[0])
        h = []
        for i, pol in enumerate(p):
            P = s.sympify(pol).subs(z, z + int(sign == -1))
            assert s.expand(g[i] * P - g[i + 1] * P.subs(z, z + 1)) == 0
            h.append(str(s.factor(P)))
        answer.append(dict(highest=list(m.weights[0]), B=B, drinfeld=h))
    return answer


def triangular_check(x, A, i, j, k, z, left):
    """Upper blocks are evaluated literally in a two-summand module."""
    S, T = x[i], x[k]
    if left:
        Y = one_lift(S, x[j], A[i, j])
        t = [Z(S.n, T.n).col_join(a) for a in z]
        return cv([m[: S.n, :] for m in level(Y, T, t)])
    Y = one_lift(x[j], T, A[j, k])
    t = [a.row_join(Z(S.n, T.n)) for a in z]
    return cv([m[:, x[j].n :] for m in level(S, Y, t)])


def do_sign(x, A, sign, verbose):
    G, Y, V0 = tensorbase()
    Full = Mod(G, {k: V0[k] + sign * Y[k] for k in pairs})
    rtt(Full, sign)
    expected = central(Full, sign)
    for i, y in enumerate(x):
        rtt(y, sign)
        assert central(y, sign) == expected
    for (i, k), u in A.items():
        if i == k:
            assert u == x[i].g
        else:
            E0 = one_lift(x[i], x[k], u)
            rtt(E0, sign)
    details = {}
    bounds = {}
    eta = {}
    for i, k in product(range(5), repeat=2):
        t, b, z = certpair(x, A, i, k)
        details[str((i, k))] = t
        bounds[i, k] = b
        if z is not None:
            eta[i] = z
        if verbose:
            print(sign, i, k, t["E"], t["P"], t["full"], flush=True)
    assert set(eta) == {0, 4}
    det = []
    # One nonzero triple in each possible block modulo quadratic relations.
    for i, k, j in [(0, 4, 2), (4, 0, 2), (2, 3, 0), (3, 2, 0)]:
        z = val(A[i, j], A[j, k])
        col = triangular_check(x, A, i, i, k, z, True)
        b = bounds[i, k]
        assert rk(b.row_join(col)) == rk(b) + 1
        det.append(dict(path=[i, i, j, k], tested=compact(b.row_join(col))))
    for i, k in product([0, 4], [2, 3]):
        for l, m in [(i, k), (k, i)]:
            col = triangular_check(x, A, l, i, m, eta[i], l != i)
            b = bounds[l, m]
            assert rk(b.row_join(col)) == rk(b) + 1
            det.append(dict(mixed=[l, "eta_" + str(i), m], tested=compact(b.row_join(col))))
    current.cache_clear()
    return dict(
        labels=labels(x, sign),
        det_samples=expected,
        RTT="passed for 64-dimensional tensor, constituents, all 12 arrows between distinct vertices",
        blocks=details,
        third_witnesses=det,
    )


def run(verbose=False):
    x, y, a, b, d = atboth()
    plus = do_sign(x, a, 1, verbose)
    minus = do_sign(y, b, -1, verbose)
    for n, t in plus["blocks"].items():
        for key in ("E", "P", "full", "characters"):
            assert t[key] == minus["blocks"][n][key]
    for i in [0, 4]:
        assert plus["blocks"][str((i, i))]["P"] == 0 and plus["blocks"][str((i, i))]["full"] == 1
    test = [int(m[1][0, 4]) for m in [val(a[2, 0], a[0, 3]), val(a[2, 4], a[4, 3])]]
    assert test == [-27, 27]
    return dict(
        method="independent adjoint evaluation; full (1,2) equations; Weyl character; J-commutator test",
        model=d,
        plus=plus,
        minus=minus,
        nonzero_cancelled_pair=test,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    path = DIR / "data" / "independent.json"
    data = json.dumps(run(True), ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    if args.save:
        path.write_text(data, encoding="utf8")
    else:
        assert path.read_text("utf8") == data
    print("Independent check PASS", flush=True)

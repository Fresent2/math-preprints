"""Independent Young model through products of flag minors.
All d^2 unknown entries are retained; do not split the pencil by weight.
No Young projection, bulk word or driver routines are used here.
"""

from pathlib import Path
from functools import cache
from itertools import combinations, product, permutations
from math import prod
from collections import Counter, defaultdict
import json
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

if not __debug__:
    raise RuntimeError("Assertions required")
v = sp.Symbol("v")


def flag_minor(columns):
    out = {(): 1}
    for col in columns:
        temp = Counter()
        for rows in permutations(col):
            mon = tuple((key, j) for j, key in enumerate(rows))
            sign = (-1) ** sum(x > y for i, x in enumerate(rows) for y in rows[i + 1 :])
            for m, s in out.items():
                temp[tuple(sorted(mon + m))] += s * sign
        out = {m: s for m, s in temp.items() if s}
    return out


@cache
def model(n, lam):
    choices = [combinations(range(n), sum(h > j for h in lam)) for j in range(lam[0])]
    tabs = [
        T
        for T in product(*choices)
        if all(all(a <= b for a, b in zip(X, Y)) for X, Y in zip(T, T[1:]))
    ]
    F = [flag_minor(cols) for cols in tabs]
    d = len(F)

    def action(i, j, P):
        r = Counter()
        for mon, s in P.items():
            for p, (a, b) in enumerate(mon):
                if a == j:
                    m = mon[:p] + ((i, b),) + mon[p + 1 :]
                    r[tuple(sorted(m))] += s
        return {w: t for w, t in r.items() if t}

    mon = sorted(set().union(*F))
    idx = {w: h for h, w in enumerate(mon)}

    def as_matrix(f):
        return sp.SparseMatrix(
            len(mon), d, {(idx[m], k): z for k, x in enumerate(f) for m, z in x.items()}
        )

    Y = as_matrix(F)
    ind = list(Y.T.to_DM().rref()[1])
    assert len(ind) == d
    L = Y[ind, :].inv()
    A = {}
    for i, j in product(range(n), repeat=2):
        U = as_matrix([action(i, j, p) for p in F])
        A[i, j] = sp.SparseMatrix(L * U[ind, :])
        assert Y * A[i, j] == U
    assert sum((A[i, i] for i in range(n)), sp.zeros(d)) == sum(lam) * sp.eye(d)
    return A, d


def snf(X):
    if X.rows == 0:
        return [], []
    diag = smith_normal_form(X, domain=sp.QQ.poly_ring(v))
    a = [sp.Poly(t, v).monic().as_expr() for t in diag.diagonal() if t != 0]
    return a, [str(sp.factor(t)) for t in a if t != 1]


def case(c):
    n, r = c["N"], c["r"]
    shape = tuple(c["shape"])
    E, d = model(n, shape)
    assert d == c["dimension"]

    def C(i, j):
        return E[j, i]

    O = sp.SparseMatrix(d, d, {})

    def JC(i, j):
        return C(i + n - r, j) if i < r else O

    def CJ(i, j):
        return C(i, j - n + r) if j >= n - r else O

    # Equation in the d^2 matrix units. Compress by exact sparse RREF.
    equations = defaultdict(dict)

    def add(key, h, z):
        equations[key][h] = equations[key].get(h, 0) + z

    for i, j in product(range(n), repeat=2):
        for (a, b), z in (JC(i, j) + CJ(i, j)).todok().items():
            for k in range(d):
                add((i, j, a, k), b * d + k, z)
                add((i, j, k, b), k * d + a, -z)
    # Split the incidence graph of the full system, after assembly. This avoids
    # dense nrows by ncols intermediates for d=45, with no weight assumptions.
    eq = [{k: z for k, z in row.items() if z} for row in equations.values()]
    parent = list(range(d * d))

    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for row in eq:
        if not row:
            continue
        v0 = root(next(iter(row)))
        for k in row:
            parent[root(k)] = v0
    components = defaultdict(list)
    parts = defaultdict(list)
    for k in range(d * d):
        components[root(k)].append(k)
    for row in eq:
        if row:
            parts[root(next(iter(row)))].append(row)
    vecs = []
    for i, ids in components.items():
        pos = {k: h for h, k in enumerate(ids)}
        rows = parts[i]
        Q = sp.SparseMatrix(
            len(rows),
            len(ids),
            {(l, pos[k]): z for l, row in enumerate(rows) for k, z in row.items()},
        )
        B = Q.to_DM().nullspace().to_Matrix()
        assert Q * B.T == sp.zeros(Q.rows, B.rows)
        vecs.extend({ids[k]: z for (_, k), z in B[h, :].todok().items()} for h in range(B.rows))
    basis = sp.SparseMatrix(
        len(vecs), d * d, {(j, k): t for j, row in enumerate(vecs) for k, t in row.items()}
    )
    assert basis.rows == c["first_commutant"]
    # No independent channel or top/bottom block is prescribed.
    cols = [sp.SparseMatrix(basis[k, :].reshape(d, d)) for k in range(basis.rows)]
    rows = defaultdict(dict)
    for h, X in enumerate(cols):
        for i, j in product(range(n), repeat=2):
            A = sum((JC(i, k) * X * C(k, j) - C(i, k) * X * CJ(k, j) for k in range(n)), O)
            W = JC(i, j) - CJ(i, j)
            B = W * X + X * W
            for key, z in A.todok().items():
                rows[i, j, key][h] = z
            for key, z in B.todok().items():
                rows[i, j, key][h + basis.rows] = z
    rr = sp.SparseMatrix(
        len(rows),
        2 * basis.rows,
        {(l, k): z for l, row in enumerate(rows.values()) for k, z in row.items()},
    )
    ind = list(rr.T.to_DM().rref()[1])
    F = rr[ind, : basis.rows] + v * rr[ind, basis.rows :]
    A, nonunit = snf(F)
    assert basis.rows - len(A) == c["generic_dimension"]
    # Compare invariant factors with those of the direct sum of all recorded pencils.
    blocks = []
    for row in c["graded_pencils"]:
        a, b = row["pencil_A"], row["pencil_B"]
        W = sp.Matrix([[sp.Rational(z) for z in line] for line in a]) + v * sp.Matrix(
            [[sp.Rational(z) for z in line] for line in b]
        )
        if W.rows:
            blocks.append(W)
    assert A == snf(sp.diag(*blocks))[0]
    exc = sp.roots(prod(A), v)
    dims = {str(t): F.cols - F.subs(v, t).rank() for t in exc}
    return dict(
        N=n,
        shape=shape,
        r=r,
        unknowns=d * d,
        equations=len(eq),
        components=len(components),
        largest_block=max(map(len, components.values())),
        first_dimension=basis.rows,
        rows=len(ind),
        nonunit_smith_factors=nonunit,
        generic_dimension=F.cols - len(A),
        special_dimensions=dims,
    )


def check(data):
    out = [case(c) for c in data["cases"]]
    assert out[0]["special_dimensions"] == {"-1/2": 2, "1/2": 2}
    assert len(out) >= 10
    return dict(flag_minor_models=out)


if __name__ == "__main__":
    data = json.loads(
        (Path(__file__).resolve().parent.parent / "data/certificate.json").read_text("utf8")
    )
    print(json.dumps(check(data), indent=2))

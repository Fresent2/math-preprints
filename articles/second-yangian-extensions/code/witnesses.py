"""A second reader of the supplementary certificates.

No imports from the polynomial, harmonic, quiver or RTT builders. Check
unimodularity directly, recompute fiber dimensions and through-unit indices,
and compare the original finite and the restricted-category tables.
Only run on the distributed trusted files (exact SymPy text expressions).
"""

from itertools import product
from math import comb

import sympy as sp
from quick import mat, rank_proof, read

z, m, d = sp.symbols("z m d")


def data(key):
    return read(f"data/{key}.json")


def expr(x):
    return sp.sympify(x, locals={"z": z, "m": m, "d": d})


def poly(A):
    r, c = A["shape"]
    assert len(A["entries"]) == r and all(len(row) == c for row in A["entries"])
    return sp.Matrix(r, c, lambda i, j: expr(A["entries"][i][j]))


def zero(A):
    assert all(sp.cancel(v) == 0 for v in A)


def smith(w):
    A = poly(w["matrix"])
    if w.get("identity"):
        zero(A)
        assert w["diagonal"] == []
        return A, [], sp.Integer(1)
    L, R = map(poly, (w["left"], w["right"]))
    assert L.shape == (A.rows, A.rows) and R.shape == (A.cols, A.cols)
    for J in [L, R]:
        g = sp.cancel(J.det(method="domain-ge"))
        assert g.is_Rational and g != 0
    H = sp.zeros(*A.shape)
    factors = []
    for i, x in enumerate(w["raw_diagonal"]):
        f = expr(x)
        H[i, i] = f
        if f:
            assert i == len(factors)
            F = sp.Poly(f, z, domain="QQ").monic()
            if factors:
                assert F.rem(factors[-1]).is_zero
            assert F.gcd(F.diff()).degree() == 0
            factors.append(F)
    zero(L * A * R - H)
    expected = [expr(u) for u in w["diagonal"]]
    assert len(expected) == len(factors)
    zero([a.as_expr() - b for a, b in zip(factors, expected)])
    return A, factors, sp.prod(expected)


def spectral():
    old = data("higher")
    principal = data("principal")["five"]["blocks"]
    blocks = data("spectral")["blocks"]
    assert len(blocks) == 25
    heights = (1, 0, 2, 2, 1)
    pairs = 0
    nonzero = 0
    selfsum = 0
    chi = [-1, 1, 1, 1, -1]
    for i, j in product(range(5), repeat=2):
        key = f"{i},{j}"
        b = blocks[key]
        V = principal[key]
        assert V["euler"] == chi[i] * chi[j]
        assert V["C"] == b["C"] == old["blocks"][key]["C"]
        maps, factors, g = zip(*(smith(a) for a in b["smith"]), strict=True)
        nonzero += sum(map(len, factors))
        for l, A in enumerate(maps):
            assert A.shape == (b["C"][l + 1], b["C"][l])
            if l:
                zero(A * maps[l - 1])
        top = int(i == j == 4)
        if top:
            W = poly(b["last_map_60_06"])
            assert W.shape == (1, 2)
            assert sp.gcd(sp.Poly(W[0], z), sp.Poly(W[1], z)).degree() == 0
            zero(W - sp.Matrix([[672 * (z + 1) * (z + 2), 672 * (z - 1) * (z - 2)]]))
        h = heights[i] + heights[j]
        assert b["via_O_degree"] == h
        U = poly(b["via_O"])
        assert U.shape == (b["C"][h], 1)
        if h < 4:
            zero(maps[h] * U)
        W, q, a = smith(b["augmented"])
        B = maps[h - 1] if h else sp.zeros(b["C"][h], 0)
        zero(W - B.row_join(U))
        assert len(q) == B.to_DM().rank() + 1
        idx = sp.cancel(a / (g[h - 1] if h else 1))
        assert sp.cancel(idx - expr(b["via_O_index"])) == 0
        assert sp.cancel(g[0] * g[2] / (g[1] * g[3]) - idx ** ((-1) ** h)) == 0
        if h == 4:
            assert sp.cancel(expr(b["relative_to_x_eta_x"]) - z * (1 + (i - j) * z)) == 0
        expected = [1, 1, 1, 1]
        if i == j and i != 1:
            expected[0] = z
        if set((heights[i], heights[j])) == {1, 2}:
            expected[1] = z
        if i != j and h == 4:
            expected[2] = z * (z + i - j)
        if i != j and heights[i] == heights[j] == 1:
            expected[2] = expected[3] = z
        zero([g[k] - expected[k] for k in range(4)])
        for t in [0, 1, -1, 2]:
            r = [0] + [A.subs(z, t).to_DM().rank() for A in maps] + [top, 0]
            dims = [u - r[k] - r[k + 1] for k, u in enumerate(b["C"])]
            assert dims == b["jumps"].get(str(t), b["generic"])
            if not t:
                assert dims == V["finite"] == old["blocks"][key]["relative"]
                pairs += sum(len(f) - r[k + 1] for k, f in enumerate(factors))
                selfsum += sum(dims)
            if t == 2:
                assert dims == [int(k == h) for k in range(6)]
    assert pairs == 18 and selfsum == 25 + 2 * pairs
    print(
        "Smith products verified, 125 matrices,",
        nonzero,
        "generic nonzero diagonal entries in the four original maps,",
        pairs,
        "translation pairs, 25 persistent lines.",
    )


def harmonic():
    D = data("orbit")
    for a, b, size in [("symbolic_matrix", "det", 5), ("small", "small_det", 3)]:
        A = sp.Matrix([[expr(x) for x in row] for row in D[a]])
        assert A.shape == (size, size)
        assert sp.cancel(A.det(method="domain-ge") - expr(D[b])) == 0
    assert (
        sp.cancel(expr(D["det"]) - 294912 * (m - 1) ** 2 * (2 * m - 1) * (2 * m + 3) / (2 * m + 1))
        == 0
    )
    assert expr(D["small_det"]) == sp.Rational(-172032, 5)
    for x in data("gridcheck"):
        rank_proof(x["d2"] | x["cert"])
    for x in data("neighbourcheck"):
        A, B, P = map(mat, [x["d1"], x["d2"], x["products"]])
        W = A.row_join(P)
        zero(B * W)
        assert W.rank() == A.rank() + 2 == W.rows - B.rank()
        rank_proof(dict(entries=W.tolist(), shape=W.shape) | x["minor"])
    p = expr(data("reflection")["formal"]["coefficient"])
    assert sp.expand(p - sp.ff(m, 4) * 8 * m * (m + 3) * d * (d - 3) * (d + 3)) == 0
    print(
        "Harmonic determinants, grid data, independent tensors and the mixed cubic polynomial verified."
    )


def small():
    info = data("five")
    incidence = sp.Matrix(info["incidence"])
    assert incidence.rank() == 4
    zero(
        incidence * sp.Matrix(list(map(expr, info["edge_shift"])))
        - sp.Matrix(list(map(expr, info["loop_differences"])))
    )
    for x in data("squares"):
        for t in x["incidence_tests"]:
            A = mat(t["vectors"])
            relation = mat(t["relation"])
            assert A.rank() == 2 and all(relation)
            zero(A * relation.T)
    b = data("contraction")
    for k, (N, outgoing, incoming) in b["components"].items():
        i, q, j, e = map(int, k.split(","))
        assert N - outgoing - incoming == int(i == j and q == e == 0)
    g = data("graded")
    N = g["through_total"]
    tab = g["truncated_totals"]
    alg = data("higher")["relative_dimensions"]
    assert tab[:3] == alg[:3]
    for i, j in product(range(5), repeat=2):
        assert tab[3][i][j] - alg[3][i][j] == (
            N - 3 if i == j == 1 else int(i == j and i in (2, 3))
        )
    for r, h, v, k in g["diagonal_ideal_checks"]:
        assert v == comb(h + r - 1, r - 1) and k == comb(h, r - 1)
    for h in range(N - 3):
        assert [3, 4, h, 1] in g["coefficients"]["1,1"]
    print("Incidence, exactness dimensions and restricted Ext checks verified through weight", N)


if __name__ == "__main__":
    spectral()
    harmonic()
    small()

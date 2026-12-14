"""Reconstruct all stored kernel ranks, class counts and path relations.
Uses only exact sparse and polynomial arithmetic on the issued certificate.
"""

import json, re
from math import prod
from pathlib import Path
import sympy as sp

if not __debug__:
    raise RuntimeError("Assertions required")


def poly(text, u):
    if not re.fullmatch(r"[0-9sz ()*+\-/]+", str(text)):
        raise ValueError(text)
    return sp.Poly(sp.sympify(text, locals={str(u): u}), u, domain=sp.QQ)


def arrays(lst, d):
    return sp.SparseMatrix(
        len(lst),
        d,
        {(i, int(k)): sp.Rational(t) for i, row in enumerate(lst) for k, t in row.items()},
    )


def rank(A):
    return A.to_DM().rank()


def kernel(info, k=0):
    m = 2 * info["ad"]
    a = arrays(info["equations"], m + k)
    b = arrays(info["kernel"], m + k)
    assert (a * b.T).is_zero_matrix
    assert rank(a) == a.rows and rank(b) == b.rows and a.rows + b.rows == m + k
    P = b[:, m:]
    assert b.rows - rank(P) - info["cob"] == info["upper"]
    return P


def check(data):
    z, s = sp.symbols("z s")
    pairs = reps = polys = paths = dim = 0
    summary = {}
    for name, obj in data["models"].items():
        for label in obj["labels"]:
            h = [poly(p, z).as_expr() for p in label["numerators"]]
            for j, text in enumerate(label["Drinfeld"]):
                P = poly(text, z)
                assert P.LC() == 1
                p = P.as_expr()
                assert sp.expand(p * h[j] - p.subs(z, z + 1) * h[j + 1]) == 0
                polys += 1
        assert len(obj["ext"]) == len(obj["labels"]) ** 2
        for i, row in enumerate(obj["matrix"]):
            for j, entry in enumerate(row):
                t = obj["ext"][str((i, j))]
                kernel(t["upper"])
                spl = t["splitting"]
                assert len(t["representatives"]) == entry == t["upper"]["upper"] == t["Ext"]
                assert entry == spl["augmented"] - spl["cob"]
                assert len(t["all_polynomial_scalar_checks"]) == entry
                assert all(int(x) > 0 for x in t["all_polynomial_scalar_checks"])
                pairs += 1
                reps += entry
        summary[name] = obj["matrix"]
        if "Yoneda" not in obj:
            continue
        Y = obj["Yoneda"]
        for key, q in Y["data"].items():
            count = len(q["intermediates"])
            P = kernel(q["upper"], count)
            U = sp.Matrix(q["relations"])
            assert rank(P) == rank(U) == rank(P.col_join(U)) == count - q["rank"]
            paths += count
            dim += q["rank"]
        assert Y["dimension"] == dim == 18 and Y["paths"] == paths == 54
    for h in data["all_parameter_Hom"]:
        minors = [poly(q["value"], s) for q in h["minors"]]
        g = sp.Poly(0, s)
        for q in minors:
            g = sp.gcd(g, q)
        assert g.degree() == 0
    assert pairs == 94 and len(data["lattice_tests"]) == 2
    return dict(
        ordered_pairs=pairs,
        extension_classes=reps,
        Drinfeld_ratios=polys,
        composable_pairs=paths,
        product_dimension=dim,
        models=summary,
    )


if __name__ == "__main__":
    data = json.loads(
        (Path(__file__).resolve().parent.parent / "data/certificate.json").read_text("utf8")
    )
    print(json.dumps(check(data), indent=2))

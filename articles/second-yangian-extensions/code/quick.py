"""Check the distributed rational witnesses without running either builder.

This reader intentionally imports no solver code. It validates the given small
matrices and their consistency. Full replay is needed for construction from RTT.
"""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import sympy as sp

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text("utf8"))


def mat(v):
    r, c = v["shape"]
    assert len(v["entries"]) == r and all(len(row) == c for row in v["entries"])
    return sp.Matrix(r, c, lambda i, j: sp.Rational(v["entries"][i][j]))


def rank(a):
    return a.to_DM().rank()


def rank_proof(v):
    a = mat(v)
    I, J = v["rows"], v["cols"]
    r = v["rank"]
    assert len(I) == len(set(I)) == len(J) == len(set(J)) == r
    minor = a[I, J].det(method="domain-ge")
    assert minor == sp.Rational(v["det"]) != 0
    k = mat(v["kernel"])
    assert k.shape == (a.cols, a.cols - r) and rank(k) == k.cols and (a * k).is_zero_matrix
    return r


def compact(v):
    r = v["rank"]
    assert r == len(set(v["row_ids"])) == len(set(v["minor_columns"]))
    a = sp.SparseMatrix(r, v["ncols"], {(i, j): sp.Rational(a) for i, j, a in v["rows"]})
    assert a[:, v["minor_columns"]].det() == sp.Rational(v["det"]) != 0


def scan(v, counts):
    if isinstance(v, dict):
        if {"shape", "entries", "det", "kernel", "rank"} <= v.keys():
            rank_proof(v)
            counts["rank_and_kernel"] += 1
        if {"minor_columns", "row_ids", "ncols", "rank"} <= v.keys():
            compact(v)
            counts["selected_minor"] += 1
        for m in v.values():
            scan(m, counts)
    elif isinstance(v, list):
        for m in v:
            scan(m, counts)


def blocks(sign, t, b, u, c, h, counts):
    z = t[sign]
    tot = z["totals"]
    T = z["matrices"]
    E = sp.Matrix(T["Ext1"])
    P = sp.Matrix(T["product_rank"])
    N = sp.Matrix(T["Ext2"])
    assert sum(E) == 16 and sum(P) == 18 and sum(N) == 20
    assert N - P == sp.diag(1, 0, 0, 0, 1)
    assert E**2 == sp.Matrix(T["paths"])
    assert sum(E**3) == 178
    assert tot["upper_before_identities"] == 27
    assert tot["gap"] == 0
    for i, k in product(range(5), repeat=2):
        key = f"{i},{k}"
        p = z["blocks"][key]
        x = b[sign]["blocks"][key]
        y = u[sign]["blocks"][str((i, k))]
        w = c[sign]["transport"][key]
        assert (p["row"], p["column"]) == (i, k)
        assert (p["target"], p["source"]) == (t["order"][i], t["order"][k])
        assert p["gap"] == 0 and p["lower"] == p["upper"] == p["Ext2"] == N[i, k]
        assert p["surjective"] == (i != k or i not in [0, 4])
        d0, d1, d2 = [mat(x[f"d{j}"]) for j in range(3)]
        b2 = mat(x["products"])
        reps = mat(x["representatives"])
        detect = mat(x["detector"])
        assert p["C_dimensions"] == [d0.cols, d1.cols, d2.cols, d2.rows]
        assert p["d_ranks"] == [rank(d) for d in [d0, d1, d2]]
        assert d0.cols - rank(d0) == int(i == k)
        assert E[i, k] == d1.cols - rank(d0) - rank(d1) == y["E"]
        assert N[i, k] == d2.cols - rank(d1) - rank(d2) == y["full"]
        assert y["RTT12"]["rank"] == d1.cols + rank(d1)
        assert y["RTT12_and_paths"]["rank"] == y["RTT12"]["rank"] + P[i, k]
        assert all(
            (a * b0).is_zero_matrix
            for a, b0 in [(d1, d0), (d2, d1), (d2, b2), (d2, reps), (detect, d1)]
        )
        assert d1.row_join(b2) == mat(x["augmented"])
        assert d1.row_join(reps) == mat(x["independence"])
        assert mat(w["J_d2"]).col_join(d2).rank() == rank(d2) == rank(mat(w["J_d2"]))
        for num in range(4):
            assert mat(w[f"C{num}"]).det() != 0
        assert rank(d1.row_join(b2)) - rank(d1) == p["product_rank"] == P[i, k] == y["P"]
        assert len(p["basis"]) == reps.cols and reps.cols == N[i, k]
        assert detect * reps == sp.eye(reps.cols) and detect * b2 == mat(p["product_coordinates"])
        K = mat(x["path_lifts"]["coefficients"])
        fillings = mat(x["path_lifts"]["corners"])
        assert (d1 * fillings + b2 * K).is_zero_matrix
        assert rank(K) == p["relation_dimension"] == b2.cols - P[i, k]
        assert K == (sp.eye(b2.cols) if i == k else sp.ones(b2.cols, 1))
        assert b2.cols == (E**2)[i, k]
        assert w["via"] == p["intermediates"] == y["midpoints"]
        if i == k and i in [0, 4]:
            r = x["new"]
            assert w["return_factor"] == "-4/9" and mat(w["eta_coboundary"]).is_zero_matrix
            assert (
                d1 * mat(r["Y_coordinates"]) + b2[:, p["intermediates"].index(1)]
            ).is_zero_matrix
            pair = mat(r["both_orderings"])
            assert pair[:, 0] == reps and detect * pair == sp.Matrix([[1, -1]])
            assert (pair * sp.ones(2, 1) + d1 * mat(r["opposite_filler"])).is_zero_matrix
            ell = mat(r["unit_detector"])
            assert ell * reps == sp.eye(1) and (ell * d1).is_zero_matrix
            counts["extra"] += 1
        else:
            assert x["new"] is None
        m = x["third"]
        vals = mat(m["connecting_values"])
        rel = mat(m["generated_quadratic"])
        assert len(m["words"]) == m["raw"] == (E**3)[i, k] == vals.cols == rel.rows
        assert (vals * rel + d2 * mat(m["corrections"])).is_zero_matrix
        assert rank(d2.row_join(vals)) - rank(d2) == m["dimension"] == vals.cols - rank(rel)
        assert m["dimension"] == p["triple_rank"] and m["additional_cubic"] == 0
        counts["triples"] += m["dimension"]
        counts["raw_triples"] += vals.cols
        counts["paths"] += b2.cols
        for r in m["mixed"]:
            v = mat(r["syzygy_value"])
            assert rank(d2.row_join(v)) - rank(d2) == r["result"]
            counts["mixed"] += r["result"]
        counts["blocks"] += 1
        if sign == "plus":
            y = h["blocks"][key]
            r2, r3 = mat(y["d2"]), mat(y["d3"])
            assert r2 == mat(w["J_d2"])
            assert (r3 * r2).is_zero_matrix
            rank_list = [0, rank(d0), rank(d1), rank(r2), rank(r3), int(y["top"] is not None), 0]
            assert y["relative"] == [
                n - rank_list[j] - rank_list[j + 1] for j, n in enumerate(y["C"])
            ]
            t3, t4 = mat(y["third_values"]), mat(y["fourth_values"])
            assert (r3 * t3).is_zero_matrix
            assert rank(r2.row_join(t3)) - rank(r2) == y["relative"][3]
            assert rank(r3.row_join(t4)) - rank(r3) == y["relative"][4]
            assert [t[i][k] for t in h["relative_dimensions"]] == y["relative"]
            assert y["relative"][:3] == [int(i == k), E[i, k], N[i, k]]
            assert y["relative"][5] == 0
            assert y["C"][5] == int(i == k == 4)


def main():
    t = read("ext2_blocks.json")
    data = {
        n: read("data/" + n + ".json")
        for n in ("calculation", "independent", "higher", "controls", "bridge", "coordinates")
    }
    cnt = Counter()
    scan(data, cnt)
    h = data["higher"]
    assert (
        [sum(sp.Matrix(a)) for a in h["relative_dimensions"]]
        == h["totals"]
        == [5, 16, 20, 14, 6, 0]
    )
    assert t["order"] == ["A", "O", "C+", "C-", "D"]
    assert t["plus"]["matrices"] == t["minus"]["matrices"]
    for n in ("plus", "minus"):
        blocks(n, t, data["calculation"], data["independent"], data["bridge"], h, cnt)
    assert (
        cnt["blocks"],
        cnt["paths"],
        cnt["extra"],
        cnt["raw_triples"],
        cnt["triples"],
        cnt["mixed"],
    ) == (50, 108, 4, 356, 8, 16)
    for c in data["controls"]["signed"]:
        assert [c0["wedge"] for c0 in c["toplines"]] == ["-3/4", "-3"]
        assert [c0["middle"] for c0 in c["toplines"]] == [17, 71]
    for i in (0, 4):
        b = data["coordinates"]["plus"]["examples"][f"{i},{i}"]
        assert (
            mat(b["detect"]) * mat(b["eta"]) == sp.eye(1)
            and (mat(b["detect"]) * mat(b["d1"])).is_zero_matrix
        )
    assert data["coordinates"]["plus"]["top"]["result"] == [[0, 26, "1344"]]
    assert data["independent"]["nonzero_cancelled_pair"] == [-27, 27]
    assert data["controls"]["wrong_diamond"] == -54
    print("Rational witness checks PASS (counts below combine both signs)", dict(cnt))
    return dict(cnt)


if __name__ == "__main__":
    main()

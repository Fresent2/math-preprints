"""Generate and replay the main certificate. No floating point arithmetic."""

import argparse

from identities import REL, evaluate, expand, syz
from linear import (
    IJ,
    LABELS,
    ROOT,
    H,
    Pair,
    Q,
    arrcomb,
    clean,
    comb,
    coord,
    covariant,
    cup,
    dact,
    dense,
    deriv,
    hsh,
    json,
    legacy,
    loaded,
    matrix,
    mul,
    null,
    pairvec,
    pivots,
    prodmat,
    product,
    rankcert,
    readarr,
    relpair,
    sp,
    sub,
    unit,
    vec,
    verify_mod,
    writearr,
    writejson,
    writemat,
)
from products import deriv_L, eta_data, generated, words3
from table import verify_table

ORDER = list(product(range(5), repeat=2))


def key(i, k):
    return f"{i},{k}"


def toarray(X):
    return [[X[i, j] for j in range(5)] for i in range(5)]


def total(X):
    return sum(map(sum, X))


def emit(A):
    return dense(A) | rankcert(A)


def pairdata(x):
    return [writemat(w) for w in x]


def solve(A, B):
    p = pivots(A)
    t = pivots(A.T)
    x = sp.zeros(A.cols, B.cols)
    if p:
        y = A[t, p].inv() * B[t, :]
        for j, a in enumerate(p):
            x[a, :] = y[j, :]
    assert A * x == B
    return x


def inv(x, n):
    return {k: clean(Q(v)) for k, v in sp.SparseMatrix(n, n, x).inv().todok().items() if v}


def transfer(X, Y, A, B, P, M):
    """Return intertwiners minus -> plus, scalar changes on actual negative arrows."""
    z = sp.Symbol("z")
    L = []
    R = []
    info = []
    for i, j in enumerate([4, 1, 2, 3, 0]):
        S, T = X[i], Y[i]
        p = P["labels"][i]
        m = M["labels"][j]
        assert p["highest"] == m["highest"] and p["gl"] == m["gl"]
        for k in ("Drinfeld", "numerators"):
            for f, g in zip(p[k], m[k]):
                assert not sp.expand(sp.sympify(f).subs(z, z + 1) - sp.sympify(g))
        assert not sp.expand(
            sp.sympify(p["denominator"]).subs(z, z + 1) - sp.sympify(m["denominator"])
        )
        h = Pair(S, T).c0
        a = matrix([vec({b: dact(sub(S.full[b], S.g[b]), T.full[b], u) for b in IJ}) for u in h])
        ker = null(a)
        assert ker.cols == 1
        l = comb(h, ker[:, 0])
        r = inv(l, S.n)
        assert mul(l, r) == mul(r, l) == unit(S.n)
        assert all(not dact(S.g[b], T.g[b], l) for b in IJ)
        assert all(not dact(sub(S.full[b], S.g[b]), T.full[b], l) for b in IJ)
        L.append(l)
        R.append(r)
        info.append(
            dict(
                minus_index=j,
                plus_index=i,
                F=writemat(l),
                inverse=writemat(r),
                lie_coeff=dense(ker),
            )
        )
    assert set(A) == set(B)
    assert len(P["arrows"]) == len(M["arrows"]) == 6
    assert all(i < j for i, j in A if str((i, j)) in P["arrows"])
    assert (
        set(M["arrows"])
        == set(P["arrows"])
        == {str(x) for x in [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)]}
    )
    factors = {}
    norm = {}
    for (i, j), b in B.items():
        v = {k: prodmat(L[i], b[k], R[j]) for k in IJ}
        c = coord([vec(v)], [vec(A[i, j])])[0, 0]
        assert c
        factors[key(i, j)] = str(c)
        norm[i, j] = arrcomb([b], [c])
    return norm, dict(
        basis=info,
        scales_from_archived_minus=factors,
        identity="X_plus(z+1) F = F X_minus(z)",
        labels_and_denominators=True,
    )


def syzygydata():
    out = []
    systems = []
    for wt0 in [(3, 2), (2, 3)]:
        A, K, ks, sols = syz(wt0)
        assert A.shape == (123, 76) and K.shape == (76, 5)
        for L in sols:
            assert not expand(L)
        # Require a coefficient of a nonzero leftmost square in gr U.
        e = "aa" if wt0 == (3, 2) else "bb"
        r = "1" if e == "aa" else "0"
        assert (e, r, "") in sols[-1]
        out.append(sols[-1])
        systems.append(
            dict(
                weight=list(wt0),
                columns=[list(q) for q in ks],
                equations=emit(A),
                identity=[[l, r, s, str(t)] for (l, r, s), t in sols[-1].items()],
            )
        )
    return out, dict(
        descendants={r: {w: str(v) for w, v in a.items()} for r, a in REL.items()}, systems=systems
    )


def bases(p):
    return dict(
        H=pairdata(p.c0),
        V13=[writemat(X[H]) for X in p.c1],
        R=[pairdata(x) for x in p.c2],
        L=[pairdata(x) for x in p.c3],
    )


def obstruction(p, Ls):
    return p.three([pairvec([evaluate(p.S, p.T, L, z) for L in Ls]) for z in p.c2])


def lifts(p, A, i, k, mid, P):
    n = len(mid)
    Z = sp.eye(n) if i == k else sp.ones(n, 1)
    # Every kernel vector is supplied together with the actual missing b corner.
    f = solve(p.d1, -P * Z)
    ker = null(p.d1.row_join(P))
    assert ker[p.d1.cols :, :].rank() == Z.cols
    assert (p.d1 * f + P * Z).is_zero_matrix
    return dict(coefficients=dense(Z), corners=dense(f))


def etarecord(p, A, i, X, Ls, sign):
    y, z = eta_data(X, A, i)
    u = p.one([y])
    if sign == 1:
        check = legacy()["Yoneda"]["data"][str((i, i))]["nonloop_lifts"][0]
        assert check["weights"] == [1, 0, 0] and check["via"][0] == 1
        assert readarr(check["lift"]["numerator_starting_at_two"][0]) == y
    reverse = relpair(y, A[i, i])
    pair = p.two([pairvec(z), pairvec(reverse)])
    q = pair[:, 0]
    op = solve(p.d1, -pair * sp.ones(2, 1))
    eq = p.two([cup(A[i, 1], A[1, i])])
    assert p.d1 * u == -eq
    assert all(not evaluate(p.S, p.T, L, z) for L in Ls)
    # A dual vector kills d1 and takes value one on the new class.
    ann = null(p.d1.T)
    detector = next(v.T for v in ann.columnspace() if (v.T * q)[0] != 0)
    detector = detector / (detector * q)[0]
    assert (detector * p.d1).is_zero_matrix and (detector * q)[0] == 1
    assert p.d1.row_join(q).rank() == p.d1.rank() + 1
    # Failure test: a corner set to zero fails for both returns through O.
    assert not eq.is_zero_matrix
    return dict(
        block=i,
        assigned_middle=["S" + str(i), "O"],
        middle_dimension=p.S.n + 1,
        middle_terms_dimensions=[2 * p.S.n + 1] * 2,
        left_row=["loop", "0"],
        right_column=["Y", "x_Oi"],
        Y=writearr(y),
        Y_coordinates=dense(u),
        obstruction=pairdata(z),
        both_orderings=dense(pair),
        opposite_filler=dense(op),
        unit_detector=dense(detector),
        no_corner_failure=dense(eq),
        via="K has its only upper b block x_iO. The left extension has submodule S_i, the right has quotient S_i.",
    ), q


def quotientmap(boundaries, reps):
    n = boundaries.rows
    A = boundaries[:, pivots(boundaries)]
    B = A.row_join(reps)
    assert B.rank() == B.cols
    p = pivots(B.T)
    f = B[p, :].inv() * sp.eye(n)[p, :] if p else sp.zeros(0, n)
    f = f[A.cols :, :]
    assert (f * boundaries).is_zero_matrix and f * reps == sp.eye(reps.cols)
    return f


def cubic_data(p, X, A, i, k, Ls, d2):
    paths = words3(i, k, A)
    cols = []
    for a, j, b, h in paths:
        z = relpair(A[j, b], A[b, k])
        c = pairvec([deriv_L(p.S, X[j], p.T, L, A[i, j], z) for L in Ls])
        cols.append(c)
    C = p.three(cols)
    Q = generated(paths, A)
    b = d2.row_join(C).rank() - d2.rank()
    assert b == len(paths) - Q.rank()
    filler = solve(d2, -C * Q)
    sel = [t - d2.cols for t in pivots(d2.row_join(C)) if t >= d2.cols]
    assert len(sel) == b
    dual = quotientmap(d2, C[:, sel])
    mixed = []
    if (i, k) in A:
        for vertex, left in [(i, False), (k, True)]:
            if vertex not in (0, 4):
                continue
            y, z = eta_data(X, A, vertex)
            c = pairvec([deriv_L(p.S, X[vertex], p.T, L, A[i, k], z, left) for L in Ls])
            v = p.three([c])
            gain = d2.row_join(v).rank() - d2.rank()
            assert gain == int(i in (2, 3) or k in (2, 3))
            mixed.append(
                dict(
                    word=[i, k, "eta"] if left else ["eta", i, k],
                    syzygy_value=dense(v),
                    rank_test=emit(d2.row_join(v)),
                    result=1 if gain else 0,
                    proof="rank gain" if gain else "exact sequences with K and K-reverse",
                )
            )
    return dict(
        words=[list(w) for w in paths],
        raw=len(paths),
        generated_quadratic=emit(Q),
        connecting_values=dense(C),
        rank_test=emit(d2.row_join(C)),
        corrections=dense(filler),
        basis_index=sel,
        projection=dense(dual * C),
        dimension=b,
        additional_cubic=0,
        mixed=mixed,
    )


def block(i, k, X, A, Ls, sign):
    p = Pair(X[i], X[k])
    raw = p.check()
    d0 = p.d0
    d1 = p.d1
    d2 = obstruction(p, Ls)
    assert (d2 * d1).is_zero_matrix
    ar = [A[i, k]] if (i, k) in A else []
    for u in ar:
        covariant(p.S, p.T, u)
        assert not deriv(p.S, p.T, u)
    E = d1.cols - d0.rank() - d1.rank()
    assert E == len(ar) and d0.row_join(p.one(ar)).rank() == d0.rank() + E
    mid = [j for j in range(5) if (i, j) in A and (j, k) in A]
    P = p.two([cup(A[i, j], A[j, k]) for j in mid])
    assert (d2 * P).is_zero_matrix
    rank = d1.row_join(P).rank() - d1.rank()
    assert rank == (0 if i == k else len(mid) - 1)
    ids = [a - d1.cols for a in pivots(d1.row_join(P)) if a >= d1.cols]
    direct = P[:, ids]
    corners = lifts(p, A, i, k, mid, P)
    new = None
    if i == k and i in [0, 4]:
        new, q = etarecord(p, A, i, X, Ls, sign)
        direct = direct.row_join(q)
    U = d2.cols - d1.rank() - d2.rank()
    L = d1.row_join(direct).rank() - d1.rank()
    assert U == L == direct.cols
    assert (d2 * direct).is_zero_matrix
    pi = quotientmap(d1, direct)
    basis_words = [[i, mid[j], k] for j in ids] + ([["eta", i]] if new else [])
    cubic = cubic_data(p, X, A, i, k, Ls, d2)
    detail = dict(
        bases=bases(p),
        d0=emit(d0),
        d1=emit(d1),
        d2=emit(d2),
        degree_one_coordinates=dense(p.one(ar)),
        products=dense(P),
        augmented=emit(d1.row_join(P)),
        path_lifts=corners,
        new=new,
        representatives=dense(direct),
        independence=emit(d1.row_join(direct)),
        detector=dense(pi),
        third=cubic,
    )
    summary = dict(
        row=i,
        column=k,
        target=LABELS[i],
        source=LABELS[k],
        Ext0=raw[0] - raw[4],
        Ext1=E,
        C_dimensions=raw[:4],
        d_ranks=[d0.rank(), d1.rank(), d2.rank()],
        intermediates=mid,
        paths=len(mid),
        product_rank=rank,
        relation_dimension=len(mid) - rank,
        upper_before_identities=raw[-1],
        lower=L,
        upper=U,
        Ext2=L,
        gap=U - L,
        surjective=rank == L,
        extra="eta_" + LABELS[i] if new else None,
        basis=basis_words,
        product_coordinates=dense(pi * P),
        triple_rank=cubic["dimension"],
        mixed_rank=sum(z["result"] for z in cubic["mixed"]),
        proof="presentation, induced resolution, syzygy and corner tests",
        certificate=f"data/calculation.json -> {'plus' if sign == 1 else 'minus'} -> blocks -> {i},{k}",
    )
    return summary, detail


def sign_data(X, A, Ls, sign, verbose):
    for x in X:
        verify_mod(x)
    info = {}
    details = {}
    for i, k in ORDER:
        b, d = block(i, k, X, A, Ls, sign)
        info[i, k] = b
        details[key(i, k)] = d
        if verbose:
            print(
                sign,
                LABELS[i],
                LABELS[k],
                b["product_rank"],
                b["lower"],
                b["upper"],
                b["triple_rank"],
                b["mixed_rank"],
                flush=True,
            )
    fields = [
        "Ext0",
        "Ext1",
        "Ext2",
        "paths",
        "product_rank",
        "relation_dimension",
        "upper_before_identities",
        "lower",
        "upper",
        "gap",
        "triple_rank",
        "mixed_rank",
    ]
    mats = {f: toarray({k: v[f] for k, v in info.items()}) for f in fields}
    totals = {f: total(M) for f, M in mats.items()}
    assert [totals[f] for f in fields] == [5, 16, 20, 54, 18, 36, 27, 20, 20, 0, 4, 8]
    totals["raw_triples"] = sum(d["third"]["raw"] for d in details.values())
    totals["quadratic_consequences_in_degree_3"] = sum(
        d["third"]["generated_quadratic"]["rank"] for d in details.values()
    )
    assert totals["raw_triples"] == 178 and totals["quadratic_consequences_in_degree_3"] == 174
    for i in range(5):
        for j in range(5):
            assert mats["paths"][i][j] == sum(
                mats["Ext1"][i][k] * mats["Ext1"][k][j] for k in range(5)
            )
    return dict(matrices=mats, totals=totals, blocks={key(*k): v for k, v in info.items()}), dict(
        model_actions=[dict(G=writearr(x.g), B=writearr(x.full)) for x in X],
        arrows={key(*k): writearr(v) for k, v in A.items()},
        blocks=details,
    )


def build(verbose=False):
    X, A, P = loaded(1)
    Y, B, M = loaded(-1)
    N, tr = transfer(X, Y, A, B, P, M)
    Ls, form = syzygydata()
    plus, one = sign_data(X, A, Ls, 1, verbose)
    minus, two = sign_data(Y, N, Ls, -1, verbose)
    assert plus["matrices"] == minus["matrices"] and plus["totals"] == minus["totals"]
    for ij in plus["blocks"]:
        assert (
            plus["blocks"][ij]["product_coordinates"] == minus["blocks"][ij]["product_coordinates"]
        )
    assert (
        plus["matrices"]["Ext1"] == P["matrix"]
        and plus["matrices"]["product_rank"] == P["Yoneda"]["ranks"]
    )
    out = dict(
        schema=1,
        order=LABELS,
        base_field="C, exact forms over Q",
        orientation="row target, column source; paths written target first; indices start at zero",
        category="finite-dimensional modules, quantum determinant acts by the indicated scalar series, no nilpotent part",
        determinant={"plus": "(z+3)*(z+4)/(z*(z+1))", "minus": "(z+4)*(z+5)/((z+1)*(z+2))"},
        status="full Ext^2. Degree 3 entries are ranks of products only.",
        plus=plus,
        minus=minus,
    )
    cert = dict(schema=1, PBW=form, J_table=verify_table(), transport=tr, plus=one, minus=two)
    return out, cert


def store_or_compare(name, obj, save):
    path = ROOT / name
    if save:
        writejson(path, obj)
    else:
        assert json.loads(path.read_text("utf8")) == json.loads(json.dumps(obj)), name
    print(str(name), hsh(obj), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--save", action="store_true")
    args = a.parse_args()
    out, cert = build(True)
    store_or_compare("ext2_blocks.json", out, args.save)
    store_or_compare("data/calculation.json", cert, args.save)
    print("Main computation PASS", out["plus"]["totals"])

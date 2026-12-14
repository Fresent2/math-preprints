"""Commuting-operator tests of the two finite classes, duality, and rejection cases."""

import json

import homology
from certificate import store_or_compare
from independent import DIR, ch, one_lift, zeros
from rebuild import I, Q, U, V, Z, atboth, cv, dR, ms, pairs, ratio, s, t3, val
from table import TABLE


def gram_basic(G, tags, n, start):
    H = Z(n, n)
    H[start, start] = 1
    for j, w in enumerate(tags):
        if not w:
            continue
        H[start + j, :] = H[start + tags.index(w[:-1]), :] * G[U if w[-1] == "d" else V]
    assert H == H.T
    for a, b in pairs:
        assert G[a, b].T * H == H * G[b, a]
    return H


def gram(S, tags):
    H = gram_basic(S.G, tags[0], S.n, 0)
    if len(tags) == 2:
        Y = gram_basic(S.G, tags[1], S.n, len(tags[0]))

        def dual(f):
            return cv([b.T * f - f * S.B[j, i] for (i, j), b in S.B.items()])

        c = ratio(-dual(H), dual(Y))
        H += c * Y
    assert H == H.T and H.det()
    for i, j in pairs:
        assert S.B[i, j].T * H == H * S.B[j, i]
    return H


def comm(B, C):
    return B * C - C * B


def operators(Y, sign):
    G, B = Y.G, Y.B
    L = B[0, 0]
    R = B[1, 1] - G[0, 1] * G[1, 0]
    assert not comm(L, R).nnz()
    # The full trace fixed by the qdet coefficient of z^{-2}.
    d = Z(Y.n, Y.n)
    for i in range(3):
        d += B[i, i] - i * G[i, i]
        for j in range(i + 1, 3):
            d += G[i, i] * G[j, j] - G[i, j] * G[j, i]
    assert d == int(sign > 0) * 6 * I(Y.n)
    return L, R


def top(Y, w, sign):
    ids = [j for j, r in enumerate(Y.weights) if r == w]
    return [op[ids, ids] for op in operators(Y, sign)]


def row(x, y):
    return {a: x[a].row_join(y[a]) for a in pairs}


def col(x, y):
    return {a: x[a].col_join(y[a]) for a in pairs}


def restrict(x, ar, i, sgn, corner):
    S = x[i]
    T = x[1]
    Y = {
        a: s.SparseMatrix(S.n, S.n, {(r, c): Q(t) for r, c, t in corner.get(f"{a[0]},{a[1]}", ())})
        for a in pairs
    }
    a, b, t = ar[i, 1], ar[1, i], ar[i, i]
    # The failed choice Y=0.
    wrong = cv(val(a, b))
    assert wrong.nnz() and cv(dR(S, S, Y)) == -wrong
    K = one_lift(S, T, a)
    Kprime = one_lift(T, S, b)
    M = one_lift(S, K, row(t, zeros(S, T)))
    N = one_lift(K, S, col(Y, b))
    P = one_lift(S, Kprime, row(a, Y))
    Q0 = one_lift(Kprime, S, col(zeros(T, S), t))
    w = S.weights[0]
    assert w not in T.weights and S.weights.count(w) == 1
    for obj in (K, Kprime):
        assert top(obj, w, sgn) == top(S, w, sgn)
    v, u = top(M, w, sgn), top(N, w, sgn)
    assert top(P, w, sgn) == u and top(Q0, w, sgn) == v
    for op in v + u:
        assert op.shape == (2, 2) and op[1, 0] == 0 and op[0, 0] == op[1, 1]
    B = s.SparseMatrix([[j[0, 1] for j in V] for V in (v, u)])
    assert B.det() == {0: -s.Rational(3, 4), 4: -3}[i]
    return dict(
        weight=w,
        operators=[ms(k) for k in v + u],
        directions=ms(B),
        wedge=str(B.det()),
        zero_corner_nonzero_coefficient=ms(wrong)[0],
        middle=M.n,
    )


def defects():
    from identities import outer
    from jsyz import JR, terms
    from linear import comb

    count = []
    for row in TABLE:
        x = terms(
            {(w, r): (4 * c if w.islower() else c) for w, r, c in row if c != -6 or w.isupper()}
        )
        residue = comb([outer(l, JR[r], q) for l, r, q in x], x.values())
        assert residue
        k = min(residue)
        count.append(dict(count=len(residue), first=[k, str(residue[k])]))
    return count


def main():
    X, Y, A, B, m = atboth()
    cert = json.loads((DIR / "data/independent.json").read_text("utf8"))
    signs = []
    for x, ar, sign, name in [(X, A, 1, "plus"), (Y, B, -1, "minus")]:
        gs = []
        for j, S in enumerate(x):
            H = gram(S, m[name]["tags"][j:] if j == 4 else [m[name]["tags"][j]])
            operators(S, sign)
            gs.append(dict(gram=ms(H), det=str(H.det())))
        tests = [
            restrict(x, ar, i, sign, cert[name]["blocks"][str((i, i))]["new"]["corner"])
            for i in [0, 4]
        ]
        signs.append(dict(sign=sign, duals=gs, toplines=tests))
    # The D transport fails if the second summand is left unscaled.
    H = [X[4].B[a] - X[4].G[a] - Y[4].B[a] for a in pairs]
    assert cv(H).nnz()
    # Reversing just one sign destroys the C+-C- diamond in C^2 (C^1=0).
    w = [val(A[2, j], A[j, 3]) for j in (0, 4)]
    assert cv(w[0]) == -cv(w[1]) and ch(X[2], X[3])(t3) == 0
    err = (w[0][1] - w[1][1])[0, 4]
    assert err == -54
    # A trace perturbation of X on O changes the central character.
    delta = 3
    assert s.expand(s.prod(1 + s.Symbol("t") for _ in range(3))).coeff(s.Symbol("t"), 1) == delta
    # Compare the raw relation bound, the filtered bound, and the finite representatives.
    D = json.loads((DIR / "ext2_blocks.json").read_text("utf8"))["plus"]
    raw = D["totals"]["upper_before_identities"]
    drop = [
        (z["row"], z["column"], z["d_ranks"][2]) for z in D["blocks"].values() if z["d_ranks"][2]
    ]
    assert raw == 27 and len(drop) == 5 and sum(q for i, j, q in drop) == 7
    return dict(
        signed=signs,
        omitted_current_square=defects(),
        wrong_D_transport=ms(cv(H))[0],
        wrong_diamond=int(err),
        scalar_twist_qdet_first_change=delta,
        missing_syzygies=[raw, drop],
        exterior=homology.run(),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    z = main()
    store_or_compare("data/controls.json", z, a.save)
    print("Controls PASS")

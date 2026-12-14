"""Coordinates for every reported example in the tensor basis of the paper.
Reconstruct both 64-dimensional representations. No archived input.
"""

import rebuild as rb
from certificate import key, store_or_compare
from fourth import d2_table
from higher import make3, make4, verify_psi
from linear import (
    LABELS,
    Module,
    Pair,
    Q,
    add,
    arrcomb,
    clean,
    cup,
    dense,
    deriv,
    highest,
    null,
    pairvec,
    product,
    readarr,
    relpair,
    sp,
    traceless,
    unpack,
    verify_mod,
    writearr,
    writemat,
)
from products import eta_data
from top import top_form


def setup():
    x, y, a, b, proof = rb.atboth()

    def convert(ys, ar):
        return (
            [
                Module(m, u.n, readarr(rb.dump(u.G)), readarr(rb.dump(u.B)))
                for m, u in zip(LABELS, ys)
            ],
            {k: readarr(rb.dump(z)) for k, z in ar.items()},
        )

    return convert(x, a), convert(y, b)


def e_ratio(Z, ar, i, k, m, n):
    p = Pair(Z[i], Z[k])
    q = null(p.d1.T).T * p.two([cup(ar[i, j], ar[j, k]) for j in (m, n)])
    assert q.rank() == 1 and not q[:, 0].is_zero_matrix and not q[:, 1].is_zero_matrix
    x = next(-q[j, 0] / q[j, 1] for j in range(q.rows) if q[j, 0])
    assert (q * sp.Matrix([1, x])).is_zero_matrix
    return clean(Q(x))


def extra_squares(X, A, sign=1):
    answers = []
    for cm in [2, 3]:
        t = cm - 1 - int(sign < 0)
        B = Module("B" + str(t), 8, X[0].g, arrcomb([X[0].g], [t]))
        verify_mod(B)
        Z = X + [B]
        ar = dict(A)
        for j in [1, cm]:
            for i, k in [(j, 5), (5, j)]:
                (v,) = Pair(Z[i], Z[k]).b1()
                ar[i, k] = v
        ar[5, 5] = traceless(B.g)
        ratios = []
        for i in [0, 4]:
            c = e_ratio(Z, ar, cm, 1, i, 5)
            d = e_ratio(Z, ar, 5, i, 1, cm)
            b = Q(e_ratio(Z, ar, i, 5, 1, cm)) / c
            assert e_ratio(Z, ar, 1, cm, i, 5) == Q(d) / b
            ratios.append(Q(c) * d / b)
            scales = [1, b, c, d]
            adj = dict(ar)
            for (u, v), x in zip([(cm, i), (i, cm), (cm, 5), (5, cm)], scales):
                adj[u, v] = arrcomb([ar[u, v]], [x])
            inds = [i, 1, cm, 5]
            dims = []
            for j, k in product(inds, repeat=2):
                p = Pair(Z[j], Z[k])
                v = p.check()
                assert v[-2] == int((j, k) in adj)
                if (j, k) in adj:
                    assert not deriv(Z[j], Z[k], adj[j, k])
                    assert p.d0.row_join(p.one([adj[j, k]])).rank() == p.d0.rank() + 1
                mids = [m for m in inds if (j, m) in adj and (m, k) in adj]
                P = p.two([cup(adj[j, m], adj[m, k]) for m in mids])
                r = p.d1
                D = p.three([pairvec(d2_table(p.S, p.T, z)) for z in p.c2])
                assert (D * r.row_join(P)).is_zero_matrix
                full = D.cols - D.rank() - r.rank()
                image = r.row_join(P).rank() - r.rank()
                assert image == (0 if j == k else len(mids) - 1)
                assert r.row_join(P * sp.ones(len(mids), 1)).rank() == r.rank()
                if j != k:
                    assert image == full
                dims.append([j, k, D.cols, r.rank(), D.rank(), full, image])
            answers.append(
                dict(
                    C=cm,
                    hub=i,
                    t=t,
                    scale=list(map(str, scales)),
                    ratio=str(ratios[-1]),
                    extra_arrows={
                        key(a, b): writearr(y) for (a, b), y in ar.items() if 5 in (a, b)
                    },
                    ranks=dims,
                )
            )
        assert len(set(ratios)) == 1
    return answers


def overview(X, A, sign=1):
    for x in X:
        verify_mod(x)
    diff = {}
    for i, k in [(1, 1), (4, 0), (0, 0), (2, 3), (4, 4), (0, 4), (2, 4), (4, 3)]:
        S, T = X[i], X[k]
        p = Pair(S, T)
        mids = [j for j in range(5) if (i, j) in A and (j, k) in A]
        cols = p.two([cup(A[i, j], A[j, k]) for j in mids])
        d2 = p.three([pairvec(d2_table(S, T, x)) for x in p.c2])
        q = dict(d0=dense(p.d0), d1=dense(p.d1), d2=dense(d2), mid=mids, products=dense(cols))
        if i == k and i in (0, 4):
            y, v = eta_data(X, A, i)
            if i == 0:
                y = arrcomb([S.b], [Q(3, 4)])
                v = relpair(A[i, i], y)
            pi = p.two([pairvec(v)])
            dual = next(z.T for z in null(p.d1.T).columnspace() if (z.T * pi)[0])
            dual = dual / (dual * pi)[0]
            assert not add(deriv(S, T, y), cup(A[i, 1], A[1, i]))
            assert (dual * pi)[0] == 1 and (dual * p.d1).is_zero_matrix
            q.update(eta=dense(pi), Y=dense(p.one([y])), detect=dense(dual))
        diff[key(i, k)] = q
    psi = {}
    for i, k in [(0, 4), (4, 0)]:
        v = verify_psi(X, A, i, k)
        v["det"] = str(unpack(v["columns"]).det())
        psi[key(i, k)] = v
    vertices = []
    for i, k in [
        (0, 4),
        (4, 0),
        (2, 3),
        (3, 2),
        (0, 2),
        (0, 3),
        (4, 2),
        (4, 3),
        (2, 0),
        (3, 0),
        (2, 4),
        (3, 4),
        (2, 2),
        (3, 3),
    ]:
        p = Pair(X[i], X[k])
        cols = make3(X, A, i, k)
        D = p.three([pairvec(d2_table(p.S, p.T, x)) for x in p.c2])
        W = p.three(list(map(pairvec, cols)))
        assert D.row_join(W).rank() == D.rank() + len(cols)
        Y = make4(X, A, i, k)
        vertices.append(
            dict(
                i=i,
                k=k,
                d2=dense(D),
                third=dense(W),
                fourth=[
                    [[*index, str(value)] for index, value in sorted(pairvec(m).items())] for m in Y
                ],
            )
        )
    S = X[4]
    (v,) = highest(S, S, (4, -2, -2))
    z = top_form(S, S, v)
    assert z
    return dict(
        examples=diff,
        psi=psi,
        nonzero=vertices,
        top=dict(vector=writemat(v), result=writemat(z)),
        squares=extra_squares(X, A, sign),
    )


def generate():
    a, b = setup()
    return dict(plus=overview(*a), minus=overview(*b, -1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    data = generate()
    store_or_compare("data/coordinates.json", data, a.save)
    print("Tensor coordinates PASS")

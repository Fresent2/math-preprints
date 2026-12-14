"""Resonant End(Sym^m) models, tangent classes and exact comparison with W tensor W.
The independent construction uses monomials, traceless matrix units, and ordinary
contragredient evaluation, with no generators read from the archive.
"""

import argparse
from itertools import product
from math import comb as binom
from math import factorial

from certificate import inv, store_or_compare
from coordinates import setup
from linear import (
    IJ,
    Module,
    Pair,
    Q,
    add,
    bracket,
    clean,
    comb,
    coord,
    cup,
    dact,
    dense,
    deriv,
    hsh,
    matrix,
    mul,
    null,
    pairvec,
    prodmat,
    scale,
    sub,
    unit,
    vec,
    verify_mod,
    writearr,
    writemat,
)
from products import eta_data


def powers(n, m):
    if n == 1:
        yield (m,)
    else:
        for k in range(m, -1, -1):
            for s in powers(n - 1, m - k):
                yield (k, *s)


def trace(x):
    return sum(w for (i, j), w in x.items() if i == j)


def circle(g, n):
    t = scale(Q(1, n), add(*(g[i, i] for i in range(n))))
    return {(i, j): sub(x, t) if i == j else x for (i, j), x in g.items()}


def monomials(n, m):
    basis = list(powers(n, m))
    d = len(basis)
    assert d == binom(m + n - 1, m)
    M = {}
    for i, j in product(range(n), repeat=2):
        M[i, j] = {}
        for s, v in enumerate(basis):
            if v[j]:
                w = list(v)
                w[i] += 1
                w[j] -= 1
                M[i, j][basis.index(tuple(w)), s] = v[j]
    return basis, M


def create(n, m, nu, b):
    basis, E = monomials(n, m)
    d = len(basis)
    a = b + m - 1 + nu
    kappa = 2 * nu - n
    ident = unit(d)
    last = (d - 1, d - 1)
    # Off diagonal matrix units and E_{rr}-E_{d-1,d-1}, in row order.
    keys = list(product(range(d), repeat=2))[:-1]
    F = [{(i, j): 1} if i != j else {(i, j): 1, last: -1} for i, j in keys]
    keyid = {k: r for r, k in enumerate(keys)}

    def split(x):
        z = clean(Q(trace(x), d))
        return z, {keyid[p]: t for p, t in sub(x, scale(z, ident)).items() if p != last}

    def flat(columns):
        return {(i, j): q for j, c in enumerate(columns) for i, q in c.items()}

    def B(i, j, x):
        return add(
            scale(a, mul(E[i, j], x)),
            scale(-b, mul(x, E[i, j])),
            scale(-1, add(*(prodmat(E[p, j], x, E[i, p]) for p in range(n)))),
        )

    g, u, y, alpha, beta = {}, {}, {}, {}, {}
    for (i, j), e in E.items():
        assert add(*(mul(E[p, j], E[i, p]) for p in range(n))) == add(
            scale(m if i == j else 0, ident), scale(m - 1, e)
        )
        assert add(*(mul(E[i, p], E[p, j]) for p in range(n))) == scale(m + n - 1, e)
        g[i, j] = flat([split(bracket(e, x))[1] for x in F])
        t = [split(B(i, j, x)) for x in F]
        u[i, j] = flat([v for _, v in t])
        z = [split(mul(e, x)) for x in F]
        y[i, j] = flat([v for _, v in z])
        beta[i, j] = {(0, r): q for r, (q, _) in enumerate(z) if q}
        alpha[i, j] = flat([split(e)[1]])
        assert scale(nu, alpha[i, j]) == flat([split(B(i, j, ident))[1]])
        assert scale(nu - n, beta[i, j]) == {(0, r): q for r, (q, _) in enumerate(t) if q}
        assert split(B(i, j, ident))[0] == (Q(m * nu, n) - m if i == j else 0)
    u = circle(u, n)
    y = circle(y, n)
    assert g == circle(g, n) and alpha == circle(alpha, n) and beta == circle(beta, n)
    top = (0, n - 1)
    down = (n - 1, 0)
    up = ident
    dn = ident
    ss = []
    for k in range(m):
        v = mul(E[top], up)
        w = mul(E[down], dn)
        assert B(*top, up) == scale(nu + k, v)
        adj = add(
            scale(a, mul(up, E[top])),
            scale(-b, mul(E[top], up)),
            scale(-1, add(*(prodmat(E[0, p], up, E[p, n - 1]) for p in range(n)))),
        )
        assert adj == scale(nu - n - k, v)
        lower = Q(trace(mul(w, v)), trace(mul(dn, up)))
        assert lower > 0
        assert trace(mul(dn, B(*down, v))) == (nu - n - k) * lower * trace(mul(dn, up))
        ss.append(
            dict(k=k, up=str(nu + k), down=str(clean((nu - n - k) * lower)), ratio=str(lower))
        )
        up, dn = v, w
    assert up == {(0, d - 1): factorial(m)}
    assert mul(beta[down], alpha[top]) == {(0, 0): Q(ss[0]["ratio"])}
    # Verify both highest relations in the positive corner for arbitrary nu,
    # and their first normal derivatives, including the path through the scalar.
    for r, s, z in [((0, n - 2), top, (0, n - 2)), (top, (1, n - 1), (1, n - 1))]:

        def wedge(x, y):
            return sub(mul(x[r], y[s]), mul(x[s], y[r]))

        def lin(h):
            return sub(mul(g[top], h[z]), mul(h[top], g[z]))

        c = wedge(alpha, beta)
        assert c and not add(wedge(u, u), lin(u), scale(nu * (nu - n), c))
        assert not add(wedge(u, y), wedge(y, u), lin(y), scale(kappa, c))
        assert not add(wedge(y, y), c)
        assert not wedge(g, alpha) and not wedge(beta, g)
        assert not wedge(g, g)
        assert not add(wedge(g, u), wedge(u, g), lin(g))
    idx = keyid[0, d - 1]
    assert g[0, 0][idx, idx] == m and (idx, idx) not in g[1, 1]
    assert y[1, 1][idx, idx] == -Q(m, n)
    info = dict(
        n=n,
        m=m,
        nu=str(nu),
        a=str(a),
        b=str(b),
        dimE=d,
        transition=ss,
        column_index=idx,
        internal_action_hash=hsh([writearr(x) for x in [g, u, alpha, beta, y]]),
    )
    if nu in (0, n):
        y = {k: scale(Q(1, kappa), x) for k, x in y.items()}
        info["wedge"] = str(clean(m * y[1, 1][idx, idx]))
        assert Q(info["wedge"]) == -Q(m * m, n * kappa)
    return (g, u, alpha, beta, y), info


def connect(tensor, i, m, nu, b):
    X, A = tensor
    S = X[i]
    (g, u, alpha, beta, y), info = create(3, m, nu, b)
    G = {p: add(x, scale(2, unit(S.n))) if p[0] == p[1] else x for p, x in g.items()}
    T = Module("symmetric", S.n, G, u)
    verify_mod(T)
    assert not add(deriv(T, T, y), cup(alpha, beta))
    h = Pair(S, T).c0
    k = null(matrix([vec({p: dact(S.b[p], T.b[p], z) for p in IJ}) for z in h]))
    assert k.cols == 1
    F = comb(h, k[:, 0])
    top = info["column_index"]
    F = scale(Q(1, F[0, top]), F)
    rev = inv(F, S.n)
    assert mul(F, rev) == mul(rev, F) == unit(S.n)
    for p in IJ:
        assert not dact(S.g[p], T.g[p], F) and not dact(S.b[p], T.b[p], F)
    a = {p: mul(F, x) for p, x in alpha.items()}
    b0 = {p: mul(x, rev) for p, x in beta.items()}
    aa = coord([vec(a)], [vec(A[i, 1])])[0, 0]
    bb = coord([vec(b0)], [vec(A[1, i])])[0, 0]
    assert aa * bb == (Q(27, 4) if i == 0 else -Q(27, 4))
    yy = {p: prodmat(F, x, rev) for p, x in y.items()}
    assert not add(deriv(S, S, yy), cup(a, b0))
    Y, eta = eta_data(X, A, i)
    z = cup(A[i, i], yy)
    assert yy[1, 1][0, 0] * m == Q(info["wedge"])
    diff = sub(pairvec(eta), scale(Q(aa * bb), z))
    eq = Pair(S, S)
    cols = eq.two([z, pairvec(eta), diff])
    left = null(eq.d1.T).T
    assert not (left * cols[:, 0]).is_zero_matrix and (left * cols[:, 2]).is_zero_matrix
    ans = eq.d1.gauss_jordan_solve(cols[:, 2])[0]
    ans = ans.subs({x: 0 for x in ans.free_symbols})
    assert eq.d1 * ans == cols[:, 2]
    out = []
    for delta in [0, 1, -1, 3, -3, Q(5, 7)]:
        U = S.shift(delta)
        p = Pair(U, S)
        c = p.two([cup(a, b0), z])
        d = p.one([yy])
        assert c[:, 0] - delta * c[:, 1] == -p.d1 * d
        rk = p.d1.rank()
        assert p.d1.row_join(c[:, 1]).rank() == rk + 1
        assert p.d1.row_join(c[:, 0]).rank() == rk + (1 if delta else 0)
        out.append(
            dict(delta=str(delta), d1_rank=rk, path_mod=int(delta != 0), divided_class_mod=1)
        )
    info.update(
        vertex=S.name,
        F=writemat(F),
        F_inverse=writemat(rev),
        tensor_a_over_alpha=str(aa),
        tensor_b_over_beta=str(bb),
        eta_over_zeta=str(aa * bb),
        tensor_normal_lift=writearr(yy),
        corner_change=dense(ans),
        tests=out,
    )
    return info


def execute():
    # The minus convention translates u by -g. All normal lifts keep b fixed.
    both = setup()
    links = {}
    for k, t in enumerate(both):
        links[str(1 - 2 * k)] = [connect(t, 0, 1, 3, -k), connect(t, 4, 2, 0, 1 - k)]
    cases = []
    for n, m, nu, b in [
        (3, 3, 0, -1),
        (3, 3, 3, 0),
        (4, 1, 4, -2),
        (4, 2, 0, 1),
        (4, 2, 4, Q(4, 3)),
        (5, 1, 0, -1),
        (5, 2, Q(-1, 2), 2),
        (3, 2, 1, 2),
        (3, 2, -1, 1),
        (3, 2, 4, 1),
        (3, 2, Q(3, 2), 0),
    ]:
        cases.append(create(n, m, nu, b)[1])
    return dict(links=links, additional_tests=cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    store_or_compare("data/resonance.json", execute(), opt.save)

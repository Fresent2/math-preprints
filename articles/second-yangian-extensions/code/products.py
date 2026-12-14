from identities import NAME, evaluate_letters, evaluate_r
from linear import (
    Pair,
    accum,
    add,
    arrcomb,
    cup,
    defaultdict,
    deriv,
    prodmat,
    product,
    relpair,
    sp,
    stack,
    sub,
)

"""Bridge from second obstructions to third Yoneda products."""


def adj_letters(U):
    return {k: U[ij] for k, ij in NAME.items()} | {
        "h": sub(U[0, 0], U[1, 1]),
        "k": sub(U[1, 1], U[2, 2]),
    }


def cross(W, A, Y, B):
    """Top-right block of a word for diagonal actions A,B and arrow Y."""
    out = {}
    for t, k in enumerate(W):
        if k.isupper():
            continue
        accum(out, 1, prodmat(*(A[x] for x in W[:t]), Y[k], *(B[x] for x in W[t + 1 :])))
    return out


def deriv_L(S, M, T, L, x, z, left=True):
    """Off-diagonal of a syzygy for a one-step change of target or source."""
    A, B, C = [evaluate_letters(X) for X in [S, M, T]]
    X = adj_letters(x)
    y = {}
    for (l, r, s), t in L.items():
        if left:
            h = cross(l, A, X, B)
            if h:
                v = evaluate_r(M, T, r, z)
                accum(y, t, prodmat(h, v, *(C[k] for k in s)))
        else:
            h = cross(s, B, X, C)
            if h:
                v = evaluate_r(S, M, r, z)
                accum(y, t, prodmat(*(A[k] for k in l), v, h))
    return y


def eta_data(X, A, i):
    p = Pair(X[i], X[i])
    w = p.two([cup(A[i, 1], A[1, i])])
    z = p.d1.gauss_jordan_solve(-w)[0]
    y = arrcomb(p.c1, z.subs({s: 0 for s in z.free_symbols}))
    assert not add(deriv(p.S, p.T, y), cup(A[i, 1], A[1, i]))
    assert not cup(A[i, i], A[i, 1]) and not cup(A[1, i], A[i, i])
    return y, relpair(A[i, i], y)


def words3(i, k, A):
    return [
        (i, a, b, k)
        for a, b in product(range(5), repeat=2)
        if (i, a) in A and (a, b) in A and (b, k) in A
    ]


def generated(paths, A):
    direct = []
    for t in (0, 1):
        group = defaultdict(list)
        for j, w in enumerate(paths):
            if len(w) != 4:
                continue
            if w[t] == w[t + 2]:
                z = sp.zeros(len(paths), 1)
                z[j] = 1
                direct.append(z)
            else:
                key = w[: t + 1] + w[t + 2 :]
                group[key].append(j)
        for js in group.values():
            z = sp.zeros(len(paths), 1)
            for j in js:
                z[j] = 1
            direct.append(z)
    return stack(direct, len(paths))

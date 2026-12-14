"""Nested nonprincipal Schur complements of oscillator dressings.
No Fock truncation. For the leading tests we discard only spectral powers
above the stated order, keeping exact normal-ordered Weyl polynomials.
"""

from weyl7 import *
from itertools import count


def power(A, d=0):
    return {k: {(a - d, b, q, p): c for (a, b, q, p), c in f.items()} for k, f in A.items()}


def leading(A, j=0):
    return {
        k: t
        for k, f in A.items()
        if (t := {(q, p): c for (a, b, q, p), c in f.items() if a == -j})
    }


def trim(A, d):
    return {k: t for k, f in A.items() if (t := {w: c for w, c in f.items() if w[0] >= -d})}


def sub(A, U, V):
    a = {v: i for i, v in enumerate(U)}
    b = {v: i for i, v in enumerate(V)}
    return {(a[i], b[j]): f for (i, j), f in A.items() if i in a and j in b}


def trunc(d, *terms):
    Z = terms[0]
    for B in terms[1:]:
        out = defaultdict(lambda: defaultdict(int))
        for (a, h), f in Z.items():
            for (h1, b), g in B.items():
                if h1 != h:
                    continue
                r = out[a, b]
                for (u, v, q, p), i in f.items():
                    for (x, y, c, e), j in g.items():
                        if u + x < -d:
                            continue
                        for (t, w), k in normal(p, c).items():
                            r[u + x, v + y, tuple(sorted(q + t)), tuple(sorted(w + e))] += (
                                i * j * k
                            )
        Z = {k: t for k, v in out.items() if (t := {a: b for a, b in v.items() if b})}
    return Z


def inv(A, p, d):
    assert leading(A) == leading(eye(p))
    W = eye(p)
    R = matadd(W, ms(-1, A))
    for j in range(d):
        W = matadd(eye(p), trunc(d, R, W))
    assert trunc(d, A, W) == trunc(d, W, A) == eye(p)
    return W


def schur(A, n, p, d):
    I = list(range(p))
    J = list(range(n - p, n))
    U = list(range(p, n - p))
    H = sub(A, I, J)
    F = inv(H, p, d)
    D = matadd(sub(A, U, U), ms(-1, trunc(d, sub(A, U, J), F, sub(A, I, U))))
    assert not leading(D)
    return power(D, -1), H


def tower(ps, m, c=1, depth=0, wrong=False):
    d = len(ps)
    n = 2 * sum(ps) + m
    offset = 0
    H = {}
    alpha = [0] * n
    Bs = []
    pairs = []
    for j, p in enumerate(ps):
        A = list(range(offset, offset + p))
        B = list(range(n - offset - p, n - offset))
        Bs.append(B)
        pairs.append((A, B))
        for i, b in zip(A, B):
            s = (-1) ** (d - j)
            H[i, b] = term(-d, c=s)
            alpha[i] = d - j
            alpha[b] = d - j
            if c:
                H[b, i] = term(-d, c=s * c)
        offset += p
    assert c in (0, 1)
    if c:
        for i in range(offset, offset + m):
            H[i, i] = term(-d, c=(-1) ** (i - offset))
    seq = count()
    weights = {}
    U = H
    # Outermost oscillator is applied last.
    for j in reversed(range(d)):
        B = sum(Bs[: j + 1], []) if not wrong else Bs[j]
        A = [i for i in range(n) if i not in B]
        P = {}
        Q = {}
        for i in A:
            for b in B:
                t = next(seq)
                P[i, b] = term(p=(t,))
                Q[b, i] = term(q=(t,))
                weights[t] = (alpha[b] - alpha[i], 2 - alpha[b] + alpha[i])
        for b in B:
            alpha[b] -= 2
        L = mm(
            matadd(eye(n), P), {(i, i): term(-int(i in B)) for i in range(n)}, matadd(eye(n), Q)
        )
        R = mm(
            matadd(eye(n), ms(-1, Q)),
            {(i, i): term(int(i in B)) for i in range(n)},
            matadd(eye(n), ms(-1, P)),
        )
        assert mm(L, R) == mm(R, L) == eye(n)
        validate(L, n, True)
        # Later factors can decrease the order by at most one per factor.
        U = trunc(d + depth + j, trunc(d + depth + j + 1, L, U), bar(R))
    bound = d + depth
    assert all(a <= 0 for M in U.values() for a, b, q, p in M)
    if wrong:
        return leading(U)
    gaps = Counter()
    for (i, l), f in U.items():
        for (a, b, q, p), z in f.items():
            deg = sum(weights[t][0] for t in q) + sum(weights[t][1] for t in p)
            gap = 2 * (-a - d) + alpha[i] - alpha[l] - deg
            assert gap >= 0 and gap % 2 == 0
            gaps[gap] += 1
    Q = U
    r = n
    heads = []
    counts = []
    for j, p in enumerate(ps):
        assert leading(Q) == {(i, r - p + i): {((), ()): 1} for i in range(p)}
        heads.append(p)
        counts.append(sum(map(len, Q.values())))
        Q, H = schur(Q, r, p, bound - j)
        r -= 2 * p
    assert r == m
    end = {(i, i): {((), ()): (-1) ** i} for i in range(m)} if c else {}
    assert leading(Q) == end
    if not c:
        assert not Q
    res = dict(
        ranks=ps,
        n=n,
        m=m,
        c=c,
        checked_through=bound,
        counts=counts,
        terminal_terms=sum(map(len, Q.values())),
        weights=dict(gaps),
    )
    return res, U


def all_towers():
    records = []
    for ps, m, c, extra in [
        ((1, 1), 0, 1, 1),
        ((1, 0), 1, 1, 2),
        ((1, 1), 1, 0, 1),
        ((1, 1), 2, 1, 0),
        ((1, 0, 1), 0, 1, 0),
    ]:
        rec, _ = tower(ps, m, c, extra)
        wrong = tower(ps, m, c, 0, True)
        assert not wrong
        rec["noncumulative_wrong_constant_zero"] = True
        records.append(rec)
        normal.cache_clear()
    return records

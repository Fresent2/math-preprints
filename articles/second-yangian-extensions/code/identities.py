"""Free algebra calculation of identities among relations.
Lower case letters are degree-one currents, upper case letters Lie generators.
Normal form places Lie generators at the right in alphabetical order.
The two letter weights are the simple-root coordinates.
"""

from functools import cache

from linear import (
    Q,
    accum,
    basis,
    bracket,
    clean,
    comb,
    dact,
    matrix,
    null,
    prodmat,
    product,
    sub,
)

ALPH = "abcdefhk"
NAME = {"a": (0, 1), "b": (1, 2), "c": (2, 1), "d": (1, 0), "e": (0, 2), "f": (2, 0)}
W = {
    "a": (1, 0),
    "b": (0, 1),
    "c": (0, -1),
    "d": (-1, 0),
    "e": (1, 1),
    "f": (-1, -1),
    "h": (0, 0),
    "k": (0, 0),
}


def wt(w):
    return tuple(sum(W[k.lower()][i] for k in w) for i in range(2))


def basis_3():
    return {
        **{k: {ij: 1} for k, ij in NAME.items()},
        "h": {(0, 0): 1, (1, 1): -1},
        "k": {(1, 1): 1, (2, 2): -1},
    }


@cache
def struct(a, b):
    x, y = a.lower(), b.lower()
    M = basis_3()
    z = bracket(M[x], M[y])
    u = {k: z[r] for k, r in NAME.items() if r in z}
    if (0, 0) in z:
        u["h"] = z[0, 0]
    if (2, 2) in z:
        u["k"] = -z[2, 2]
    assert comb([M[k] for k in u], u.values()) == z
    return {(k.upper() if a.isupper() and b.isupper() else k): v for k, v in u.items()}


@cache
def normal(w):
    for i, (a, b) in enumerate(zip(w, w[1:])):
        if a.isupper() and (b.islower() or a > b):

            def rec(x):
                return normal(w[:i] + x + w[i + 2 :])

            out = dict(rec(b + a))
            for k, t in struct(a, b).items():
                accum(out, t, rec(k))
            return out
    return {w: 1}


def outer(l, poly, r):
    return comb([normal(l + w + r) for w in poly], poly.values())


def ad(x, poly):
    return sub(outer(x, poly, ""), outer("", poly, x))


def relations():
    """Generate independent lowering descendants of the two highest equations."""
    base = [{"ae": 1, "ea": -1, "aE": 1, "eA": -1}, {"eb": 1, "be": -1, "bE": 1, "eB": -1}]
    ans = {}
    for i, x in enumerate(base):
        assert not ad("A", x) and not ad("B", x)
        Q = [("", x)]
        got = {}
        j = 0
        while j < len(Q):
            w, y = Q[j]
            j += 1
            if not y:
                continue
            if len(basis(list(got.values()) + [y])) == len(got):
                continue
            got[w] = y
            for letter in "DC":
                Q.append((w + letter, ad(letter, y)))
        assert len(got) == 10
        for w, y in got.items():
            assert len(set(map(wt, y))) == 1
            ans[str(i) + w] = y
    assert len(basis([{k: v for k, v in f.items() if k.islower()} for f in ans.values()])) == 20
    return ans


REL = relations()


def evaluate_letters(M):
    return {
        case(k): X[ij] for case, X in [(str.lower, M.b), (str.upper, M.g)] for k, ij in NAME.items()
    } | {
        "h": sub(M.b[0, 0], M.b[1, 1]),
        "k": sub(M.b[1, 1], M.b[2, 2]),
        "H": sub(M.g[0, 0], M.g[1, 1]),
        "K": sub(M.g[1, 1], M.g[2, 2]),
    }


def evaluate_r(S, T, r, x):
    out = x[int(r[0])]
    for k in r[1:]:
        out = dact(S.g[NAME[k.lower()]], T.g[NAME[k.lower()]], out)
    return out


def evaluate(S, T, L, x):
    """Value of a relation cochain on the identity L."""
    A = evaluate_letters(S)
    B = evaluate_letters(T)
    y = {}
    for (l, r, s), t in L.items():
        z = evaluate_r(S, T, r, x)
        if z:
            accum(y, t, prodmat(*(A[k] for k in l), z, *(B[k] for k in s)))
    return y


def words(need):
    for r, poly in REL.items():
        u, v = wt(next(iter(poly)))
        delta = (need[0] - u, need[1] - v)
        for n in (2, 1, 0):
            for nG in range(n + 1):
                for tup in product(ALPH, repeat=n):
                    z = "".join(tup)
                    if wt(z) != delta:
                        continue
                    end = z[n - nG :].upper()
                    if "".join(sorted(end)) != end:
                        continue
                    for offset in range(n - nG + 1):
                        yield z[:offset], r, z[offset : n - nG] + end


def expand(L):
    return comb([outer(l, REL[r], s) for l, r, s in L], L.values())


def syz(need):
    triples = list(words(need))
    A = matrix([outer(l, REL[r], s) for l, r, s in triples])
    K = null(A)
    result = []
    for i in range(K.cols):
        x = {k: clean(Q(t)) for k, t in zip(triples, K[:, i]) if t}
        assert not expand(x)
        result.append(x)
    return A, K, triples, result

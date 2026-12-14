"""Symbol in current degree 8 for the last potentially visible differential.
A marked vector lies in Sym^4(V) x V^* or the dual realization,
with the highest line of weight (4,1) or (1,4). Only the kernel of
contraction is generated. Coordinates in the larger tensor space suffice.
"""

from functools import cache

from fourth import s6coeff
from identities import ad, basis_3, normal, struct
from linear import accum, add, comb, inc, matrix, pivots, scale, trans
from syzygy4 import act, operate, rewrite_j, s6cols, s_33, words_of_wt
from table import SWAP


def rows4():
    pos = [(w, r, t) for (w, r), t in zip(s6cols(), s6coeff, strict=True) if t]
    neg = [
        (w.translate(SWAP), r.translate(SWAP), t * (-1) ** w.lower().count("e")) for w, r, t in pos
    ]
    return [s_33(), pos, neg]


def act_sym(matrix, k):
    u = {}
    for (i, j), c in matrix.items():
        if not k.count(j):
            continue
        v = list(k)
        v.remove(j)
        v.append(i)
        inc(u, tuple(sorted(v)), c * k.count(j))
    return u


@cache
def act3(a, m):
    y, x, z = m
    g = basis_3()[a.lower()]
    h = scale(-1, trans(g))
    if y:
        g, h = h, g
    return add(
        {(y, v, z): c for v, c in act_sym(g, x).items()},
        {(y, x, v): c for v, c in act_sym(h, z).items()},
    )


@cache
def m3(r):
    y = int(r[0])
    x = {(y, (y * 2,) * 4, (2 - y * 2,)): 1}
    for a in r[1:]:
        x = comb([act3(a, m) for m in x], x.values())
    return x


def lie_left(x, V):
    ans = {}
    for (w, r), b in V.items():
        for i, y in enumerate(w):
            for v, c in struct(x, y).items():
                inc(ans, (w[:i] + v + w[i + 1 :], r), b * c)
        for m, c in act3(x, r).items():
            inc(ans, (w, m), b * c)
    return ans


def lower_left(V, word):
    for x in word:
        V = lie_left(x, V)
    return V


@cache
def leading4(k):
    ans = {}
    for w, r, b in rows4()[k]:
        if not w.islower():
            continue
        for v, t in m3(r).items():
            inc(ans, (w, v), b * t)
    return ans


def leading_substitute(k, w, r):
    out = {}
    for (s, m), c in lower_left(leading4(k), r).items():
        for v, t in rewrite_j(w + s).items():
            if v.islower() and len(v) == len(w + s):
                inc(out, (v, m), t * c)
    return out


def columns33():
    # all words of length three in g times a lowered V(3,3) generator
    for d in range(3):
        for c in range(3):
            for r in sorted(
                set(map("".join, __import__("itertools").permutations("D" * d + "C" * c)))
            ):
                for v in words_of_wt(3, (1 + d, 1 + c)):
                    yield (0, v, r)


def candidate60():
    # 30 bb s6 - 5(eb+be)D s6 + ee DD s6
    return [(1, "bb", "", 30), (1, "eb", "D", -5), (1, "be", "D", -5), (1, "ee", "DD", 1)]


def candidate06():
    # 30 aa s6 + 5(ea+ae)C s6 + ee CC s6
    return [(2, "aa", "", 30), (2, "ea", "C", 5), (2, "ae", "C", 5), (2, "ee", "CC", 1)]


def special(col):
    return comb([leading_substitute(k, w, r) for k, w, r, c in col], [c for k, w, r, c in col])


def kernel_witness(verbose=False):
    descs = list(columns33())
    cols = [leading_substitute(*q) for q in descs] + [
        special(candidate06()),
        special(candidate60()),
    ]
    A = matrix(cols)
    if verbose:
        print("shape", A.shape, flush=True)
    p = pivots(A)
    assert A.cols - 1 not in p
    subm = A[:, p]
    q = pivots(subm.T)
    c = -subm[q, :].inv() * A[q, -1:]
    assert (subm * c + A[:, -1:]).is_zero_matrix
    co = {
        str(label): str(x)
        for label, x in zip([descs[j] if j < len(descs) else "06" for j in p], c)
        if x
    }
    if verbose:
        print("rank", len(p), "used", len(co), co, flush=True)
    return dict(
        shape=list(A.shape),
        rank=len(p),
        other_columns=co,
        constant=candidate60(),
        other_extreme=candidate06(),
        zero_residual=True,
    )


def test_highest4():
    for k in range(3):
        for root in "AB":
            result = {}
            for (word, m), c in lie_left(root, leading4(k)).items():
                for w, t in rewrite_j(word).items():
                    d = sum(a.islower() for a in w)
                    terms = {m: 1}
                    for g in reversed(w[d:]):
                        terms = comb([act3(g, a) for a in terms], terms.values())
                    for v, t0 in terms.items():
                        inc(result, (w[:d], v), c * t * t0)
            assert not result, (k, root, list(result.items())[:2])


def marked4(k):
    a = {}
    for w, r, t in rows4()[k]:
        v = {("", m, ""): c for m, c in m3(r).items()}
        if w.isupper():
            v = operate(v, "", w)
        else:
            for u in reversed(w):
                v = act(u, v)
        accum(a, t, v)
    return a


def raise3(x, z):
    out = {}
    for (l, r, s), t in z.items():
        for m, u in act3(x, r).items():
            inc(out, (l, m, s), t * u)
        for w, b in ad(x, {s: 1}).items():
            inc(out, (l, r, w), t * b)
        for w, b in ad(x, {l: 1}).items():
            inc(out, (w, r, s), t * b)
    return out


def push3(g, r, s):
    if not g:
        return {(r, s): 1}
    out = {}
    for (label, w), t in push3(g[1:], r, s).items():
        for x, c in act3(g[0], label).items():
            inc(out, (x, w), t * c)
        for y, b in normal(g[0] + w).items():
            inc(out, (label, y), t * b)
    return out


def reduce_mark3(z):
    out = {}
    for (l, r, s), x in z.items():
        for w, t in rewrite_j(l).items():
            n = sum(i.islower() for i in w)
            for (p, y), q in push3(w[n:], r, s).items():
                for m, c in rewrite_j(y).items():
                    inc(out, (w[:n], p, m), x * t * q * c)
    return out


def universal4():
    checks = []
    for k in range(3):
        a = marked4(k)
        status = []
        for root in "AB":
            z = raise3(root, a)
            reduced = reduce_mark3(z)
            assert not reduced, (k, root, len(reduced), list(reduced.items())[:2])
            status.append([len(z), len(reduced)])
        checks.append(status)
    return checks

"""An alternative calculation in J generators. Formal polynomial search."""

from identities import ALPH, NAME, REL, ad, evaluate_letters, normal, outer, words
from linear import Module, Q, accum, add, comb, inc, matrix, null, prodmat, scale, sub


def prod(A, B):
    ans = {}
    for a, t in A.items():
        for b, u in B.items():
            accum(ans, t * u, normal(a + b))
    return ans


def com(A, B):
    return sub(prod(A, B), prod(B, A))


def g_ij(i, j):
    if i == j:
        return [
            dict(H=Q(2, 3), K=Q(1, 3)),
            dict(H=Q(-1, 3), K=Q(1, 3)),
            dict(H=Q(-1, 3), K=Q(-2, 3)),
        ][i]
    return {next(k.upper() for k, x in NAME.items() if x == (i, j)): 1}


def q_ij(i, j):
    return add(*(prod(g_ij(i, m), g_ij(m, j)) for m in range(3)))


def change(x):
    if x in NAME:
        q = q_ij(*NAME[x])
    elif x == "h":
        q = sub(q_ij(0, 0), q_ij(1, 1))
    else:
        q = sub(q_ij(1, 1), q_ij(2, 2))
    return add({x: 1}, scale(Q(-1, 2), q))


def jrelations():
    ans = {}
    for i, (a, b) in enumerate([("a", "e"), ("e", "b")]):
        ans[str(i)] = sub(
            {a + b: 1, b + a: -1}, scale(Q(1, 4), com(q_ij(*NAME[a]), q_ij(*NAME[b])))
        )
        z = {}
        for w, s in ans[str(i)].items():
            if w.isupper():
                inc(z, w, s)
            else:
                accum(z, s, prod(change(w[0]), change(w[1])))
        assert z == REL[str(i)]
    for r in REL:
        x = ans[r[0]]
        for c in r[1:]:
            x = ad(c, x)
        ans[r] = x
    return ans


JR = jrelations()


def getparts(need):
    cur = []
    G = []
    for l, r, s in words(need):
        if not l and len(s) == 2 and s.islower():
            cur.append((s, r))
        if not l and not any(c.islower() for c in s):
            G.append((s, r))
    return cur, G


def find(need):
    cur, G = getparts(need)
    cols = [ad(u, ad(v, JR[r])) for (u, v), r in cur] + [outer("", JR[r], s) for s, r in G]
    A = matrix(cols)
    K = null(A)
    return A, K, cur + G


def terms(sol):
    out = {}
    for (w, r), t in sol.items():
        if w.islower() and len(w) == 1:
            inc(out, (w, r, ""), t)
            inc(out, ("", r, w), -t)
        elif w.islower() and w:
            a, b = w
            for (l, s), c in [((w, ""), 1), ((a, b), -1), ((b, a), -1), (("", b + a), 1)]:
                inc(out, (l, r, s), t * c)
        else:
            inc(out, ("", r, w), t)
    return out


def check(sol):
    z = terms(sol)
    assert not comb([outer(l, JR[r], s) for l, r, s in z], z.values())
    return z


def JLetters(M):
    B = evaluate_letters(M)

    def interp(c):
        z = change(c)
        return comb([prodmat(*(B[k] for k in x)) for x in z], z.values())

    return {**B, **{c: interp(c) for c in ALPH}}


def jm(M):
    d = JLetters(M)
    h, k = d["h"], d["k"]
    g00 = comb([h, k], [Q(2, 3), Q(1, 3)])
    A = {j: d[c] for c, j in NAME.items()} | {
        (0, 0): g00,
        (1, 1): sub(g00, h),
        (2, 2): sub(sub(g00, h), k),
    }
    return Module("J" + M.name, M.n, M.g, A)

"""Exterior fusion on ordered tensor words. Variables x=2u, e=deformation.
Matrices and polynomials are sparse. No integer is stored at fixed width."""

from exterior import *
from itertools import product
from math import factorial
import sympy as s
from fractions import Fraction


def direct_sum(*dicts):
    out = defaultdict(dict)
    for d in dicts:
        for e, m in d.items():
            out[e] = plus(out[e], m)
    return dict(out)


def norm(m):
    """Clear rational coefficient denominators with a single common scalar."""
    from math import lcm

    den = lcm(*(t.denominator for a in m for t in a.values()))
    return [{ij: int(t * den) for ij, t in a.items() if t} for a in m]


@cache
def RR(n, k, l):
    """Uniform centered exterior R_{k,l}(x/2) by spectral projection."""
    D = comb(n, k) * comb(n, l)
    C = plus(
        *(
            kron(lie(n, {(i, j): 1}, k), lie(n, {(j, i): 1}, l), comb(n, l))
            for i in range(n)
            for j in range(n)
        )
    )
    I = ident(D)
    m = min(k, l)
    a = abs(k - l)
    ev = [m - j * (j + a + 1) for j in range(min(m, n - max(k, l)) + 1)]
    sums = [{} for _ in range(m + 1)]
    for j, c in enumerate(ev):
        block = I
        den = 1
        for b in ev:
            if c != b:
                block = mul(block, plus(C, scale(-b, I)))
                den *= c - b
        f = [1]
        for i in range(1, m + 1):
            d = (2 * i + a) * (-1 if i <= j else 1)
            f = [b + d * a0 for a0, b in zip(f + [0], [0] + f)]
        for i, t in enumerate(f):
            sums[i] = plus(sums[i], scale(Fraction(t, den), block))
    assert sums[-1] == I
    return norm(sums)


@cache
def embedding(n, k):
    D = edges(n, k)
    em = {}
    for j, w in enumerate(D):
        for p in permutations(w):
            em[sum(i * n**a for a, i in enumerate(reversed(p))), j] = sign(p)
    return em


@cache
def transposition(n, k, i, j):
    m = {}
    for r in range(n**k):
        ai = n ** (k - 1 - i)
        aj = n ** (k - 1 - j)
        q = r + ((r // ai) % n - (r // aj) % n) * (aj - ai)
        m[q, r] = 1
    return m


def on_site(n, k, j, M):
    return kron(kron(ident(n**j), M, n), ident(n ** (k - 1 - j)), n ** (k - 1 - j))


def fusion(n, k, xi, H):
    """Direct reflection word left to right. x=2u. Keep the reversal sign.
    Uses the unnormalized antisymmetrizer on input & contracted output.
    K_i is multiplied by 2. Returns all (x,e) coefficients.
    """
    emb = embedding(n, k)
    W = {(0, 0): scale((-1) ** (k * (k - 1) // 2), emb)}
    for j in range(k - 1, -1, -1):
        B = polyplus(
            {(0, h): scale(2 * c, ident(n)) for h, c in xi.items()},
            {(0, h): scale(2 * j + 1 - k, m) for h, m in H.items()},
            {(1, h): m for h, m in H.items()},
        )
        W = prod({z: on_site(n, k, j, m) for z, m in B.items()}, W)
        for i in range(j - 1, -1, -1):
            # z_i+z_j=x+i+j+1-k
            W = prod(
                {
                    (1, 0): ident(n**k),
                    (0, 0): plus(scale(i + j + 1 - k, ident(n**k)), transposition(n, k, i, j)),
                },
                W,
            )
    return prod({(0, 0): tr(emb)}, W)


def check_bulk_word(n, k, l):
    """All coefficients of the raw k by l line crossing, on antisymmetric input.
    Compare with RR up to a polynomial factor by cross multiplication.
    """
    E = kron(embedding(n, k), embedding(n, l), n**l, comb(n, l))
    W = {(0, 0): E}
    I = ident(n ** (k + l))
    # left to right R(1,k+l)...R(1,k+1)...R(k,k+1), s=b-a
    for i in reversed(range(k)):
        for j in range(l):
            d = 2 * (j - i) + k - l
            W = prod(
                {
                    (1, 0): I,
                    (0, 0): plus(scale(d, I), scale(2, transposition(n, k + l, i, k + j))),
                },
                W,
            )
    raw = prod({(0, 0): tr(E)}, W)
    assert prod({(0, 0): E}, raw) == pscale(factorial(k) * factorial(l), W)
    F = {(i, 0): a for i, a in enumerate(RR(n, k, l))}

    def diag(P):
        return {t: scale(m.get((0, 0), 0), ident(comb(n, k) * comb(n, l))) for t, m in P.items()}

    assert prod(diag(F), raw) == prod(diag(raw), F) and raw
    return {
        "ambient": n ** (k + l),
        "size": comb(n, k) * comb(n, l),
        "raw_scalar_entry": [raw.get((i, 0), {}).get((0, 0), 0) for i in range(k * l + 1)],
    }


def matrix_coeff(P, e=None):
    if e is None:
        e = min(j for i, j in P)
    return [P.get((i, e), {}) for i in range(max(i for i, j in P if j == e) + 1)]


def mixed(n, k, l, K, L):
    d, f = comb(n, k), comb(n, l)
    x = shift(RR(n, k, l), -1)
    y = shift(RR(n, k, l))
    a = {(i, 0): kron(m, ident(f), f) for i, m in enumerate(K) if m}
    b = {(0, j): kron(ident(d), m, f) for j, m in enumerate(L) if m}
    return polyplus(prod(x, a, y, b), pscale(-1, prod(b, y, a, x)))


def all_orders(n, k, l, K, L):
    """Use all e-powers, add contributions before testing."""
    A = sorted(set(j for i, j in K))
    B = sorted(set(j for i, j in L))
    out = {}
    for t in A:
        for h in B:
            Q = mixed(n, k, l, matrix_coeff(K, t), matrix_coeff(L, h))
            if Q:
                out[t + h] = polyplus(out.get(t + h, {}), Q)
    bad = {j: witness(z) for j, z in out.items() if z}
    assert not bad, (n, k, l, bad)
    return sorted(set(a + b for a in A for b in B))


def primitive(P):
    """Divide only a common scalar in x and retain its record."""
    x = s.Symbol("x")
    if not P:
        raise ValueError("zero polynomial")
    g = None
    items = {}
    for idx in set().union(*(m.keys() for m in P)):
        p = s.Poly.from_list([m.get(idx, 0) for m in P[::-1]], gens=x, domain="ZZ")
        items[idx] = p
        g = p if g is None else s.gcd(g, p)
    if g.LC() < 0:
        g = -g
    r = [{} for i in range(len(P) - g.degree())]
    for idx, p in items.items():
        q = p.exquo(g)
        for (i,), a in q.terms():
            if a:
                r[i][idx] = int(a)
    return r, str(s.factor(g.as_expr()))

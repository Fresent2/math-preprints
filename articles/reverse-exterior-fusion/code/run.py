"""Certificates for reverse boundary fusion.  Coefficients are exact integers.
Run python run.py to emit JSON on stdout. Time is measured by the outer replay.
"""

if not __debug__:
    raise RuntimeError("Use Python without -O. Exact identities require assertions.")

from wedge import *
import json


def simple(n, r, kind="split", weight=1, scalar=1):
    J = {(i, i + r): 1 for i in range(r)}
    H = {0: J}
    xi = {weight: scalar} if scalar else {}
    if kind == "split":
        H[weight] = {(i, i): 1 if i == 2 * r else -1 for i in range(2 * r, n)}
        H[2 * weight] = {(i + r, i): 1 for i in range(r)}
    elif kind == "nilpotent":
        H[weight] = {(2 * r, 2 * r + 1): 1}
        if not scalar:
            xi = {weight + 1: 1}
    else:
        assert kind == "scalar"
    return xi, H


def trim(d, W):
    order = min(j for i, j in W)
    P, g = primitive(matrix_coeff(W))
    x = s.symbols("x")
    raw = sum((sym_mat(d, M) * x**j for j, M in enumerate(P)), s.zeros(d))
    return dict(
        order=order,
        before_gcd=[[[a, b, c] for (a, b), c in sorted(m.items())] for m in matrix_coeff(W)],
        primitive=[[[a, b, c] for (a, b), c in sorted(m.items())] for m in P],
        gcd=g,
        rank=raw.rank(),
    ), P


def check(n, r, k, kind="split", weight=1, scalar=1, full=True):
    xi, H = simple(n, r, kind, weight, scalar)
    F = fusion(n, 1, xi, H)
    K = fusion(n, k, xi, H)
    H2 = prod({(0, j): a for j, a in H.items()}, {(0, j): a for j, a in H.items()})
    assert H2 == ({(0, 2 * weight): ident(n)} if kind == "split" else {})
    assert xi or H2
    all_orders(n, 1, 1, F, F)
    lead, L = trim(comb(n, k), K)
    h = k - r
    assert h == 1 and lead["order"] == weight
    # Compare x=2u, lower xi I+(u+r/2)H after clearing the factor 2.
    q = n - 2 * r
    M = H.get(weight, {})
    A = {(i - 2 * r, j - 2 * r): c for (i, j), c in M.items() if i >= 2 * r and j >= 2 * r}
    t = [plus(scale(2 * scalar, ident(q)), scale(r, A)), A]
    e = edges(n, k)
    B = [
        {
            (
                e.index(tuple(range(r)) + (2 * r + i,)),
                e.index(tuple(range(r, 2 * r)) + (2 * r + j,)),
            ): c
            for (i, j), c in R.items()
        }
        for R in t
    ]
    B = primitive(B[:1] if not B[1] else B)[0]
    assert B == L or B == [scale(-1, v) for v in L], (n, k, B, L)
    assert not mixed(n, k, k, L, L)
    assert not mixed(n, 1, k, matrix_coeff(F), L)
    record = dict(
        N=n,
        r=r,
        k=k,
        kind=kind,
        weight=weight,
        scalar=scalar,
        leading=lead,
        xi=xi,
        H={j: [[a, b, c] for (a, b), c in sorted(M.items())] for j, M in H.items()},
        root=f"{n}^{k}",
        fused_all_orders=serialize_residual(K),
        fundamental=True,
        leading_mixed=True,
        leading_self=True,
    )
    if full:
        record["mixed_orders"] = all_orders(n, 1, k, F, K)
        record["self_orders"] = all_orders(n, k, k, K, K)
    return record


def symbolic():
    u, t, p, q, X = s.symbols("U t p q xi")
    k = p + q
    a = X + t * u
    b = X - t * u
    f = b + t * q
    g = a - t * p
    assert (
        s.expand(
            2 * u * (p * f * a + q * g * b)
            - (p * f + q * g) * (p * a + q * b)
            - k * (2 * u - k) * a * b
        )
        == 0
    )
    return "diagonal induction after clearing denominators"


def tower():
    n = 5
    xi, H = simple(n, 1)
    K, L = [fusion(n, k, xi, H) for k in [2, 3]]
    B = fusion(n, 2, *simple(n, 1, "scalar"))
    v, w, z = [trim(10, M)[1] for M in [K, B, L]]
    assert not mixed(n, 2, 3, v, z) and not mixed(n, 3, 2, z, v)
    assert not mixed(n, 2, 2, w, w) and not mixed(n, 3, 3, z, z)
    fail = witness(mixed(n, 2, 3, w, z))
    assert fail == dict(uv=(0, 0), entry=(15, 57), coefficient=-40)
    orders = all_orders(n, 2, 3, K, L)
    return dict(
        wrong_pair=fail,
        correct_orders=orders,
        bulk_diagonal=check_bulk_word(5, 2, 3),
        square_bulk=check_bulk_word(4, 2, 2),
    )


def different_depths():
    # n=6 with two cheap pairs at costs 0 and 1, tail of cost 4.
    n = 6
    xi = {4: 1}
    H = {0: {(0, 1): 1}, 1: {(2, 3): 1}}
    result = []
    for k in [1, 2, 3, 4]:
        K = fusion(n, k, xi, H)
        lead, L = trim(comb(n, k), K)
        assert lead["order"] == sum([0, 1, 4, 4, 7, 8][:k])
        assert not mixed(n, k, k, L, L)
        result.append(dict(k=k, certificate=lead))
    # Forced double occupancies on a high branch
    n = 5
    H = {0: {(0, 2): 1, (1, 3): 1}}
    lead, L = trim(5, fusion(n, 4, {2: 1}, H))
    assert lead["order"] == 6 and lead["rank"] == 2
    assert not mixed(n, 4, 4, L, L)
    result.append(dict(k=4, N=5, certificate=lead))
    return result


def test():
    cases = [
        check(3, 1, 2),
        check(4, 1, 2),
        check(5, 1, 2),
        check(5, 1, 2, "nilpotent", 1, 0),
        check(5, 1, 2, "scalar"),
        check(6, 2, 3),
        check(6, 2, 3, "split", 3, 1),
        check(6, 2, 3, "nilpotent", 1, 0),
    ]
    from graph3 import graphchecks, obstructions
    from smith3 import smith_checks

    return dict(
        variable="x=2u for exterior words, v for Young words",
        recursion=symbolic(),
        arcs=cases,
        coherence=tower(),
        depth=different_depths(),
        occupancy_blocks=graphchecks(),
        obstructions=obstructions(),
        smith_orders=smith_checks(),
    )


if __name__ == "__main__":
    print(json.dumps(test(), indent=2))

"""Run from this directory with Python and SymPy. Uses exterior.py."""

if not __debug__:
    raise RuntimeError("Use Python without -O. Exact identities require assertions.")

import json
from exterior import *


def crossed():
    """Act on the regular word 0123 in Q[S4][s], clearing the projector by four."""
    word = (0, 1, 2, 3)

    def trans(t, i, j):
        r = list(t)
        r[i], r[j] = r[j], r[i]
        return tuple(r)

    z = {word: 1}
    for a, b in [(0, 1), (2, 3)]:
        z = plus(z, {trans(t, a, b): -v for t, v in z.items()})
    w = [z]
    for a, b, c in [(1, 2, -1), (1, 3, 0), (0, 2, 0), (0, 3, 1)]:
        rows = [plus({trans(t, a, b): v for t, v in m.items()}, scale(c, m)) for m in w]
        w = [plus(m, n) for m, n in zip(rows + [{}], [{}] + w)]
    p = {t[2:] + t[:2]: v for t, v in z.items()}
    chk = [scale(2, p), plus(scale(2, z), p, {t: -sign(t) for t in permutations(word)}), z]
    assert w == [
        plus(m, n) for m, n in zip([{}, {}] + chk, [{}] + [scale(-1, q) for q in chk] + [{}])
    ]
    return "24 words, degrees 0 through 4"


def constants(n):
    e = edges(n)
    d = len(e)
    yield "zero", {}, 0, True
    yield "identity", ident(d), d, True
    for j in range(1, n // 2 + 1):
        yield (
            f"signs_{j}",
            {(i, i): (-1) ** sum(t < j for t in z) for i, z in enumerate(e)},
            d,
            j == 1,
        )
    if n == 3:
        yield "fundamental nilpotent", {(0, 1): 1}, 1, True
        return
    if n == 4:
        yield "symmetric rank three", {(0, 5): 1, (1, 4): -1, (2, 3): 1}, 3, True
        yield "skew rank two", {(0, 4): 1, (1, 5): 1}, 2, True
        yield (
            "complement involution",
            {(i, 5 - i): sign(z + e[5 - i]) for i, z in enumerate(e)},
            6,
            True,
        )
    for j in range(n // 2):
        yield (
            f"flag_{j}",
            corner(n, {(i, i): 1 if i >= j else -1 for i in range(n - 2)}),
            n - 2,
            True,
        )
    yield "bad_flag", corner(n, {(0, 0): 1}), 1, False
    for j in range(1, (n - 2) // 2 + 1):
        yield f"double_star_{j}", corner(n, {(i, n - 3 - i): 1 for i in range(j)}), j, True
    for j in range(2, n // 2 + 1):
        yield f"direct_{j}", exterior(n, {(i, n - j + i): 1 for i in range(j)}), comb(j, 2), True
    if n >= 7:
        M = {(e.index(b), e.index((n - 4, n - 3 + i))): 1 for i, b in enumerate(edges(3))}
        yield "plane_star", M, 3, True
        yield "star_plane", tr(M), 3, True
    if n >= 8:
        M = {
            (e.index(a), e.index(tuple(i + n - 4 for i in b))): sign(a + b)
            for a in edges(4)
            for b in edges(4)
            if not set(a) & set(b)
        }
        yield "four_space_duality", M, 6, True
        yield "wrong_duality_sign", plus(M, scale(-2, dict([next(iter(M.items()))]))), 6, False


def trace(M):
    return sum(x for (i, j), x in M.items() if i == j)


def nilquad(n, K):
    d = comb(n, 2)
    C = plus(scale(2, ident(d * d)), flip(d), scale(-1, bulk(n)[1]))
    return (
        (n - 1) * trace(mul(C, kron(K, K, d)))
        - (n - 3) * trace(K) ** 2
        + (n - 3) * (n - 1) * trace(mul(K, K))
    )


def scheme():
    from tangent1 import tangent
    from skew1 import skewcheck

    values = skewcheck()
    assert values == dict(quadratic=20, cubic=280, cubic_extended=280, cubic_quotient=400)
    record = dict(skew=values, tangents=[], quadratic_witness=[])
    for n in range(3, 9):
        d = comb(n, 2)
        for label, K, rank, accept in constants(n):
            if not accept or not K:
                continue
            info = tangent(n, K, True)
            if label.startswith("direct_") and rank > 1:
                m = int(label[-1])
                assert info["tangent"] == 2 * m * (n - m) + (n - 2 * m) ** 2
            if n >= 5:
                assert nilquad(n, K) == 0
            info["label"] = label
            record["tangents"].append(info)
        if n >= 5:
            f = 0
            r = {}
            for i in range(d):
                D = {(i, i): 1}
                r = polyplus(r, re(d, bulk(n), [D]))
                f += nilquad(n, D)
            assert not r and f == d * (n - 2) * (n - 3)
            record["quadratic_witness"].append(
                dict(n=n, sum_on_units=f, residual_sum_terms=len(r))
            )
    return record


def test():
    data = {"group_ring": crossed(), "records": [], "spectra": {}}
    for n in range(3, 10):
        d = comb(n, 2)
        good = set()
        for label, K, rank, accept in constants(n):
            residual = re(d, bulk(n), [K])
            if n == 3:
                assert bool(re(d, [flip(d), ident(d * d)], [K])) == bool(residual)
            r = sym_mat(d, K).rank()
            assert rank == r and bool(residual) != accept, (n, label, r, witness(residual))
            if accept:
                good.add(r)
            data["records"].append(
                dict(
                    N=n,
                    label=label,
                    rank=r,
                    zero=not residual,
                    full_residual=serialize_residual(residual),
                    counter_coefficient=witness(residual),
                    entries=[[i, j, v] for (i, j), v in K.items()],
                )
            )
        expected = (
            {0, 1, 3}
            if n == 3
            else (
                {0, 1, 2, 3, 6}
                if n == 4
                else set(range(n // 2)) | {comb(j, 2) for j in range(3, n // 2 + 1)} | {n - 2, d}
            )
        )
        assert good == expected
        data["spectra"][n] = sorted(good)
    data["scheme"] = scheme()
    return data


if __name__ == "__main__":
    print(json.dumps(test(), ensure_ascii=True, indent=2))

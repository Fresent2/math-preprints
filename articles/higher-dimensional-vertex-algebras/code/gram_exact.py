"""Exact, independent tests of the continued orthogonal singlet Gram form.

The input is the Wick differential contraction rule. No determinant norm,
first negative level, or positivity test is used to produce a matrix entry.
All examples fit exact integer or rational arithmetic. Python >= 3.10.
"""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import permutations
from math import comb, factorial, prod


def pair(i, j):
    return (i, j) if i <= j else (j, i)


def monomial(pairs):
    return tuple(sorted(pair(i, j) for i, j in pairs))


@cache
def basis(content):
    """All symmetric pair monomials with this many occurrences of each label."""
    if not sum(content):
        return ((),)
    i = next(i for i, c in enumerate(content) if c)
    a = list(content)
    a[i] -= 1
    out = set()
    for j, count in enumerate(a):
        if not count:
            continue
        a[j] -= 1
        out.update(monomial(((i, j),) + rest) for rest in basis(tuple(a)))
        a[j] += 1
    return tuple(sorted(out))


@cache
def derivative(i, j, right):
    """Apply sum_color d_(i,color) d_(j,color) to a product of q's.

    The two derivatives hit two distinct legs. Within one q the colour
    becomes a closed loop. Across two q's the other legs join into a new q.
    Return multiplicities of (remainder, new_loops).
    """
    out = Counter()
    for r, x in enumerate(right):
        for sx in (0, 1):
            if x[sx] != i:
                continue
            for s, y in enumerate(right):
                for sy in (0, 1):
                    if y[sy] != j or (r == s and sx == sy):
                        continue
                    rest = [z for k, z in enumerate(right) if k != r and k != s]
                    if r != s:
                        rest.append((x[1-sx], y[1-sy]))
                    out[monomial(rest), int(r == s)] += 1
    return tuple(out.items())


@cache
def polynomial(left, right):
    """Coefficients in ascending powers of the colour variable."""
    if len(left) != len(right):
        return (0,)
    if not left:
        return (1,)
    i, j = left[0]
    ans = [0] * (len(left) + 1)
    for (rest, loop), m in derivative(i, j, right):
        for k, c in enumerate(polynomial(left[1:], rest)):
            ans[k + loop] += m*c
    return tuple(ans)


def evaluate(p, u):
    r = 0
    for c in p[::-1]:
        r = r*u + c
    return Q(r)


def inertia(matrix):
    """Congruence elimination over Q. No eigenvalue rounding or tolerance."""
    a = [row[:] for row in matrix]
    pos = neg = zero = 0
    assert all(a[i][j] == a[j][i] for i in range(len(a)) for j in range(i))
    while a:
        n = len(a)
        p = next((i for i in range(n) if a[i][i]), None)
        if p is None:
            ij = next(((i, j) for i in range(n) for j in range(i) if a[i][j]), None)
            if ij is None:
                zero += n
                break
            i, j = ij
            ix = [k for k in range(n) if k != i and k != j]
            b = a[i][j]
            pos, neg = pos+1, neg+1
            a = [[a[r][t]-(a[r][i]*a[j][t]+a[r][j]*a[i][t])/b
                  for t in ix] for r in ix]
        else:
            ix = [k for k in range(n) if k != p]
            b = a[p][p]
            pos += int(b > 0)
            neg += int(b < 0)
            a = [[a[r][t]-a[r][p]*a[p][t]/b for t in ix] for r in ix]
    assert pos+neg+zero == len(matrix)
    return pos, neg, zero


def energies(d, h2, length):
    """Twice the one-particle energies, with derivative multiplicities."""
    assert h2 >= d-2
    a, j = [], 0
    while len(a) < length:
        mult = comb(d+j-1, d-1)
        if h2 == d-2 and j >= 2:
            mult -= comb(d+j-3, d-1)
        a += [h2 + 2*j]*mult
        j += 1
    return a[:length]


def contents_under(cutoff, eps, start=(), cost=0):
    """Orbit representatives by relabelling the modes.

    Among all permutations of a fixed content the nonincreasing order
    paired with the nondecreasing energies has least cost. The Gram block
    is permutation invariant. Every block type occurring by the cutoff
    is visited once, independent of degeneracy and of gaps in the support.
    """
    yield start, cost
    k = len(start)
    if k == len(eps):
        return
    upper = (cutoff - cost) // eps[k]
    if k:
        upper = min(start[-1], upper)
    for count in range(1, upper+1):
        yield from contents_under(cutoff, eps, start+(count,), cost+count*eps[k])


def determinant_test(k):
    """Expand det q by permutations, then contract the two polynomials."""
    terms = Counter()
    for p in permutations(range(k)):
        inv = sum(x > y for j, y in enumerate(p) for x in p[:j])
        terms[monomial(enumerate(p))] += (-1)**inv
    actual = [0]*(k+1)
    for l, x in terms.items():
        for r, y in terms.items():
            for j, a in enumerate(polynomial(l, r)):
                actual[j] += x*y*a
    # The polynomial degree is at most k. k+1 point checks prove equality.
    for n in range(k+1):
        expected = factorial(k+1)*prod(n-j for j in range(k))
        assert evaluate(actual, n) == expected
    return actual


def audit_gram(d, h2, u, cutoff2):
    eps = energies(d, h2, cutoff2 // h2)
    first = first_zero = None
    nblocks = entries = largest = 0
    witness = None
    for content, cost in contents_under(cutoff2, eps):
        if sum(content) % 2:
            continue
        states = basis(content)
        nblocks += 1
        largest = max(largest, len(states))
        entries += len(states)**2
        M = [[evaluate(polynomial(l, r), u) for r in states] for l in states]
        pos, neg, null = inertia(M)
        if neg and (first is None or cost < first):
            first = cost
            witness = dict(content=content, inertia=[pos, neg, null])
        if null and (first_zero is None or cost < first_zero):
            first_zero = cost
    if u.denominator > 1:
        k = u.numerator // u.denominator + 2
        expected = 2*sum(eps[:k])
        assert expected <= cutoff2 and first == expected, (d, h2, u, first, expected)
    else:
        expected_zero = 2*sum(eps[:int(u)+1])
        assert first is None and first_zero == expected_zero
    return dict(d=d, h=str(Q(h2, 2)), u=str(u), cutoff=str(Q(cutoff2, 2)),
                representative_blocks=nblocks, entries=entries, max_size=largest,
                first_negative=str(Q(first, 2)) if first is not None else None,
                first_null=str(Q(first_zero, 2)) if first_zero is not None else None,
                witness=witness)


def run():
    det = {str(k):determinant_test(k) for k in range(1, 5)}
    cases = [(3, 1, Q(1,2), 10), (3, 1, Q(3,2), 16),
             (3, 1, Q(5,2), 20), (3, 1, Q(2), 16),
             (4, 2, Q(3,2), 22), (4, 4, Q(5,2), 44),
             (3, 3, Q(2), 28), (4, 5, Q(3,2), 40)]
    return {"determinant_coefficients_low_to_high":det,
            "finite_grams":[audit_gram(*case) for case in cases]}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))

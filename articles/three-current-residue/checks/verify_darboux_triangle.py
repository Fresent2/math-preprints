"""Direct labeled Wick pairing check. Standard library, exact rational arithmetic."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json


def terms(n, limit):
    if 0 < abs(n) <= limit:
        yield (n,), F(n, 2), 1  # coefficient times i
    for a in range(-limit, limit + 1):
        b = n - a
        if a and b and abs(b) <= limit:
            yield (a, b), F(1, 4), 0


@lru_cache(maxsize=None)
def matchings(vertices):
    """All cross-vertex perfect matchings; normal ordering disallows self-edges."""
    def pair(remaining):
        if not remaining:
            yield ()
            return
        a, *rest = remaining
        for j, b in enumerate(rest):
            if vertices[a] == vertices[b]:
                continue
            for later in pair(rest[:j] + rest[j+1:]):
                yield ((a, b),) + later
    return tuple(pair(tuple(range(len(vertices)))))


def wick(external, limit):
    # keys (power of alpha, power of i mod 4, ordered pair of vertex
    # indices for each denominator). Vertex order is the insertion order.
    sums = defaultdict(F)
    for selected in product(*(terms(n, limit) for n in external)):
        vertices = tuple(j for j,t in enumerate(selected) for _ in t[0])
        if len(vertices) % 2:
            continue
        modes = tuple(m for t in selected for m in t[0])
        power_i = (sum(t[2] for t in selected) + len(modes)//2) % 4
        coefficient = F(1)
        for t in selected:
            coefficient *= t[1]
        for pairs in matchings(vertices):
            if any(modes[a] != -modes[b] for a,b in pairs):
                continue
            term = coefficient
            edges = []
            for a,b in pairs:
                term *= 4*modes[a]
                edges.append((vertices[a], vertices[b]))
            sums[(len(pairs), power_i, tuple(sorted(edges)))] += term
    return {key:value for key,value in sums.items() if value}


def complex_coefficient(wicks, hbar_power, edges, imaginary=False):
    # The denominator is always the positive-order z_ij (i<j).
    edges = tuple(sorted(edges))
    target = 1 if imaginary else 0
    value = wicks.get((hbar_power, target, edges), F(0))
    value -= wicks.get((hbar_power, (target+2)%4, edges), F(0))
    return value


AB, AC, BC = (0,1), (0,2), (1,2)


def check_limit(n):
    d3 = wick([1,2,-3], n)
    S = F(-(n-1)*(n*n-2*n-6),3)
    direct_sum = sum(a*(a+2)*(a-1) for a in range(1-n,n-1))
    assert S == direct_sum
    triangle = complex_coefficient(d3, 3, [AB,AC,BC], True)
    assert triangle == 8*S  # z13 = -z31
    tree = {(i,j): complex_coefficient(d3,2,[i,j])
            for i,j in [(AB,AC),(AB,BC),(AC,BC)]}
    # Multiply by z12*z13*z23 and substitute z13=z12+z23.
    coeff_z12 = tree[(AB,BC)] + tree[(AC,BC)]
    coeff_z23 = tree[(AB,AC)] + tree[(AB,BC)]
    if n >= 3:
        assert (coeff_z12, coeff_z23) == (-10, 54)
    for k in (2,3):
        two = wick([k,-k],n)
        loop = complex_coefficient(two,2,[AB,AB])
        c = sum(a*(k-a) for a in range(-n,n+1) if abs(k-a)<=n)
        assert loop == -2*c
        if k == 3:
            assert triangle == -2*loop
        if k == 2:
            assert -triangle-8*loop == -8*n*(n-2)*(n+1)
    return {"N":n,"S":int(S),"x_simple_y_double_over_i_alpha3":int(triangle),
            "tree_common_numerator":[int(coeff_z12),int(coeff_z23)]}


if __name__ == "__main__":
    print(json.dumps({"cutoffs":[check_limit(n) for n in range(2,13)],
                      "passed":True},indent=2))

#!/usr/bin/env python3
"""Exact orbit enumeration of every two-way finite-fiber stratum.

This independently builds numerical quadratic roots rather than reusing
the root-label encoding of verify_twoway_quotient.py.  No counting formula
is used when constructing or closing group orbits.
"""
from collections import deque
from itertools import product
import json
import sympy as s


def canonical(z):
    return None if z is None else s.expand(s.sympify(z))


def roots(z):
    z = canonical(z)
    discriminant = canonical(z*z + 4)
    ans = {canonical((z + sign*s.sqrt(discriminant))/2)
           for sign in (-1, 1)}
    assert all(s.simplify(w*w-z*w-1) == 0 for w in ans)
    assert len(ans) == (1 if discriminant == 0 else 2)
    return ans


def base_lifts(beta, gamma):
    beta, gamma = canonical(beta), canonical(gamma)
    return {(canonical(e*a), canonical(f*b))
            for a, b in ((beta, gamma), (gamma, beta))
            for e, f in product((-1, 1), repeat=2)}


def all_data(n, beta, gamma):
    data = set()
    for b, c in base_lifts(beta, gamma):
        Rb, Rc = roots(b), roots(c)
        for p in range(1, n//2+1):
            for ell in range(n-2*p+1):
                middle = n-ell-2*p
                sigmas = Rc if ell > 0 else {None}
                rhos = Rb if middle > 0 else {None}
                for sigma, rho in product(sigmas, rhos):
                    data.add((ell, p, b, c, sigma, rho))
    return data


def moves(n, state):
    ell, p, b, c, sigma, rho = state
    middle = n-ell-2*p
    yield (ell, p, -b, c, sigma, canonical(-rho) if rho is not None else None)
    yield (ell, p, b, -c, canonical(-sigma) if sigma is not None else None, rho)
    yield (middle, p, c, b, rho, sigma)


def enumerate_fiber(n, beta, gamma):
    data = all_data(n, beta, gamma)
    unseen = set(data)
    by_pair_count = {}
    orbit_sizes = {}
    while unseen:
        start = next(iter(unseen))
        orbit = {start}
        queue = deque([start])
        while queue:
            state = queue.popleft()
            for image in moves(n, state):
                assert image in data
                if image not in orbit:
                    orbit.add(image)
                    queue.append(image)
        assert len(orbit) in (1, 2, 4, 8)
        assert {st[1] for st in orbit} == {start[1]}
        unseen.difference_update(orbit)
        by_pair_count[start[1]] = by_pair_count.get(start[1], 0) + 1
        orbit_sizes[len(orbit)] = orbit_sizes.get(len(orbit), 0) + 1
    return {'data_points': len(data),
            'by_pair_count': dict(sorted(by_pair_count.items())),
            'orbit_sizes': dict(sorted(orbit_sizes.items())),
            'total': sum(by_pair_count.values())}


def expected_local(d, x, y):
    exceptional = {s.Integer(0), s.Integer(-4)}
    if x != y:
        if d == 0:
            return 1
        ax = 1 if x in exceptional else 2
        ay = 1 if y in exceptional else 2
        return ax+ay+(d-1)*ax*ay
    if x in exceptional:
        return d//2+1
    return 2*d+int(d % 2 == 0)


def expected_total(n, x, y):
    exceptional = {s.Integer(0), s.Integer(-4)}
    if x != y:
        number = int(x in exceptional)+int(y in exceptional)
        return ((n-1)**2, n*(n-1)//2, n*n//4)[number]
    if x in exceptional:
        half = n//2
        return half*(half+1)//2
    return (n//2)*(n-1)


def main():
    samples = {
        'distinct_generic': (2, 3),
        'distinct_zero': (0, 2),
        'distinct_repeated': (2*s.I, 2),
        'distinct_zero_and_repeated': (0, 2*s.I),
        'equal_generic': (2, 2),
        'equal_generic_opposite_signs': (2, -2),
        'equal_zero': (0, 0),
        'equal_repeated': (2*s.I, 2*s.I),
        'equal_repeated_opposite_signs': (2*s.I, -2*s.I),
    }
    results = {}
    checked = 0
    for name, (beta, gamma) in samples.items():
        x, y = canonical(beta*beta), canonical(gamma*gamma)
        dimensions = {}
        for n in range(2, 9):
            actual = enumerate_fiber(n, beta, gamma)
            for p, count in actual['by_pair_count'].items():
                assert count == expected_local(n-2*p, x, y), (name, n, p, count)
                checked += 1
            assert actual['total'] == expected_total(n, x, y), (name, n, actual)
            dimensions[n] = actual
        results[name] = {'beta': str(beta), 'gamma': str(gamma),
                         'x': str(x), 'y': str(y), 'dimensions': dimensions}
    for n in range(2, 9):
        assert (results['distinct_zero']['dimensions'][n]['by_pair_count'] ==
                results['distinct_repeated']['dimensions'][n]['by_pair_count'])
        assert (results['equal_generic']['dimensions'][n]['by_pair_count'] ==
                results['equal_generic_opposite_signs']['dimensions'][n]['by_pair_count'])
        assert (results['equal_zero']['dimensions'][n]['by_pair_count'] ==
                results['equal_repeated']['dimensions'][n]['by_pair_count'] ==
                results['equal_repeated_opposite_signs']['dimensions'][n]['by_pair_count'])
    return {'status': 'PASS', 'sympy': s.__version__,
            'method': 'actual exact quadratic roots; explicit order-eight group orbits',
            'dimensions': '2 through 8', 'sample_parameter_lifts': len(samples),
            'fixed_pair_count_comparisons': checked, 'samples': results}


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))

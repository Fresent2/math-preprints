"""Outward-rounded d=3 scalar-external jets using the ordinary Casimir recurrence.

All powers and divisions acting on the mathematical data use Arb.  No optimizer
or binary64 block values enter the proof.  See the companion paper for the tail.
"""
from flint import arb, fmpq, ctx
from fractions import Fraction
from math import comb


def require(test, message):
    if not test:
        raise ValueError(message)


def exact(x):
    require(isinstance(x, (Fraction, str, int)), 'rational input only')
    u = Fraction(x)
    return arb(fmpq(u.numerator, u.denominator))


def box(mid, radius=0):
    return exact(mid) + arb(0, exact(radius).upper()) if radius else exact(mid)


def angular(N, J):
    """Coefficients of P_j(1/sqrt(1-y)) through degree N//2."""
    tab = []
    for j in range(J+1):
        row = [arb(0) for _ in range(N//2+1)]
        for r in range(min(N, j)//2+1):
            t = arb(comb(j, 2*r)*comb(2*r, r)) / (4**r)
            for k in range(r, N//2+1):
                row[k] += t
                t = t*(j + 2*(k-r))/(2*(k-r+1))
        tab.append(row)
    return tab


def order(N):
    return [(d-2*k, k) for d in range(N+1) for k in range(d//2+1)]


def add_level(row, E, q, N, out, odd_only=False):
    """Multiply by (4zw)^(-q/2), extract s^i t^(2k)."""
    alpha = E-q
    binom = [arb(1)]
    for h in range(1, N//2+1):
        binom.append(binom[-1]*(2*h-2-alpha)/(2*h))
    for k in range(N//2+1):
        p = sum((row[h]*binom[k-h] for h in range(k+1)), arb(0))
        for i in range(N-2*k+1):
            if not odd_only or i % 2:
                out[i, k] += p
            p = p*(alpha-2*k-i)/(i+1)


def identity(q, N):
    z = {key:arb(0) for key in order(N)}
    add_level([arb(1)]+[arb(0)]*(N//2), arb(0), q, N, z)
    return z


def block(D, ell, u, v, qs, angular_table, N, H, *, short=False):
    """Simultaneous jets for different prefactors. Levels 0,...,H-1 are summed.

    qs is a list of (q, odd_only). Tail radius is absolute, common to all jets
    of each such block, with the 2^(-D) leading factor included.
    """
    require(D > exact('1/2') and 0 <= ell <= 60, 'unitarity or spin')
    require(ell == 0 or (ell > 0 and (D > ell+1 or short)), 'long spin')
    require(not short or (ell > 0 and D == ell+1 and u == 0 and v == 0), 'shortening')
    require(abs(u) <= 1 and abs(v) <= 1, 'external differences')
    require(all(0 <= q <= 4 for q, _ in qs), 'prefactors')
    require(H >= 5*N and H >= 32 and
            H*H-30*H-34 >= 10*D*D, 'insufficient tail onset')
    require(len(angular_table) >= H+ell, 'angular table too short')
    entries = order(N)
    result = [{key:arb(0) for key in entries} for _ in qs]
    layer = {ell:arb(1)}
    for n in range(H):
        E = D+n
        angular_row = [arb(0) for _ in range(N//2+1)]
        next_layer = {}
        for j, x in layer.items():
            data = angular_table[j]
            for k in range(N//2+1):
                angular_row[k] += x*data[k]
            # The factor 1/2 is the change of radial level at z=w=1/2.
            w = x/(4*j+2)
            top = E+j
            step = w*(j+1)*(top+u)*(top+v)
            next_layer[j+1] = next_layer.get(j+1, arb(0)) + step
            if j and not (short and n == 0):
                low = E-j-1
                step = w*j*(low+u)*(low+v)
                next_layer[j-1] = next_layer.get(j-1, arb(0)) + step
        for (q, odd), jet in zip(qs, result):
            add_level(angular_row, E, q, N, jet, odd)
        base = (n+1)*(n+2*D-2)-ell*(ell+1)
        for j, x in next_layer.items():
            divisor = base+j*(j+1)
            require(divisor > 0, 'Casimir denominator')
            next_layer[j] = x/divisor
        layer = next_layer
    # U=E^2+j^2. The two-step sum of absolute numerators (before 1/2)
    # is <= U+5E+6. Denominators are >= U-2E-2-2D^2. Hence 5/8 per
    # level; the Taylor multiplier grows by at most 1+N/E <= 6/5.
    scale = arb(2)**(-D)
    tail = 4*sum((abs(x) for x in layer.values()), arb(0))*scale
    for k in range(N):
        tail = tail*2*(D+H+4+k)/(k+1)
    rad = arb(0, tail.upper())
    for (q, odd), jet in zip(qs, result):
        for i, k in entries:
            if not odd or i % 2:
                jet[i, k] = jet[i, k]*scale+rad
    return result, tail.upper()


"""Classical link polynomials from braids, using integer arithmetic only.

Polynomials are dicts (exponent of v or a, exponent of z) -> coefficient.
For Jones and Alexander the first exponent refers to x=t^(1/2); the
second exponent is zero. We do not call a knot recognition service.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from math import comb

ONE = {(0, 0): 1}


def add(acc, pol, coef=1, da=0, dz=0):
    """In-place add a monomial multiple."""
    for (a, b), c in pol.items():
        key = a+da, b+dz
        value = acc.get(key, 0)+coef*c
        if value:
            acc[key] = value
        else:
            acc.pop(key, None)
    return acc


def mul(A, B):
    C = {}
    for (a, b), c in A.items():
        add(C, B, c, a, b)
    return C


def shift(A, da=0, dz=0, coef=1):
    return add({}, A, coef, da, dz)


def power(A, k):
    if k < 0:
        raise ValueError('polynomial exponent must be nonnegative')
    result = ONE
    for _ in range(k):
        result = mul(result, A)
    return result


def serial(A):
    return [[a, b, c] for (a, b), c in sorted(A.items()) if c]


def parse(data):
    return {(a, b): c for a, b, c in data if c}


def polynomial_text(A, variable='v', z='z'):
    s = ''
    for (a, b), c in sorted(A.items(), key=lambda pair: pair[0][::-1]):
        if c == 0:
            continue
        factors = [p if e == 1 else f'{p}^{e}' for p, e in ((variable,a),(z,b)) if e]
        if abs(c) != 1 or not factors:
            factors.insert(0, str(abs(c)))
        s += (' - ' if c < 0 else ' + ' if s else '') + '*'.join(factors)
    return s.strip() or '0'


def writhe(word):
    return sum(1 if i > 0 else -1 for i in word)


def _hecke_expand(start, word):
    """Right multiply T_w by T_i or T_i^{-1}, with T_i-T_i^{-1}=z."""
    terms = {start: ONE}
    for s in word:
        i = abs(s)-1
        new = {}
        for w, P in terms.items():
            if i < 0 or i+1 >= len(w):
                raise ValueError("invalid braid generator")
            v = w[:i]+(w[i+1], w[i])+w[i+2:]
            add(new.setdefault(v, {}), P)
            if w[i] > w[i+1] and s > 0:
                add(new.setdefault(w, {}), P, dz=1)
            if w[i] < w[i+1] and s < 0:
                add(new.setdefault(w, {}), P, -1, dz=1)
        terms = {w: P for w, P in new.items() if P}
    return terms


@lru_cache(None)
def _hecke_trace(w):
    n = len(w)
    if n <= 1:
        return ONE
    k = w.index(n-1)
    u = w[:k]+w[k+1:]
    if k == n-1:
        return mul({(-1,-1): 1, (1,-1): -1}, _hecke_trace(u))
    # T_w = T_u T_{n-1} ... T_{k+1}. Move the tail cyclically.
    out = {}
    for v, poly in _hecke_expand(u, range(n-2, k, -1)).items():
        add(out, mul(poly, _hecke_trace(v)), da=-1)
    return out


def homfly(n, word):
    """P(unknot)=1, v^-1 P_+ - v P_- = z P_0."""
    out = {}
    for w, poly in _hecke_expand(tuple(range(n)), word).items():
        add(out, mul(poly, _hecke_trace(w)), da=writhe(word))
    return out


def conway(P):
    out = {}
    for (_, e), c in P.items():
        add(out, ONE, c, dz=e)
    return out


def specialize(P, jones=False):
    """P(1,x-x^-1) or P(x虏,x-x^-1), exact Laurent division included."""
    t = max(0, -min((b for _, b in P), default=0))
    out = {}
    for (a, b), c in P.items():
        e = a*2 if jones else 0
        for k in range(b+t+1):
            add(out, ONE, c*(-1)**k*comb(b+t, k), e+b+t-2*k)
    for _ in range(t):
        # Divide by x-x^-1. Stop if the Laurent denominator was inexact.
        low = min(out, default=(0,0))[0]
        quotient = {}
        while out:
            hi = max(out)[0]
            if hi-2 < low:
                raise ArithmeticError("specialization did not cancel the denominator")
            coeff = out[hi, 0]
            add(quotient, ONE, coeff, hi-1)
            add(out, ONE, -coeff, hi)
            add(out, ONE, coeff, hi-2)
        out = quotient
    return out


def bracket_jones(n, word):
    """Independent Temperley-Lieb state sum, normalized on the unknot.

    A pairing has slots 0..n-1 at the top and n..2n-1 at the bottom.
    Apply I or a cup-cap on the bottom, multiplying by delta for a loop.
    """
    loop = {(2,0): -1, (-2,0): -1}
    edges = tuple(range(n, 2*n))+tuple(range(n))
    states = {edges: ONE}
    for letter in word:
        i, sgn = n+abs(letter)-1, (1 if letter > 0 else -1)
        new = {}
        for e, p in states.items():
            add(new.setdefault(e, {}), p, da=sgn)
            f = list(e)
            a, b = e[i], e[i+1]
            if a == i+1:
                p = mul(p, loop)
            else:
                f[a], f[b] = b, a
                f[i], f[i+1] = i+1, i
            add(new.setdefault(tuple(f), {}), p, da=-sgn)
        states = new
    ans = {}
    for e, p in states.items():
        seen = set()
        count = 0
        for i in range(n):
            if i in seen:
                continue
            j = i
            count += 1
            while j not in seen:
                seen.update((j, e[j]))
                j = (e[j]+n) % (2*n)
        add(ans, mul(p, power(loop, count-1)))
    w = writhe(word)
    assert all((a-3*w) % 2 == 0 for a, _ in ans)
    return {((3*w-a)//2, 0): (-1 if w % 2 else 1)*c for (a, _), c in ans.items()}



def gauss(n, word):
    """Oriented Gauss data of the braid closure. Positive generator crosses
    the left input over the right input. Each encounter carries a factor of
    the crossing sign. The two factors multiply to the oriented sign.
    """
    paths = [[] for _ in range(n)]
    places = list(range(n))
    for k, g in enumerate(reversed(word)):
        i = abs(g)-1
        if not 0 <= i < n-1:
            raise ValueError("invalid braid generator")
        a, b = places[i:i+2]
        paths[a].append((k, g > 0, 1 if g > 0 else -1))
        paths[b].append((k, g < 0, 1))
        places[i:i+2] = [b, a]
    end = {a: j for j, a in enumerate(places)}
    todo = set(range(n))
    components = []
    while todo:
        j = min(todo)
        seq = []
        while j in todo:
            todo.remove(j)
            seq.extend(paths[j])
            j = end[j]
        components.append(tuple(seq))
    return tuple(components)


def _canonical(C):
    numbers, signs = {}, {}
    for row in C:
        for k, _, v in row:
            numbers.setdefault(k, len(numbers))
            signs[k] = signs.get(k, 1)*v
    return tuple(tuple((numbers[k], up, signs[k] if up else 1) for k, up, v in row) for row in C)


def _reverse_arc(row):
    return tuple((k, u, -s) for k, u, s in reversed(row))


def _smooth(C, k):
    rows, parts = [], []
    for row in C:
        pos = [i for i, (a, _, _) in enumerate(row) if a == k]
        if not pos:
            rows.append(row)
        elif len(pos) == 1:
            i = pos[0]
            parts.append(row[i+1:]+row[:i])
        else:
            i, j = pos
            parts.extend([row[i+1:j], row[j+1:]+row[:i]])
    x, y = parts
    if len(rows) == len(C)-1:
        return tuple(rows+[x, y]), tuple(rows+[x+_reverse_arc(y)])
    return tuple(rows+[x+y]), tuple(rows+[x+_reverse_arc(y)])


def _switch(C, k):
    return tuple(tuple((a, not u, -v if u else v) if a == k else (a, u, v)
                       for a, u, v in row) for row in C)


def _better_cut(row):
    # Move the start around the component to minimize under-first visits.
    # An intercomponent crossing has only one end in this row.
    first = {}
    double = set()
    for k, u, _ in row:
        if k in first:
            double.add(k)
        else:
            first[k] = u
    score = best = sum(not first[k] for k in double)
    cut = 0
    for j, (k, up, _) in enumerate(row):
        if k in double:
            score += 1 if up else -1
            if score < best:
                best, cut = score, j+1
    return row[cut:]+row[:cut]


def _simplify(C):
    curl, loops = 0, 0
    while True:
        rows = []
        signs = {}
        for row in C:
            stack = []
            for e in row:
                if stack and stack[-1][0] == e[0]:
                    curl += e[2]*stack.pop()[2]
                else:
                    stack.append(e)
            while stack and stack[-1][0] == stack[0][0]:
                curl += stack.pop(0)[2]*stack.pop()[2]
            if stack:
                rows.append(tuple(stack))
                for k, u, v in stack:
                    signs[k] = signs.get(k, 1)*v
            else:
                loops += 1
        # A Reidemeister II bigon has an over-over and an under-under edge,
        # with opposite crossing signs. Match only distinct adjacent ends.
        edges = {}
        discard = set()
        for row in rows:
            for j, (k, u, _) in enumerate(row):
                h, v, _ = row[j-1]
                if u != v or signs[k] == signs[h] or k in discard or h in discard:
                    continue
                key = min(k,h), max(k,h)
                if key in edges and edges[key] != u:
                    discard.update(key)
                else:
                    edges[key] = u
        if not discard:
            break
        C = tuple(tuple(e for e in row if e[0] not in discard) for row in rows)
    if not rows and loops:
        loops -= 1
    rows.sort(key=lambda row: sum(1 if up else -1 for _, up, _ in row), reverse=True)
    return _canonical(tuple(_better_cut(row) for row in rows)), curl, loops


@lru_cache(None)
def _unlinks(loops):
    return power({(1,-1): 1, (-1,-1): 1, (0,0): -1}, loops)


def _regular(C):
    G, curl, loops = _simplify(C)
    return shift(mul(_unlinks(loops), _descending(G)), da=curl)


@lru_cache(maxsize=45000)
def _descending(C):
    if not C:
        return ONE
    # Detect the first under-encounter of each crossing. Switch these in
    # traversal order until descending, recursing only on smaller smoothings.
    first, bad, signs, self_crossings = {}, [], {}, []
    for i, seq in enumerate(C):
        for k, up, factor in seq:
            if k not in first:
                first[k] = i
                if not up:
                    bad.append(k)
            elif first[k] == i:
                self_crossings.append(k)
            signs[k] = signs.get(k, 1)*factor
    out = {}
    sign = 1
    for k in bad:
        for G in _smooth(C, k):
            add(out, _regular(G), sign, dz=1)
        C = _switch(C, k)
        signs[k] = -signs[k]
        sign = -sign
    # Descending diagrams are unlinks. Their regular-isotopy correction
    # counts self-crossing signs in the chosen orientations.
    curl = sum(signs[k] for k in self_crossings)
    add(out, _unlinks(len(C)-1), sign, da=curl)
    return out


def kauffman(n, word):
    """Oriented ambient Kauffman F=a^(-w) Lambda (original + convention)."""
    return shift(_regular(gauss(n, word)), da=-writhe(word))


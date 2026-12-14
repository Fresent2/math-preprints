"""Occupation count version. Inputs are lists of sparse maps for the same colours.
All signatures are signed counts of alternating matchings. No root search.
"""
from itertools import combinations, product, combinations_with_replacement
from math import comb
from fractions import Fraction as Q
from collections import defaultdict
from loops import sign, inc, level, newton
from walks import Walk


def primitive(row):
    if not row:
        return ()
    a = row[min(row)]
    return tuple(sorted((k,Q(t,a)) for k,t in row.items()))


def add_degree(a,b):
    return tuple(x+y for x,y in zip(a,b))


def signatures(maps, k):
    """Different nonzero signed count rows up to scale at height k."""
    s = len(maps)
    zero = (0,)*s
    if k == 0:
        return {((zero,Q(1)),)}
    adj = defaultdict(list)
    for col,M in enumerate(maps):
        for (i,j),x in M.items():
            if x:
                adj[i].append((j,col,x))
    if k > len(adj) or k > len({j for z in adj.values() for j,_,_ in z}):
        return set()
    result = set()
    for rows in combinations(sorted(adj),k):
        match = defaultdict(dict)
        def append_path(q, used, counts, weight):
            if q == k:
                inc(match[tuple(sorted(used))], tuple(counts), weight)
                return
            for j,c,x in adj[rows[q]]:
                if j in used:
                    continue
                factor = (-1)**sum(i > j for i in used)
                used.add(j)
                counts[c] += 1
                append_path(q+1,used,counts,weight*x*factor)
                counts[c] -= 1
                used.remove(j)
        append_path(0,set(),[0]*s,1)
        result.update(primitive(a) for a in match.values() if a)
    return result


def combine(L,R):
    """Juxtapose two groups of columns with the same labels."""
    out = set()
    for a in L:
        for b in R:
            row = {}
            for i,u in a:
                for j,v in b:
                    inc(row,add_degree(i,j),u*v)
            if row:
                out.add(primitive(row))
    return out


def power(L, e, s):
    result = {(((0,)*s,Q(1)),)}
    while e:
        if e & 1:
            result = combine(result,L)
        e //= 2
        if e:
            L = combine(L,L)
    return result


def states(s, n):
    if n >= 0:
        for c in combinations_with_replacement(range(s),n):
            yield tuple(c.count(i) for i in range(s))


def shifted(L, s, degree):
    if not L:
        return set()
    return {tuple((add_degree(key,b),x) for key,x in a)
            for b in states(s,degree) for a in L}


def occupancy_degree(L, cap):
    """Degree of the sign cycle index of the two-step walk."""
    if not L:
        return 0
    if all(len(row) == 1 for row in L):
        return len({row[0][0] for row in L})
    z = {}
    for row in L:
        for u,a in row:
            for v,b in row:
                inc(z,(u,v),a*b)
    return len(newton(Walk(z), min(cap,len(L))))-1


def certificate(blocks, targets, width, tails=None):
    """(base degree, marked degree) after imposing ALL caps simultaneously.
    Every block has s maps. tails lists any extra column height for each block.
    """
    assert blocks and len(blocks) == len(targets)
    s = len(blocks[0])
    assert s >= 1 and all(len(b) == s for b in blocks) and width > 0
    if tails is None:
        tails = (0,)*len(blocks)
    assert len(targets)==len(tails) and all(0 <= b <= k for b,k in zip(tails,targets))
    d = width*sum(targets)+sum(tails)
    assert d > 0
    forbidden = set()
    marks = {(((0,)*s,Q(1)),)}
    for b,k,rem in zip(blocks,targets,tails):
        if d > k:
            forbidden.update(shifted(signatures(b,k+1),s,d-k-1))
        marks = combine(marks,power(signatures(b,k),width,s))
        if rem:
            marks = combine(marks,signatures(b,rem))
    h = comb(s+d-1,d)
    a = occupancy_degree(forbidden,h)
    g = occupancy_degree(forbidden | marks,h)
    assert 0 <= a <= g <= h
    return dict(width=width,copies=d,states=h,forbidden=len(forbidden),probes=len(marks),
                base=a,marked=g,gain=g-a)


def joint_width(s, targets):
    K,u = sum(targets),max(targets)+1
    assert K>0
    if s==1:
        return 1
    if len(targets)==1:
        return level(s,K)
    if s==2:
        return max(u,(2*u-2+K)//K)
    return s*u**s


def at_rank(blocks, targets):
    if not sum(targets):
        return True
    s = len(blocks[0])
    if not s:
        return False
    e = joint_width(s,targets)
    return certificate(blocks,targets,e)['gain'] > 0


def spectrum(maps, dimension):
    if not maps:
        return [0]
    return [0]+[k for k in range(1,dimension+1) if
                (bool(signatures(maps,k)) if k==dimension else at_rank([maps],[k]))]


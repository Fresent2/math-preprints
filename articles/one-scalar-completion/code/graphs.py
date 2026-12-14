"""Checks for the one-scalar paper. All graph and oscillator counts are integers."""
from collections import Counter
from itertools import permutations, combinations_with_replacement
from math import factorial as fac, prod, comb
from fractions import Fraction as Q


def diagrams(degrees):
    """Yield sorted loopless double-valent multigraphs without permuting half-edges."""
    if not any(degrees):
        yield ()
        return
    i = next(i for i, v in enumerate(degrees) if v)
    choices = [j for j in range(i+1, len(degrees)) if degrees[j]]
    for partners in combinations_with_replacement(choices, degrees[i]):
        rest = list(degrees)
        rest[i] = 0
        for a in partners:
            rest[a] -= 1
        if min(rest) >= 0:
            for tail in diagrams(rest):
                yield tuple((i,j) for j in partners) + tail


def loops(edges):
    blocks = []
    for a,b in edges:
        linked = {a,b}
        for block in blocks[:]:
            if block & linked:
                linked.update(block)
                blocks.remove(block)
        blocks.append(linked)
    return len(blocks)


def reductions(k):
    graphs = list(diagrams([2]*k))
    assert len(set(graphs)) == len(graphs)
    multiplicity = Counter()
    total = 0
    tested = Counter()
    for g in graphs:
        c = loops(g)
        double = sum(x==2 for x in Counter(g).values())
        ways = 2**(k-double)
        multiplicity[(c,ways)] += 1
        total += ways
        for i in range(k-1):
            j = i+1
            r = g.count((i,j))
            if r == 0:
                f = lambda v: j if v==i else i if v==j else v
            else:
                f = lambda v: i if v==j else v
            out = [tuple(sorted((f(x),f(y)))) for x,y in g if (x,y)!=(i,j)]
            assert all(x!=y for x,y in out)
            assert all(a==2 for a in Counter(v for pair in out for v in pair).values())
            assert loops(out) == c - int(r==2)
            tested[r] += 1
    # Inclusion-exclusion on all perfect matchings, forbidding contractions within a vertex.
    expected = sum((-1)**j*comb(k,j)*prod(range(1,2*(k-j),2)) for j in range(k+1))
    assert total == expected
    return dict(vertices=k,graphs=len(graphs),slot_assignments=total,
                reductions=[tested[j] for j in range(3)],
                cases=[[a,b,c] for (a,b),c in sorted(multiplicity.items())])


def perm_sign(p):
    return (-1)**sum(x>y for i,x in enumerate(p) for y in p[i+1:])


def oscillator(m):
    """Independent Fock norm test at integral rank m for coincident wave lists.
    The creation polynomial is det(X)^2. Monomials have norm squared prod n_ij!.
    """
    terms = [(tuple(i*m+j for i,j in enumerate(p)),perm_sign(p)) for p in permutations(range(m))]
    square = Counter()
    for a,s in terms:
        for b,t in terms:
            square[tuple(sorted(a+b))] += s*t
    norm = sum(v*v*2**sum(a==b for a,b in zip(u,u[1:])) for u,v in square.items())
    assert norm == fac(m)*fac(m+1)
    # General N follows by degree and roots, not by extrapolating sampled values.
    n = Q(2*m-3,2)
    falling = prod(n-j for j in range(m))
    assert falling < 0
    return dict(m=m,monomials=len(square),integer_square=norm,at_rank=str(n),
                repeated_square=str(fac(m+1)*falling),distinct_square=str(fac(m)*falling))


def run():
    return dict(graphs=[reductions(k) for k in range(2,9)],
                creation_polynomials=[oscillator(m) for m in range(1,6) if m>=2],
                example=dict(d=3,N="3/2",low_eigenvalue="3/4",words_per_side_at_most=5))


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))

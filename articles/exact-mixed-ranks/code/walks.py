"""Closed labelled walks for traces after expanding colours on open ends."""
from collections import defaultdict
from fractions import Fraction as Q
from math import comb, factorial
from itertools import permutations, combinations_with_replacement, product
from loops import inc, sign, newton, level, schur


class Walk:
    def __init__(self, paths):
        self.w = {k:v for k,v in paths.items() if v}

    @staticmethod
    def unit(n):
        return Walk({(i,i):1 for i in range(n)})

    def adj(self):
        return Walk({(j,i):v for (i,j),v in self.w.items()})

    def __rmul__(self,c):
        return Walk({k:c*v for k,v in self.w.items()})

    def __add__(self,g):
        z = self.w.copy()
        for e,w in g.w.items():
            inc(z,e,w)
        return Walk(z)

    def __sub__(self,g):
        return self + (-1)*g

    def __matmul__(self,g):
        mid = defaultdict(list)
        for (i,j),v in g.w.items():
            mid[i].append((j,v))
        z = {}
        for (i,k),v in self.w.items():
            for j,t in mid.get(k,()):
                inc(z,(i,j),v*t)
        return Walk(z)

    def trace(self):
        return sum(v for (i,j),v in self.w.items() if i == j)


def zero_walk(M, dim):
    """Compute the zero-eigenspace projector using signed cycle counts."""
    coeff = newton(M,dim)
    U = Walk.unit(dim)
    P = U
    for a in coeff[1:]:
        P = a*U - M@P
    P = Q(1, coeff[-1])*P
    assert P.w == P.adj().w == (P@P).w and not (M@P).w
    s = dim+1-len(coeff)
    assert P.trace() == s
    return P, s, coeff


def coloured_pair(P,s,D,k,d):
    """Colour the open strands of P before joining copies. P on End(C^D)."""
    assert d >= k >= 1
    # S = simultaneous symmetrizer times P tensor d.
    edges = list(P.w.items())
    S = {}
    pm = list(permutations(range(d)))
    for path in product(edges, repeat=d):
        src = tuple(i[1] for i,_ in path)
        dst = [i[0] for i,_ in path]
        w = Q(1, len(pm))
        for _,v in path:
            w *= v
        # For fixed src, simultaneous permutations can be collected first.
        for p in pm:
            inc(S, (tuple(dst[i] for i in p),src),w)
    S = Walk(S)
    bound = comb(d+s-1,d)
    assert S.trace() == bound
    def alt(M,start,a):
        if a < 2:
            return M
        out = {}
        for p in permutations(range(a)):
            factor = Q(sign(p),factorial(a))
            for (dst,src),w in M.w.items():
                block = tuple((dst[start+i] % D)+D*(dst[start+p[i]]//D) for i in range(a))
                inc(out,(dst[:start]+block+dst[start+a:],src),factor*w)
        return Walk(out)
    U = alt(S,0,k+1) if k < d else Walk({})
    W = S
    for j in range(0,d,k):
        W = alt(W,j,min(k,d-j))
    return [len(newton(B,bound))-1 for B in (U,U+W)]


def read_colours(env,shape,t):
    """Same diagram rule as loops.Strings.projector with a different contraction order."""
    n = sum(shape)
    B = env.penalty(shape,t)
    M = Walk(B.entries())
    assert B.trace() == M.trace()
    return zero_walk(M,env.N**(2*n))


def one_copy_columns(P, D):
    """Independent columns of a projection, via successive exact orthogonal updates."""
    M = P
    out = []
    while M.w:
        i = min(a for a,b in M.w if a == b)
        v = {a:t for (a,b),t in M.w.items() if b == i}
        assert v[i] > 0
        out.append({divmod(a,D):t for a,t in v.items()})
        M = M-Walk({(a,b):Q(t*u,v[i]) for a,t in v.items() for b,u in v.items()})
    assert len(out) == P.trace()
    return out


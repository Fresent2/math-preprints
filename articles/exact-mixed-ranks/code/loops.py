"""Closed strings for mixed ranks. Exact rationals, no symbolic matrix solver.

A term with p inputs and q outputs is a perfect matching of p+q ports.
An edge (i,j,h) is traversed from i to j, h in 1, J, J*, JJ*, J*J.
Conjugate transpose equals transpose for the real data used by this file.
The ranks of arbitrary complex combinations are detected over C.
"""
from itertools import permutations, product
from fractions import Fraction as Q
from math import factorial, comb, prod

# J acts from B to A. The first and second letters are target and source.
I, J, T, A, B = '', 'ab', 'ba', 'aa', 'bb'


def edge(u, v, lab=I):
    assert u != v
    return (u, v, lab) if u < v else (v, u, lab[::-1])


def relabel(diag, mapping):
    return tuple(sorted(edge(mapping[i], mapping[j], h) for i, j, h in diag))


def inc(out, key, val):
    if val:
        out[key] = out.get(key, 0) + val
        if not out[key]:
            del out[key]


def path_sum(N, r, edges, ext, total):
    """Glue diagrams. ext is the number of exterior ports, numbered first."""
    adj = [[] for _ in range(total)]
    scale = 1
    for u, v, lab in edges:
        adj[u].append((v, lab))
        adj[v].append((u, lab[::-1]))
    links = []
    for i in range(total):
        if not adj[i]:
            continue
        u, carry = i, I
        while adj[u]:
            v, lab = adj[u].pop()
            adj[v].remove((u, lab[::-1]))
            if lab:
                if carry and lab[1] != carry[0]:
                    return 0, ()
                carry = lab if not carry else lab[0] + carry[1]
            u = v
        if i < ext:
            assert i < u < ext
            links.append((i, u, carry))
        else:
            assert i == u
            if not carry:
                scale *= N
            elif carry in (A, B):
                scale *= r
            else:
                return 0, ()
    return scale, tuple(links)


class Strings:
    def __init__(self, N, r):
        assert N >= 1 and 0 <= 2*r <= N
        self.N, self.r = N, r

    def term(self, p, q, es):
        key = tuple(sorted(es))
        assert sorted(k for u, v, _ in key for k in (u, v)) == list(range(p+q))
        return Net(self, p, q, {key: 1})

    def perm(self, destinations):
        n = len(destinations)
        return self.term(n, n, [edge(i, n+j) for i, j in enumerate(destinations)])

    def ident(self, n):
        return self.perm(range(n))

    def swap(self, n, i, j):
        u = list(range(n))
        u[i], u[j] = u[j], u[i]
        return self.perm(u)

    def marked(self, n, lab, which=0):
        return self.term(n, n, [edge(i, n+i, lab if i == which else I)
                                for i in range(n)])

    def cup(self, n):
        # Send vec(T) to vec(1_V tensor T). Outputs are (aux,out,aux,in).
        p = 2*n
        return self.term(p, p+2, [edge(p, p+n+1)]+
                         [edge(i, p+i+1+(i >= n)) for i in range(p)])

    def group(self, n, blocks, signed=False):
        """Product of normalized row sums or column alternations."""
        out = self.ident(n)
        for b in blocks:
            if len(b) < 2:
                continue
            t = 0*self.ident(n)
            for z in permutations(b):
                h = list(range(n))
                for i, j in zip(b, z):
                    h[i] = j
                t += sign(h, signed)*self.perm(h)
            out = (Q(1, factorial(len(b)))*t) @ out
        return out

    def young(self, shape):
        rows, cols, hooks = diagram(shape)
        n = sum(shape)
        scale = Q(prod(factorial(len(L)) for L in rows+cols), hooks)
        return scale*(self.group(n, rows) @ self.group(n, cols, True))

    def defects(self, shape, t):
        """One-copy Young, first mixed, and second mixed defects."""
        t = Q(t)
        n = sum(shape)
        u = self.ident(n)
        y = self.young(shape)
        v = self.ident(n+1)
        seed = self.marked(n+1, J)
        C = 0*v
        for k in range(1, n+1):
            C += self.swap(n+1, 0, k)
        S = C + t*v
        X = seed @ C + C @ seed
        cup = self.cup(n)
        first = (X.tensor(v)-v.tensor(X.adj())) @ cup
        second = ((seed @ S).tensor(S.adj()) -
                  S.tensor((S @ seed).adj())) @ cup
        return (u-y).tensor(u), u.tensor(u-y), first, second

    def penalty(self, shape, t):
        n = sum(shape)
        out = 0*self.ident(2*n)
        for L in self.defects(shape, t):
            out += L.adj() @ L
        return out

    def blocks(self, n, d, columns=None):
        """columns=None for simultaneous symmetrization.
        Otherwise alternate on the indicated successive output blocks."""
        num = 2*n*d
        if columns is None:
            L = [list(range(d))]
        else:
            L, pos = [], 0
            for j in columns:
                assert 0 <= j <= d-pos
                if j > 1:
                    L.append(list(range(pos, pos+j)))
                pos += j
        out = self.ident(num)
        for b in L:
            draw = 0*self.ident(num)
            for z in permutations(b):
                h = list(range(d))
                for i, j in zip(b, z):
                    h[i] = j
                sites = [2*n*(h[i] if columns is None or a < n else i)+a
                         for i in range(d) for a in range(2*n)]
                draw += sign(h, columns is not None)*self.perm(sites)
            out = (Q(1, factorial(len(b)))*draw) @ out
        return out

    def projector(self, shape, t):
        M = self.penalty(shape, t)
        cap = self.N**(2*sum(shape))
        coeff = newton(M, cap)
        rank = len(coeff)-1
        unit = self.ident(M.p)
        P = unit
        for j in range(1, rank+1):
            P = coeff[j]*unit-M @ P
        P = Q(1, coeff[-1])*P
        assert P.trace() == cap-rank
        return P, cap-rank, coeff

    def pair(self, n, P, k, d):
        """Literal string evaluation at one test level. Use only at small d."""
        assert 1 <= k <= d
        s = int(P.trace())
        if not s:
            return [0, 0]
        bound = comb(d+s-1, d)
        S = self.ident(0)
        for _ in range(d):
            S = S.tensor(P)
        S = self.blocks(n, d) @ S
        assert S.trace() == bound
        cap = (self.blocks(n, d, [k+1]) if d > k else 0*S)
        e, b = divmod(d, k)
        W = self.blocks(n, d, [k]*e + [b])
        # Cyclicity of trace removes the initial S in S cap S.
        return [len(newton(X @ S, bound))-1 for X in (cap, cap+W)]


class Net:
    def __init__(self, env, p, q, terms):
        self.env, self.p, self.q, self.terms = env, p, q, terms

    def __rmul__(self, c):
        return Net(self.env, self.p, self.q, {k: c*v for k,v in self.terms.items()} if c else {})

    def __add__(self, g):
        assert self.env is g.env and (self.p, self.q) == (g.p, g.q)
        res = self.terms.copy()
        for k, v in g.terms.items():
            inc(res, k, v)
        return Net(self.env, self.p, self.q, res)

    def __sub__(self, g):
        return self + (-1)*g

    def adj(self):
        L = list(range(self.q, self.q+self.p))+list(range(self.q))
        return Net(self.env, self.q, self.p, {relabel(k, L):v for k,v in self.terms.items()})

    def tensor(self, g):
        assert self.env is g.env
        p, q = self.p+g.p, self.q+g.q
        x = self.remap(list(range(self.p))+list(range(p, p+self.q)))
        y = g.remap(list(range(self.p, p))+list(range(p+self.q, p+q)))
        return Net(self.env, p, q, {tuple(sorted(i+j)):a*b for i,a in x for j,b in y})

    def remap(self, L):
        return [(relabel(k, L), v) for k,v in self.terms.items()]

    def __matmul__(self, g):
        assert self.env is g.env and self.p == g.q
        p, q, m = g.p, self.q, g.q
        mid = list(range(p+q, p+q+m))
        x = g.remap(list(range(p))+mid)
        y = self.remap(mid+list(range(p, p+q)))
        out = {}
        for i,a in x:
            for j,b in y:
                f, e = path_sum(self.env.N, self.env.r, i+j, p+q, p+q+m)
                if f:
                    inc(out, e, f*a*b)
        return Net(self.env, p, q, out)

    def trace(self):
        assert self.p == self.q
        close = tuple(edge(i, i+self.p) for i in range(self.p))
        return sum(a*path_sum(self.env.N, self.env.r, k+close, 0, 2*self.p)[0]
                   for k, a in self.terms.items())

    def entries(self):
        """Alternative contraction by explicit colours, for very small tests."""
        N, r = self.env.N, self.env.r
        rel = {I: [(i, i) for i in range(N)], J: [(N-r+i, i) for i in range(r)],
               T: [(i, N-r+i) for i in range(r)], A: [(i, i) for i in range(r)],
               B: [(i, i) for i in range(N-r, N)]}
        def idx(word):
            u = 0
            for i in word:
                u = N*u+i
            return u
        out = {}
        for e, a in self.terms.items():
            for col in product(*(rel[h] for _,_,h in e)):
                w = [0]*(self.p+self.q)
                for (i,j,_),(u,v) in zip(e, col):
                    w[i], w[j] = u,v
                inc(out, (idx(w[self.p:]), idx(w[:self.p])), a)
        return out


def diagram(shape):
    assert all(v >= 0 for v in shape) and sorted(shape, reverse=True) == list(shape)
    rows = [list(range(sum(shape[:i]), sum(shape[:i+1]))) for i in range(len(shape))]
    cols = [[row[j] for row in rows if len(row) > j] for j in range(max(shape, default=0))]
    hooks = prod(len(row)-j+len(cols[j])-i-1 for i,row in enumerate(rows) for j in range(len(row)))
    return rows, cols, hooks


def schur(N, shape):
    rows, _, h = diagram(shape)
    t, rem = divmod(prod(N+j-i for i,row in enumerate(rows) for j in range(len(row))),h)
    assert rem == 0
    return t


def sign(p, signed=True):
    return (-1)**sum(x > y for i,x in enumerate(p) for y in p[i+1:]) if signed else 1


def newton(X, bound):
    """Cycle index at the sign character, truncated at the last positive term."""
    moments, out = [0], [1]
    for j in range(1, bound+1):
        Y = X if j == 1 else Y @ X
        moments.append(Y.trace())
        z = Q(sum((-1)**(a-1)*moments[a]*out[j-a] for a in range(1,j+1)),j)
        assert z >= 0
        if not z:
            break
        out.append(z)
    return out


def level(s, k):
    """Sufficient rectangle width for one positive rank."""
    assert k >= 1 and s >= 1
    if s == 1:
        return 1
    if k == 1:
        return s+1
    if s == 2:
        return k+1
    return s*(k+1)**s


def direct_spectrum(N, r, shape, t):
    """Finite literal rule. Enormous for general inputs. No numerical cutoff."""
    D = schur(N, shape)
    if not r:
        return list(range(D+1))
    if D == 1:
        return [0, 1]
    E = Strings(N, r)
    P,s,_ = E.projector(shape, t)
    out = [0]
    if s:
        for k in range(1, D+1):
            w = 1 if k == D else level(s, k)
            a,b = E.pair(sum(shape), P, k, k*w)
            if a < b:
                out.append(k)
    return out


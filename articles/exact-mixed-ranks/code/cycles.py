"""Combinatorial gauge reduction for shared coefficients.
The optional binary shortcut uses only rational operations on lists of counts.
"""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json
from loops import inc,newton
from walks import Walk
from columns import signatures
from short_walks import count
from gt import gt,add
from hooks import basis_add
ROOT = Path(__file__).resolve().parents[1]


def cuts(U,bot,top):
    return [{(i,j):v for (i,j),v in U.items() if (not a or j not in bot)
             and (not b or i not in top)} for a,b in [(1,0),(1,1),(0,1)]]


def components(maps):
    g = defaultdict(list)
    for k,M in enumerate(maps):
        for (a,b),v in M.items():
            if v:
                g[0,a].append(((1,b),k,v))
                g[1,b].append(((0,a),k,v))
    seen = set()
    for root in sorted(g):
        if root in seen:
            continue
        block = [{} for _ in maps]
        stack = [root]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            for w,k,v in g[u]:
                if not u[0]:
                    block[k][u[1],w[1]] = v
                stack.append(w)
        yield block


def cycle_basis(blocks):
    """Row-reduced signed colour counts of the fundamental cycles."""
    d = len(blocks[0])
    basis = ()
    for block in blocks:
        g = defaultdict(list)
        for c,M in enumerate(block):
            for (i,j),x in M.items():
                if x:
                    g[0,i].append(((1,j),c,1))
                    g[1,j].append(((0,i),c,-1))
        label = {}
        for root in sorted(g):
            if root in label:
                continue
            label[root] = (0,)*d
            stack = [root]
            while stack:
                u = stack.pop()
                for v,c,sign in g[u]:
                    t = list(label[u])
                    t[c] += sign
                    if v not in label:
                        label[v] = tuple(t)
                        stack.append(v)
                    else:
                        vec = tuple(x-y for x,y in zip(t,label[v]))
                        if any(vec):
                            assert sum(vec)==0
                            basis = basis_add(basis,vec)
    return basis


def sliced(blocks):
    """One small coefficient subspace per nonempty support."""
    n = len(blocks[0])
    for mask in range(1,1<<n):
        use = [i for i in range(n) if mask>>i & 1]
        data = [[M[i] for i in use] for M in blocks]
        p = [i for i,v in cycle_basis(data)]
        stripped = [[add(*[(1,T) for i,T in enumerate(M) if i not in p])]
                    +[M[i] for i in p] for M in data]
        yield mask,[use[i] for i in p],stripped


def fixed(M):
    """Degree of the loop series, using separate connected components."""
    out = 0
    for (block,) in components([M]):
        a,b = map(set,zip(*block))
        X = Walk(block)
        G = X@X.adj() if len(a)<=len(b) else X.adj()@X
        out += len(newton(G,min(len(a),len(b))))-1
    return out


def trim(z):
    z = list(z)
    while z and not z[-1]:
        z.pop()
    return tuple(z)


def monic(p):
    return tuple(Q(x,p[-1]) for x in p)


def divmod_poly(p,q):
    assert q
    V = [0]*max(0,len(p)-len(q)+1)
    while len(p)>=len(q):
        k = len(p)-len(q)
        c = Q(p[-1],q[-1])
        V[k] = c
        z = list(p)
        for j,x in enumerate(q):
            z[j+k] -= c*x
        p = trim(z)
    return trim(V),p


def gcd(p,q):
    while q:
        p,q = q,divmod_poly(p,q)[1]
    return monic(p) if p else ()


def div(p,q):
    a,r = divmod_poly(p,q)
    assert not r
    return a


def radical(p):
    f = gcd(p,trim(j*x for j,x in enumerate(p) if j))
    return monic(div(p,f))


def times(p,q):
    z = [0]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q):
            z[i+j] += x*y
    return tuple(z)


def binary(blocks):
    """Rank sets on the projective line. Use square-free divisors, without factoring."""
    size = len(blocks)
    gen = [0]*size
    inf = [0]*size
    rules = []
    universe = (Q(1),)
    for h,maps in enumerate(blocks):
        assert len(maps)==2
        for pair in components(maps):
            degree = 1
            while True:
                matches = signatures(pair,degree)
                if not matches:
                    break
                gen[h] += 1
                f = ()
                infinity = False
                for row in matches:
                    p = [0]*(degree+1)
                    for (a,b),x in row:
                        assert a+b==degree
                        p[b] += x
                    infinity |= bool(p[-1])
                    f = gcd(f,trim(p))
                inf[h] += int(infinity)
                if len(f)>1:
                    q = radical(f)
                    universe = times(universe,div(q,gcd(universe,q)))
                    rules.append((h,q))
                degree += 1
    strata = [(universe,gen)] if len(universe)>1 else []
    for i,f in rules:
        new = []
        for p,t in strata:
            q = gcd(p,f)
            w = div(p,q)
            if len(w)>1:
                new.append((w,t))
            if len(q)>1:
                delta = list(t)
                delta[i] -= 1
                new.append((q,delta))
        strata = new
    values = {tuple(gen),tuple(inf)} | {tuple(t) for _,t in strata}
    return values,dict(generic=gen,infinity=inf,finite=sorted(
        [list(map(str,p)),t] for p,t in strata))


def joint(blocks):
    """Works for any number of maps. The high-dimensional branch is expensive."""
    out = {(0,)*len(blocks)}
    witnesses = []
    for mask,pivot,slice_ in sliced(blocks):
        rec = dict(mask=mask,pivots=pivot)
        if not pivot:
            rows = {tuple(fixed(b[0]) for b in slice_)}
        elif len(pivot)==1:
            rows,rec['binary'] = binary(slice_)
        else:
            bounds = []
            for block in slice_:
                E = {x for M in block for x in M}
                bound = min(map(len,map(set,zip(*E)))) if E else 0
                bounds.append(range(bound+1))
            rows = {k for k in product(*bounds) if not sum(k) or count(slice_,k)['gain']>0}
        rec['triples'] = sorted(rows)
        witnesses.append(rec)
        out |= rows
    return out,witnesses


def mixed():
    data = json.loads((ROOT/'data/previous.json').read_text())['fibres']
    report = {}
    for name,z in data.items():
        n,r,shape = z['N'],z['r'],z['shape']
        wt = gt(n,shape)[1]
        D = len(wt)
        u = [sum(w[:r])-sum(w[-r:]) for w in wt]
        h = max(u)
        bot = {i for i,w in enumerate(u) if w==-h}
        top = {i for i,w in enumerate(u) if w==h}
        ref = z['reference']
        val,q = ref['colour_rank'],ref['q']
        assert len(bot)==len(top)==val*q
        mats,other,zero = [],set(),set()
        weights = defaultdict(list)
        for j in sorted(map(int,z['basis'])):
            if j==h:
                continue
            for entries in z['basis'][str(j)]:
                U = {(i,k):x for i,k,x in entries}
                if j==0:
                    assert len(U)==D and all(i==k for i,k in U) and len(set(U.values()))==1
                    other.add((D-len(bot),D-len(bot)-len(top),D-len(top)))
                    continue
                colors = {tuple(x-y for x,y in zip(wt[i][r:n-r],wt[k][r:n-r])) for i,k in U}
                assert len(colors)==1
                c, = colors
                weights[j].append(c)
                # For GL2 the four dimensional module is scalar plus adjoint.
                # Conjugation to upper triangular form removes the negative root.
                if c==(-1,1):
                    continue
                mats.append(cuts(U,bot,top))
        for w in weights.values():
            if any(any(v) for v in w):
                assert sorted(w)==[(-1,1),(0,0),(0,0),(1,-1)]
        blocks = list(map(list,zip(*mats)))
        assert len(blocks)==3
        dims = len(cycle_basis(blocks))
        assert dims<=1
        rows,cert = joint(blocks)
        rows |= other
        ranks = sorted({a for L,M,R in rows for a in range(L+R-M,q*val+min(L,R)+1,val)})
        assert ranks==ref['ranks'] and sorted(map(list,rows))==sorted(ref['strata']),name
        report[name] = dict(cycle_dimension=dims,rows=sorted(rows),ranks=ranks,
                            strata=cert,scalar_branch=sorted(other))
    return report


if __name__=='__main__':
    for key,v in mixed().items():
        print(key,v['cycle_dimension'],v['rows'],v['ranks'])


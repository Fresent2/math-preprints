"""Independent checks on V tensor exterior^3 V in the ordinary wedge basis.
Projection to the kernel of multiplication is 1-(coproduct)(wedge)/4.
The auxiliary matrix C and both commutators are formed on the entire ambient
tensor. No use of Casimir diagonalization for these checks.
"""
from collections import Counter
from itertools import product, combinations, combinations_with_replacement
from math import comb
from fractions import Fraction as Q
from loops import sign,inc
from walks import Walk
from gt import pivot_add
from hooks import partitions, nil_triples, weights,heads


def rank(M):
    cols = {}
    for (i,j),t in M.w.items():
        cols.setdefault(j,{})[i] = t
    piv = {}
    for w in cols.values():
        pivot_add(piv,w)
    return len(piv)


def shift_rank(blocks,deg,order):
    """Image of elementary symmetric sums of nilpotent shifts on commutative words."""
    shift = {}
    off = 0
    for k in blocks:
        for j in range(1,k):
            shift[off+j] = off+j-1
        off += k
    words = list(combinations_with_replacement(range(off),deg))
    M = {}
    for w in words:
        for K in combinations(range(deg),order):
            if all(w[i] in shift for i in K):
                u = list(w)
                for i in K:
                    u[i] = shift[u[i]]
                inc(M,(tuple(sorted(u)),w),1)
    return len(words)-rank(Walk(M))


def check_nil(limit):
    total,largest,n = 0,0,0
    for size in range(limit+1):
        for shape in partitions(size):
            b = shift_rank(shape,3,2)
            c = shift_rank(shape,2,1)
            assert b == nil_triples(shape), (shape,b,nil_triples(shape))
            assert c == heads(weights(shape,2))
            total += b+c
            largest = max(largest,b)
            n += 1
    return dict(max_dimension=limit,partitions=n,checksum=total,largest_kernel=largest)


def nil_eigenvalues(m):
    yield 'zero', {}
    yield 'unit', {(1,1):1}
    yield 'root', {(1,2):1}
    yield 'nilpotent', {(i,i+1):1 for i in range(1,m)}
    yield 'identity', {(i,i):1 for i in range(1,m+1)}
    yield 'opposite', {(i,i):(2 if i<=m//2 else -1) for i in range(1,m+1)}
    yield 'mixed', {(1,1):1,**{(i,i+1):1 for i in range(2,m)}}
    if m>=4:
        yield 'collision', {(1,1):6,(2,2):3,(3,3):-2,
                            **{(i,i+1):1 for i in range(4,m)}}
        yield 'two_blocks', {(1,1):2,(1,2):1,(2,2):2,(3,3):-1,(3,4):1,(4,4):-1}


class Exterior:
    def __init__(self,m):
        self.m, self.n, self.e, self.f = m,m+2,0,m+1
        self.mid = list(range(1,m+1))
        self.pairs = list(combinations(self.mid,2))
        n,f = self.n,self.f
        base = list(product(range(n),combinations(range(n),3)))
        self.keys = {x:i for i,x in enumerate(base)}
        d = self.d = len(base)
        self.bottom = {i for (v,w),i in self.keys.items() if v==f and f in w and 0 not in w}
        self.top = {i for (v,w),i in self.keys.items() if v==0 and 0 in w and f not in w}
        Y = Walk.unit(d).w
        C = {}
        for j,(v,w) in enumerate(base):
            z = (v,)+w
            if v not in w:
                for b,h in enumerate(z):
                    self.put(Y,j,h,z[:b]+z[b+1:],Q((-1)**(b+1),4))
            # Auxiliary swap with the distinguished slot and each wedge slot.
            for a in range(n):
                for b,h in enumerate(z):
                    x = z[:b]+(a,)+z[b+1:]
                    if len(set(x[1:]))==3:
                        i = self.keys[x[0],tuple(sorted(x[1:]))]
                        inc(C,(h*d+i,a*d+j),sign(x[1:]))
        self.Y,self.C = Walk(Y),Walk(C)
        self.J = Walk({(i,f*d+i):1 for i in range(d)})
        self.F = self.J@self.C+self.C@self.J
        assert self.Y.trace()==d-comb(n,4) and (self.Y@self.Y).w==Y
        assert self.C.adj().w==C
        assert (self.C@self.lift(self.Y)).w==(self.lift(self.Y)@self.C).w

    def put(self,D,j,v,w,a):
        if a and len(set(w))==3:
            i = self.keys[v,tuple(sorted(w))]
            inc(D,(i,j),a*sign(w))

    def key(self,v,*tail):
        assert len(set(tail))==3
        return self.keys[v,tuple(sorted(tail))],sign(tail)

    def lift(self,U):
        return Walk({(i*self.d+a,i*self.d+b):v for i in range(self.n) for (a,b),v in U.w.items()})

    def test(self,M,t):
        K = self.lift(M)
        X = self.C+Q(t)*Walk.unit(self.n*self.d)
        L = X@K@X
        assert (self.F@K).w==(K@self.F).w
        assert (self.J@L).w==(L@self.J).w
        assert (self.Y@M).w==(M@self.Y).w==M.w

    def lower(self,A,special=False):
        # P=0 or P=3/4. For special=True take A=1.
        m,e,f = self.m,self.e,self.f
        c = Q(3,4) if special else 0
        if special:
            assert A=={(i,i):1 for i in self.mid}
        L = {}
        for (a,b),x in A.items():
            j,s = self.key(f,e,f,b)
            self.put(L,j,e,(e,f,a),s*x)
            for i in self.mid:
                j,s = self.key(i,e,f,b)
                self.put(L,j,e,(e,i,a),s*x)
        for u,v in self.pairs:
            j,s = self.key(f,f,u,v)
            j1,s1 = self.key(e,f,u,v)
            self.put(L,j,e,(f,u,v),s*c)
            self.put(L,j,f,(e,u,v),s*c)
            self.put(L,j1,e,(e,u,v),4*s1*c)
            for i in self.mid:
                col,eps = self.key(i,f,u,v)
                self.put(L,col,i,(e,u,v),eps*c)
                self.put(L,col,e,(i,u,v),eps*c)
            for i,h,parity in ((u,v,1),(v,u,-1)):
                for a in self.mid:
                    x = parity*(c*(h==a)-A.get((a,h),0))
                    if x:
                        self.put(L,j,i,(e,f,a),s*x)
                        self.put(L,j,f,(e,i,a),s*x)
                        for g in self.mid:
                            col,eps = self.key(g,f,u,v)
                            self.put(L,col,g,(e,i,a),eps*x)
                            self.put(L,col,i,(e,g,a),eps*x)
                            # The wedge component of this symmetric sum cancels.
                    self.put(L,j1,e,(e,i,a),-s1*parity*A.get((a,h),0))
        return Walk(L)@self.Y

    def triple(self,M):
        f = lambda a,b: rank(Walk({(i,j):v for (i,j),v in M.w.items()
                                   if (not a or j not in self.bottom) and (not b or i not in self.top)}))
        return f(1,0),f(1,1),f(0,1)


def matrix_test(m,exhaustive=True):
    X = Exterior(m)
    status = {}
    tested = 0
    if exhaustive:
        for i,j in product(X.mid,repeat=2):
            X.test(X.lower({(i,j):1}),Q(-1,2))
            tested += 1
        for i,j in product(X.top,X.bottom):
            X.test(Walk({(i,j):1}),Q(7,3))
            tested += 1
    q = comb(m,2)
    for name,S in nil_eigenvalues(m):
        T = X.lower(S)
        X.test(T,Q(-1,2))
        tested += 1
        L,M,R = X.triple(T)
        l = rank(Walk(S))
        b = q-comb(m-l,2)
        assert L==R==M+b
        assert rank(T)==M+2*b
        k = l+comb(m+1,2)*l-comb(l+2,3)-M
        assert 0<=k<=comb(l+2,3)
        status[name] = [l,k,M,L,R,rank(T)]
    T = X.lower({(i,i):1 for i in X.mid},True)
    X.test(T,1)
    assert rank(T)==2*q+m+comb(m,3)
    return dict(m=m,D=int(X.Y.trace()),ambient=X.d,full_tests=tested+1,ranks=status,
                second_jump=rank(T))


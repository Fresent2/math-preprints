"""Orbit propagation for weighted conjugation quandles and large classes.

Construct rows by simultaneously conjugating a previously computed row.
The explicit section and all generator transitions are checked over integers.
"""
from __future__ import annotations
from .colour import generated,conj,mul,inverse,ColourTable
from .ribbon import cyclic,Ribbon
from functools import lru_cache
from collections import deque
import numpy as np
import hashlib


def pgamma(t=2,extended=False):
    """Projective semilinear generators over F_{t^3}, t=2 or 3.

    Polynomial X^3+X+1 for t=2, X^3-X-1 for t=3.
    """
    if t not in (2,3):raise ValueError(t)
    q=t**3
    def tr(x):return [x%t,(x//t)%t,x//(t*t)]
    def conv(a):return sum((k%t)*t**j for j,k in enumerate(a))
    def add(a,b):return conv([x+y for x,y in zip(tr(a),tr(b))])
    def m(a,b):
        w=[0]*5
        for i,x in enumerate(tr(a)):
            for j,y in enumerate(tr(b)):w[i+j]+=x*y
        for l in (4,3):
            w[l-3]+=w[l]
            w[l-2]+=w[l]
        return conv(w[:3])
    def power(a,k):
        z=1
        for _ in range(k):z=m(a,z)
        return z
    assert all(power(i,q-1)==1 for i in range(1,q))
    h=next(i for i in range(1,q)if len({power(i,l)for l in range(q-1)})==q-1)
    scale=h if (extended or t==2) else m(h,h)
    T=tuple([add(i,1) for i in range(q)]+[q])
    L=tuple([m(i,scale) for i in range(q)]+[q])
    M=tuple([q]+[m(t-1,power(i,q-2))for i in range(1,q)]+[0])
    S=tuple([power(i,t) for i in range(q)]+[q])
    return [T,L,M,S]


def character(C,root,choice=None):
    """Return modulus, character log map and chosen generator if cyclic."""
    z=cyclic(C)
    if z is not None and choice is None:
        h,logs=z
        return len(C),logs,h
    if choice is None or choice=='trivial':
        return 1,{g:0 for g in C},None
    if isinstance(choice,dict):
        r,logs=choice['r'],choice['logs']
        assert set(logs)==C
        assert all(0<=k<r for k in logs.values())
        assert all((logs[mul(g,h)]-logs[g]-logs[h])%r==0 for g in C for h in C)
        return r,logs,None
    raise ValueError(choice)


class SparsePreimage(ColourTable):
    """Preimages are built only for ordered pairs actually used."""
    def __init__(self,name,L,reps,meta):
        self.name=name
        self.q=q=len(L)
        self.L=L
        self.inv=np.empty_like(L)
        for j in range(q):
            self.inv[j,L[j]]=np.arange(q,dtype=L.dtype)
        self.meta=meta
        self.reps=np.array([a for a,_ in reps],dtype=np.int32)
        self.weights=np.array([c for _,c in reps],dtype=np.int64)
        self._fast_rows={}

    def fibres(self,a,b):
        """Sort the maps y -> L[y,x], one x at a time."""
        q=self.q
        if not hasattr(self,'_all'):
            self._all=np.empty((q,q),dtype=self.L.dtype)
            self._off=np.empty((q,q+1),dtype='int32')
            for j in range(q):
                col=self.L[:,j]
                self._all[j]=np.argsort(col,kind='stable')
                self._off[j,0]=0
                self._off[j,1:]=np.cumsum(np.bincount(col,minlength=q))
        start=self._off[a,b]
        lengths=self._off[a,b+1]-start
        ix=np.repeat(np.arange(len(a)),lengths)
        off=(start-np.cumsum(lengths)+lengths)[ix]+np.arange(len(ix))
        return ix,self._all[a[ix],off]


class OrbitRibbon(Ribbon):
    def __init__(self,name,gens,root,choice=None,G=None):
        G=generated(gens) if G is None else G
        assert root in G
        section={}
        for g in sorted(G):section.setdefault(conj(g,root),g)
        C={g for g in G if conj(g,root)==root}
        r,logs,h=character(C,root,choice)
        self.r=r
        self.generator=h
        self.exponent=logs[root]
        X=[root]+sorted(set(section)-{root})
        arr={a:i for i,a in enumerate(X)}
        q=self.q=len(X)
        assert len(C)*q==len(G) and q<32768 and r<32768
        invs=[inverse(section[a])for a in X]
        def transition(g):
            P=np.array([arr[conj(g,a)]for a in X],dtype='int32')
            U=np.array([logs[mul(invs[P[i]],mul(g,section[a]))]for i,a in enumerate(X)],dtype='int32')
            return P,U
        moves=[transition(g)for g in gens]
        L=np.empty((q,q),dtype='<i2')
        H=np.empty_like(L)
        P,U=transition(root)
        L[0]=P
        H[0]=(U-logs[root])%r
        # Modifying a section changes the local weight by a coboundary.
        # Conjugating inputs by g changes it by U[x*y]-U[y].
        frontier=deque([0])
        seen={0}
        while frontier:
            x=frontier.popleft()
            for a,(P,U) in enumerate(moves):
                z=int(P[x])
                if z in seen:continue
                L[z,P]=P[L[x]]
                H[z,P]=(H[x]+U[L[x]]-U)%r
                frontier.append(z)
                seen.add(z)
        assert len(seen)==q
        assert np.all(np.diag(H)==0)
        assert np.array_equal(np.diag(L),np.arange(q))
        remaining=set(range(q))
        reps=[]
        while remaining:
            a=min(remaining)
            orb={arr[conj(g,X[a])]for g in C}
            assert orb<=remaining
            remaining-=orb
            reps.append((a,len(orb)))
        self.meta=dict(generators=gens,root=root,order=len(G),class_size=q,centralizer=len(C),
             centralizer_orbits=len(reps),generator=h,base_exponent=self.exponent,character_order=r,
             action_sha256=hashlib.sha256(L.tobytes()).hexdigest(),
             weights_sha256=hashlib.sha256(H.tobytes()).hexdigest())
        self.t=SparsePreimage(name,L,reps,self.meta)
        self.H=H
        self._moves=moves

    def generator_check(self):
        """Verify all q² pairs for each group generator."""
        L,H=self.t.L,self.H
        for P,U in self._moves:
            for x in range(self.q):
                assert np.array_equal(L[P[x],P],P[L[x]])
                assert np.all((H[P[x],P]-H[x]-U[L[x]]+U)%self.r==0)
        return True

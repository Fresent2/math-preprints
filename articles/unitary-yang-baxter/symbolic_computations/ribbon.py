"""Longitude-weighted conjugation colourings for cyclic centralizers."""
from __future__ import annotations
from functools import lru_cache
from .colour import (conj,mul,inverse,generated,from_group,relations,gauss)
import numpy as np


def cyclic(elements):
    """Find a generator and the complete discrete log table, or None."""
    for g in sorted(elements):
        v=g
        logs={}
        for k in range(len(elements)):
            if v in logs:break
            logs[v]=(k+1)%len(elements)
            v=mul(g,v)
        if len(logs)==len(elements):
            return g,logs
    return None


class Ribbon:
    def __init__(self,name,gens,root):
        G=generated(gens)
        assert root in G
        section={}
        for g in sorted(G):
            section.setdefault(conj(g,root),g)
        centralizer={g for g in G if conj(g,root)==root}
        h=cyclic(centralizer)
        if not h:raise ValueError('non-cyclic centralizer')
        s,logs=h
        self.r=len(logs)
        C=[root]+sorted(set(section)-{root})
        self.t=t=from_group(name,gens,root,G,C)
        self.q=len(C)
        self.generator=s
        self.exponent=logs[root]
        # log(t_{x*y}^{-1} x t_y root^{-1}). The final factor
        # removes the framing on each colour.
        z=[inverse(section[a]) for a in C]
        u=[mul(section[b],inverse(root)) for b in C]
        self.H=np.array([[logs[mul(z[t.L[i,j]],mul(a,u[j]))] for j in range(self.q)]
                   for i,a in enumerate(C)],dtype='int32')
        assert np.all(np.diag(self.H)==0)
        self.meta=t.meta|dict(generator=s,order_centralizer=self.r,base_exponent=self.exponent)

    def histogram(self,n,word):
        """Return exact multiplicities of the powers of an r-th root."""
        num,rel=relations(n,word)
        signs=[1 if i>0 else -1 for i in reversed(word)]
        out=np.zeros(self.r,dtype='int64')
        def observe(A,w):
            x=np.zeros(len(w),dtype='int64')
            for (o,a,b),sign in zip(rel,signs):
                x+=sign*self.H[A[o],A[a]]
            np.add.at(out,x%self.r,w)
        total=self.t.count(n,word,observer=observe)
        assert int(out.sum())*self.q==total<2**62
        return [int(i)*self.q for i in out]

    def direct(self,n,word):
        """Dense enumeration divided by the simultaneous class symmetry."""
        q=self.q
        assert q**(n-1)<=3000000
        if n==1:
            assert not word
            return [q]+[0]*(self.r-1)
        labels=np.indices([q]*(n-1),dtype=np.int32).reshape((n-1,-1))
        initial=[np.zeros(labels.shape[1],dtype=np.int32),*labels]
        current=list(initial)
        phase=np.zeros(labels.shape[1],dtype=np.int32)
        for j in reversed(word):
            i=abs(j)-1
            a,b=current[i:i+2]
            if j>0:
                phase+=self.H[a,b]
                current[i:i+2]=self.t.L[a,b],a
            else:
                c=self.t.inv[b,a]
                phase-=self.H[b,c]
                current[i:i+2]=b,c
        keep=np.logical_and.reduce([x==y for x,y in zip(initial,current)])
        return [q*int(x) for x in np.bincount(phase[keep]%self.r,minlength=self.r)]

    def verify(self):
        """All triples, integer arithmetic."""
        L,H=self.t.L,self.H
        for x in range(self.q):
            xy=L[x][:,None]
            xz=L[x][None,:]
            assert np.array_equal(L[x,L],L[xy,xz])
            assert np.all((H+H[x,L]-H[x][None,:]-H[xy,xz])%self.r==0)
        return True


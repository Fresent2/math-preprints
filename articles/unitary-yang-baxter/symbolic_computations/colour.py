"""Conjugation-quandle traces by Wirtinger constraints on a braid closure.

No random assignment, no matrix of size |Q|^n, no group package.
Group multiplication composes permutations from right to left.
"""
from __future__ import annotations
from functools import lru_cache
from itertools import combinations, permutations
import hashlib
import numpy as np
from .polynomials import gauss


def mul(a,b):
    return tuple(a[i] for i in b)


def inverse(a):
    r=list(a)
    for i,k in enumerate(a):
        r[k]=i
    return tuple(r)


def conj(a,b):
    return mul(mul(a,b),inverse(a))


def generated(gens):
    e=tuple(range(len(gens[0])))
    group={e}
    frontier=[e]
    for g in frontier:
        for a in gens:
            u=mul(a,g)
            if u not in group:
                group.add(u)
                frontier.append(u)
    return group


def cycle(letters):
    indices=[ord(x)-97 for x in letters]
    a=list(range(len(indices)))
    for i,j in zip(indices,indices[1:]+indices[:1]):
        a[i]=j
    return tuple(a)


def projective(a,b,c,d,p=7):
    def image(u):
        x,y=(a,c) if u==p else (a*u+b,c*u+d)
        return (x*pow(y,-1,p))%p if y%p else p
    return tuple(image(u) for u in range(p+1))


def group_data(name):
    if name=='PSL':
        generators=[projective(1,1,0,1),projective(0,-1,1,0)]
        root=projective(0,1,-1,1)
        size,count=168,56
    elif name=='M11':
        generators=[cycle('abcdefghijk'),cycle('abcejikdghf')]
        root=generators[0]
        size,count=7920,720
    elif name=='S3':
        generators=[(1,0,2),(0,2,1)]
        root=generators[0]
        size,count=6,3
    else:
        raise ValueError(name)
    group=generated(generators)
    assert len(group)==size and root in group
    Q=[root]+sorted({conj(g,root) for g in group}-{root})
    assert len(Q)==count
    return generators,root,group,Q


@lru_cache(None)
def quandle(name):
    generators,root,group,Q=group_data(name)
    return from_group(name,generators,root,group,Q)


def from_group(name,generators,root,group=None,Q=None):
    if group is None:
        group=generated(generators)
    if root not in group:
        raise ValueError("basepoint outside group")
    if Q is None:
        Q=[root]+sorted({conj(g,root) for g in group}-{root})
    index={a:i for i,a in enumerate(Q)}
    # Each translation is conjugation by a member of the ambient group.
    # This construction proves self-distributivity by the group law.
    L=np.array([[index[conj(a,b)] for b in Q] for a in Q],dtype='<i4')
    n=len(Q)
    assert np.all(np.sort(L,axis=1)==np.arange(n)[None,:])
    assert np.array_equal(np.diag(L),np.arange(n))
    # The centralizer acts on the second chosen arc after the first has
    # been fixed to root. Use one representative per orbit with its size.
    centralizer=[g for g in group if conj(g,root)==root]
    assert len(centralizer)*n==len(group)
    remaining=set(range(n))
    reps=[]
    while remaining:
        a=min(remaining)
        orbit={index[conj(g,Q[a])] for g in centralizer}
        assert orbit.issubset(remaining)
        reps.append((a,len(orbit)))
        remaining.difference_update(orbit)
    return ColourTable(name,L,reps,dict(generators=generators,root=root,
        order=len(group),class_size=n,centralizer=len(centralizer),
        centralizer_orbits=len(reps),action_sha256=hashlib.sha256(L.tobytes()).hexdigest()))


def relations(n, word):
    """Each relation (o,a,b) means b = o a o^-1.

    One variable per under-arc, or one for a component with no underpass.
    """
    G=gauss(n,word)
    signs={}
    for row in G:
        for k,up,v in row:
            signs[k]=signs.get(k,1)*v
    over, under, size = {}, {}, 0
    for row in G:
        m=max(1,sum(not up for _,up,_ in row))
        j=0
        for k, up, _ in row:
            if up:
                over[k]=size+j
            else:
                l=(j+1)%m
                under[k]=(size+j,size+l) if signs[k]==1 else (size+l,size+j)
                j=l
        assert j==0
        size+=m
    return size,tuple((over[k],)+under[k] for k in range(len(word)))


def _propagate(known,unused):
    """Close a set of known variables. 'pre' may branch or eliminate."""
    known,unused=set(known),list(unused)
    moves=[]
    while True:
        # Prefer filtering and deterministic propagation before preimages.
        need,move,idx=3,None,None
        for j,(o,a,b) in enumerate(unused):
            if {o,a,b}<=known:
                need,move,idx=0,('eq',o,a,b),j
                break
            if need>1 and o in known and (a in known or b in known):
                need,idx=1,j
                move=('out',o,a,b) if a in known else ('in',o,a,b)
            if need>2 and a in known and b in known:
                need,move,idx=2,('pre',o,a,b),j
        if move is None:
            return known,unused,moves
        del unused[idx]
        known.update(move[1:])
        moves.append(move)


@lru_cache(maxsize=20000)
def plan(num, rel):
    # Enumerate small seed sets until the whole presentation is determined
    # up to explicit fibres. The order is a speed choice, never a cutoff.
    for k in range(1,num+1):
        candidates=[]
        for seed in combinations(range(num),k):
            known,unused,moves=_propagate(seed,rel)
            if len(known)==num:
                candidates.append((sum(t[0]=='pre' for t in moves),seed))
                if candidates[-1][0]==0:
                    break
        if candidates:
            break
    seed=min(candidates)[1]
    best=None
    for order in permutations(seed) if k<=4 else [seed]:
        known,unused,moves,cost=set(),rel,[],[]
        for v in order:
            known.add(v)
            moves.append(('seed',v))
            known,unused,new_moves=_propagate(known,unused)
            moves+=new_moves
            cost.append((len(unused),sum(t[0]=='pre' for t in new_moves)))
        assert len(known)==num and not unused
        result=(tuple(cost),tuple(moves))
        if best is None or result<best:
            best=result
    if k==4 and num<=24:
        # With a four-arc presentation, a free fourth seed before any
        # consistency check may cause billions of avoidable branches.
        # Look for a triple that closes at least one exact relation first.
        # Only the ordering changes; no assignment is pruned on a heuristic.
        for triple in combinations(range(num),3):
            seen,rem,suffix=_propagate(triple,rel)
            if any(m[0]=='pre' for m in suffix) or not any(m[0]=='eq' for m in suffix):
                continue
            for last in sorted(set(range(num))-seen):
                known,unused,moves=_propagate(seen|{last},rem)
                if unused or len(known)!=num or any(m[0]=='pre'for m in moves):
                    continue
                return tuple([('seed',v)for v in triple]+suffix+[('seed',last)]+moves)
    return best[1]


class ColourTable:
    def __init__(self,name,L,reps,meta):
        self.name=name
        self.q=q=len(L)
        self.L=L
        self.inv=np.argsort(L,axis=1).astype(np.int32)
        self.meta=meta
        self.reps=np.array([a for a,_ in reps],dtype=np.int32)
        self.weights=np.array([c for _,c in reps],dtype=np.int64)
        key=(np.arange(q,dtype=np.int32)[None,:]*q+L).ravel()
        self.offsets=np.r_[0,np.cumsum(np.bincount(key,minlength=q*q))]
        self.values=(np.argsort(key,kind='stable')//q).astype(np.int32)

    def count(self,n,word,batch=100000,certificate=False,observer=None):
        num,rel=relations(n,word)
        moves=plan(num,rel)
        q=self.q
        def run(step,seedno,A,w):
            for pos in range(step,len(moves)):
                m=moves[pos]
                if not len(w):
                    return 0
                if m[0]=='seed':
                    v=m[1]
                    if seedno==0:
                        A[v]=np.zeros(1,dtype=np.int32)
                        seedno=1
                        continue
                    opts=self.reps if seedno==1 else np.arange(q,dtype=np.int32)
                    total=0
                    size=len(w)*len(opts)
                    for start in range(0,size,batch):
                        ids=np.arange(start,min(start+batch,size),dtype=np.int64)
                        i,j=divmod(ids,len(opts))
                        B={k:x[i] for k,x in A.items()}
                        B[v]=opts[j]
                        wt=w[i]*self.weights[j] if seedno==1 else w[i]
                        total+=run(pos+1,seedno+1,B,wt)
                    return total
                op,o,a,b=m
                if op=='out':
                    A[b]=self.L[A[o],A[a]]
                elif op=='in':
                    A[a]=self.inv[A[o],A[b]]
                elif op=='eq':
                    ix=np.flatnonzero(self.L[A[o],A[a]]==A[b])
                    if len(ix)!=len(w):
                        w=w[ix]
                        A={k:x[ix] for k,x in A.items()}
                else:
                    assert op=='pre'
                    if hasattr(self,'fibres'):
                        ix,sources=self.fibres(A[a],A[b])
                    else:
                        key=A[a]*q+A[b]
                        start=self.offsets[key]
                        lengths=self.offsets[key+1]-start
                        ix=np.repeat(np.arange(len(w)),lengths)
                        off=(start-np.cumsum(lengths)+lengths)[ix]+np.arange(len(ix))
                        sources=self.values[off]
                    w=w[ix]
                    A={k:x[ix] for k,x in A.items()}
                    A[o]=sources
            if observer is not None and len(w):
                observer(A,w)
            return sum(map(int,w))
        result=q*run(0,0,{},np.ones(1,dtype=np.int64))
        return (result,rel,moves) if certificate else result

    def direct(self,n,word):
        """Independent fixed-point sum on Q^n with first input fixed."""
        q=self.q
        if q**(n-1)>3000000:
            raise ValueError("for larger cases use count()")
        if n==1:
            if word: raise ValueError(word)
            return q
        labels=np.indices([q]*(n-1),dtype=np.int32).reshape((n-1,-1))
        initial=[np.zeros(labels.shape[1],dtype=np.int32),*labels]
        current=list(initial)
        for j in reversed(word):
            i=abs(j)-1
            a,b=current[i:i+2]
            current[i:i+2]=(self.L[a,b],a) if j>0 else (b,self.inv[b,a])
        return q*int(np.count_nonzero(np.logical_and.reduce(
            [x==y for x,y in zip(initial,current)])))


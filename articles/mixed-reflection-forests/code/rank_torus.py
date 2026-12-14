"""Scalar rank spectra from the lattice and trace residues, with arbitrary top.
For r<=2 each nonempty support of the invariant lower part costs one rank.
For larger r this shortcut is used if the ideal vectors are affinely independent.
"""
from fractions import Fraction as Q
from itertools import combinations
from collections import defaultdict,Counter
from check_gt import rank,add,patterns,gt,compose
from lattice import evaluate
from arcs import prepare,formula
from cup_weights import dimension
from residues import check as extract
from matching import strip

def compute(n,r,shape,detail=False,record=None):
    assert 1<=r<=n//2
    L,m,h,A,M,B=prepare(n,r,shape);q=dimension(L[r:n-r])
    if record is None:record=extract(n,r,shape,entries=True)
    path=[a[n-r-1] for a in patterns(L)]
    E,wts=gt(n,L)
    Bcas=add(*[(1,compose(E[i,k],E[k,i])) for i in range(n-r,n) for k in range(n-r,n)])
    cb=sum(t*(t+r-1-2*i) for i,t in enumerate(L[n-r:]))
    out={}
    for v,data in record['points'].items():
        u=int(-2*Q(v))
        graph=evaluate(n,r,L,u,True);label={a['nu']:a for a in graph['labels']}
        scalar=[];cr=None
        support={}
        for row in data['lines']:
            nu=tuple(row['nu'])
            if row['j']==h:
                cr,b=divmod(row['rank'],q);assert not b
                continue
            T={(i,j):x for i,j,x in row['matrix']}
            I=label[nu]['ideal']
            w=Counter(strip(L[r:],nu))
            assert w==Counter(c for e in I for x,y in graph['nodes'][e]['arcs'] for c in range(x+1,y+1))
            # For a fixed source type tau all output components have the same
            # reflected content multiset. This checks nonnegative residuals
            # and separation of predicted Y types through column supports.
            for tau in set(path[k] for i,k in T):
                c=Counter(strip(L[r:],tau))
                assert c<=w
                key=(tau,tuple(sorted((w-c).items())))
                assert key not in support
                support[key]=I
                target=cb+sum(count*(r+2*(u-content)) for content,count in (w-c).items())
                block={(i,j):x for (i,j),x in T.items() if path[j]==tau}
                assert not add((1,compose(Bcas,block)),(-target,block))
                assert all(sum(wts[i][-r:])==sum(L[n-r:])+sum((w-c).values()) for i,j in block)
            scalar.append((I,T))
        assert cr and len(scalar)==len(label)-1
        rows=[];ranks=set(range(0,q*cr+1,cr))
        val=rank({(i,0):1 for i in range(len(scalar))}|
                 {(i,e+1):1 for i,(I,T) in enumerate(scalar) for e in I})
        if val!=len(scalar):
            raise ValueError('nontrivial coefficient ratios remain on this support')
        for size in range(1,len(scalar)+1):
            for select in combinations(scalar,size):
                W=add(*[(1,T) for I,T in select])
                k=rank(W);ranks.add(k)
                rows.append(dict(ideals=[I for I,T in select],rank=k))
        delta=formula(n,r,L,u)['delta']
        a=dict(ranks=sorted(ranks),scope='all' if delta==len(scalar) else 'invariant lower components and arbitrary top',
               colour_rank=cr,q=q,nonempty_supports=len(rows))
        if detail:a.update(nodes=graph['nodes'],sums=rows)
        out[v]=a
    return out
if __name__=='__main__':
    import sys,json
    n,r,*shape=map(int,sys.argv[1:])
    print(json.dumps(compute(n,r,shape,True),indent=2))


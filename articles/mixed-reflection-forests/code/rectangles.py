"""Rectangular closed list. Supports an arbitrary number of determinant columns.
Each box is read in zero-based coordinates (a,d)."""
from fractions import Fraction as Q
from itertools import product
from collections import Counter,defaultdict
from math import comb
from duality import dim,parts

def subpartitions(p,b):
    for j in range(p*b+1):
        yield from parts(j,p,b)

def sizes(n,r,D,w):
    assert 0<D<n and w>0 and 0<2*r<=n
    f=min(D,n-D);m=n-2*r;k=min(f,r);p=f-k
    return f,m,k,p

def near_ends(n,r,D,w):
    """Ranks of all powers for a column, row or its contragredient."""
    f,m,k,p=sizes(n,r,D,w)
    if w!=1 and f>1:return None
    weights=Counter()
    if w==1:
        for a,b in product(range(r+1),repeat=2):
            t=D-a-b
            if 0<=t<=m:weights[a-b]+=comb(r,a)*comb(r,b)*comb(m,t)
    else:
        for a in range(w+1):
            for b in range(w-a+1):
                t=w-a-b
                weights[a-b]+=comb(r+a-1,a)*comb(r+b-1,b)*(comb(m+t-1,t) if t else 1)
    h=k*w
    ans=[sum((i-j+1)*(weights[i]-weights[i+2]) for i in range(j,h+1)) for j in range(h+1)]
    assert ans[0]==dim((w,)*D+(0,)*(n-D))
    return ans

def closed(n,r,D,w,c=0):
    f,m,k,p=sizes(n,r,D,w)
    h=w*k
    q=dim((w,)*p+(0,)*(m-p))
    out=[];roots=defaultdict(Counter)
    z=near_ends(n,r,D,w)
    ranksets={}
    ab=dim((w,)*k+(0,)*(r-k)) if f<r else 1
    top=[ab*i for i in range(q+1)]
    for a,d in product(range(k),range(w)):
        s=D-w+d-a
        j=w*a+d*(k-a)
        v=str(Q(s,2)-c)
        delta=dim((d,)*p+(0,)*(m-p))**2
        assert j<h and not roots[v][j]
        roots[v][j]=delta
        record=dict(a=a,d=d,j=j,v=v,p=p,delta=delta)
        out.append(record)
        if z is not None:
            ranksets[v]=sorted(set(top+[z[j]]))
    if z is not None:
        assert len(ranksets)==h and z[-1]==top[-1]
    return dict(h=h,q=q,records=out,generic_dimension=q*q,generic_ranks=top,
                roots=dict(roots),rank_sets=ranksets if z is not None else None)

def compare(n,r,D,w,data):
    f=closed(n,r,D,w)
    assert f['generic_dimension']==data['generic_dimension']
    assert f['roots']=={t:{int(j):x for j,x in v.items()} for t,v in data['roots'].items()}
    if 'sectors' in data:
        m=n-2*r
        expected=Counter()
        for row in f['records']:
            for nu in subpartitions(row['p'],row['d']):
                eta=nu+(0,)*(m-2*len(nu))+tuple(-a for a in nu[::-1])
                expected[row['v'],row['j'],eta]+=1
        actual=Counter()
        for sec in data['sectors']:
            for t,value in sec['roots'].items(): actual[t,sec['j'],tuple(sec['eta'])]+=value
        assert expected==actual,(expected,actual)
    return f

if __name__=='__main__':
    import sys,json
    n,r,D,w,*c=map(int,sys.argv[1:])
    print(json.dumps(closed(n,r,D,w,*c),indent=2))


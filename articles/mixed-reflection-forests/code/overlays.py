"""Positive formula by pairs of Gelfand--Tsetlin patterns, no TL inversion.
A row of h particles uses positions G_i+1-i.  Horizontal and vertical
lattice edges are recorded with their natural orientation.  At a vertex
covered twice pair the incoming and the outgoing edges separately.
"""
from collections import Counter,defaultdict
from itertools import product
from math import prod

def rows(Z):
    if not Z:yield ();return
    for z in product(*(range(y+1,x+1) for x,y in zip(Z,Z[1:]))):
        for a in rows(z):yield a+(Z,)

def families(Z,C):
    for pattern in rows(tuple(Z)):
        last=()
        links=set();powers=[]
        for h,row in enumerate(pattern,1):
            start=last+(1-h-C,)
            powers.append(sum(row)-sum(start))
            for x,y in zip(start,row):
                assert x<=y
                for t in range(x,y):links.add(((t,h),(t+1,h)))
                links.add(((y,h),(y,h+1)))
            last=row
        yield links,tuple(powers)

def pairing(left,right,m):
    traces=defaultdict(list)
    for a,b in left^right:
        traces[a].append((1,b))
        traces[b].append((-1,a))
    ends={}
    for v,incident in traces.items():
        if len(incident)==1:
            assert v[1]==m+1
            ends[v]=incident[0][1]
        else:assert len(incident) in (2,4)
    pairs=[]
    while ends:
        a,b=ends.popitem()
        x=a
        while b not in ends:
            adj=traces[b]
            if len(adj)==4:
                sign=next(s for s,w in adj if w==x)
                y,=(w for s,w in adj if w!=x and s==sign)
            else:y,=(w for _,w in adj if w!=x)
            x,b=b,y
        assert ends.pop(b)==x
        pairs.append(tuple(sorted((a[0],b[0]))))
    return tuple(sorted(pairs))

def count(X,Y,forbidden):
    m=len(X);assert len(Y)==m and m
    C=max(0,1-m-min(X[-1],Y[-1]))
    first=list(families(X,C));second=list(families(Y,C))
    histogram=Counter();weights=Counter()
    u=X[0]+Y[-1]+m-1
    for (P,I),(R,J) in product(first,second):
        pi=pairing(P,R,m)
        assert len(pi)==m-len(set(X)&set(Y))
        assert all((a in X)!=(b in X) for a,b in pi)
        histogram[pi]+=1
        if set(pi).isdisjoint(forbidden):
            weights[tuple(a+b-2*C-u for a,b in zip(I,J))]+=1
    return histogram,weights

def weight_character(shape):
    Z=tuple(x-i for i,x in enumerate(shape))
    C=max(0,-shape[-1])
    return Counter(tuple(a-C for a in powers) for _,powers in families(Z,C))

def check(rho,i,l):
    from cup_weights import dimension_cut
    from spectral import transverse
    p=dimension_cut(rho,i,l,True)
    h,w=count(p['X'],p['Y'],p['forbidden'])
    assert h==Counter({row['arcs']:row['weight'] for row in p['terms']})
    assert sum(w.values())==p['dimension']
    characters=transverse(rho,i,l)
    expect=Counter()
    for shape,c in characters.items():
        for a,d in weight_character(shape).items():expect[a]+=c*d
    assert expect==w
    return dict(rho=rho,i=i+1,length=l,dimension=sum(w.values()),raw=sum(h.values()),
                weights=[[a,w[a]] for a in sorted(w)],types=[[a,c] for a,c in sorted(characters.items())],
                table=p)

if __name__=='__main__':
    import json,sys
    i,l,*rho=map(int,sys.argv[1:])
    print(json.dumps(check(tuple(rho),i-1,l),indent=2))


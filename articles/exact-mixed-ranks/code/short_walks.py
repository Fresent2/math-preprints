"""Two cycle-index transforms using alternating walks of length at most 2(k+1).
A key (u,v) records two occupation vectors. The entries count signed paths.
No symbolic ring, polynomial ideal, or minor oracle.
"""
from fractions import Fraction as Q
from math import comb, factorial
from loops import inc, newton
from columns import add_degree,states,joint_width
from walks import Walk


def key_sum(a,b):
    return (add_degree(a[0],b[0]),add_degree(a[1],b[1]))


def times(X,Y):
    z = {}
    for a,u in X.items():
        for b,v in Y.items():
            inc(z,key_sum(a,b),u*v)
    return z


def unit(s):
    return {((0,)*s,(0,)*s):Q(1)}


def free(s,d):
    if d<0:
        return {}
    f = factorial(d)
    out = {}
    for a in states(s,d):
        z = f
        for i in a:
            z //= factorial(i)
        out[a,a]=z
    return out


def power(a,j,s):
    if a:
        h = sum(next(iter(a))[0])
        F = free(s,h)
        key = next(iter(F))
        c = a.get(key,0)
        if c and a == {k:c*w for k,w in F.items()}:
            return {k:c**j*w for k,w in free(s,h*j).items()}
    x=unit(s)
    while j:
        if j&1:
            x=times(x,a)
        j //= 2
        if j:
            a=times(a,a)
    return x


def traces(maps,k):
    s = len(maps)
    labels = [tuple(int(i==j) for i in range(s)) for j in range(s)]
    two = {}
    for i,A in enumerate(maps):
        for j,B in enumerate(maps):
            P = Walk(A).adj() @ Walk(B)
            if P.w:
                two[labels[i],labels[j]] = P
    readings = [None]
    path = two
    for h in range(1,k+1):
        readings.append({a:z.trace() for a,z in path.items() if z.trace()})
        if h==k:
            break
        extended = {}
        for a,M in path.items():
            for b,N in two.items():
                key = key_sum(a,b)
                if key not in extended:
                    extended[key] = Walk({})
                extended[key] = extended[key]+M@N
        path = {a:M for a,M in extended.items() if M.w}
    return readings


def exterior_counts(maps,k):
    """First sign transform, on colours of the two halves of a closed walk."""
    R = traces(maps,k)
    F = [unit(len(maps))]
    for a in range(1,k+1):
        z = {}
        for b in range(1,a+1):
            for e,x in times(R[b],F[a-b]).items():
                inc(z,e,(-1)**(b-1)*Q(x,a))
        assert all(z[v,u]==x for (u,v),x in z.items())
        F.append(z)
    return F


def degree(Z,bound):
    """Second sign transform, on a walk through occupation vectors."""
    if all(a==b for a,b in Z):
        assert all(x>0 for x in Z.values())
        return len(Z)
    return len(newton(Walk(Z),bound))-1


def count(blocks,goals,w=None,tails=None):
    assert sum(goals)>0
    s=len(blocks[0])
    assert all(len(L)==s for L in blocks)
    if w is None:
        w=joint_width(s,goals)
    if tails is None:
        tails=(0,)*len(goals)
    assert w>0 and len(blocks)==len(goals)==len(tails)
    assert all(0<=b<=a for a,b in zip(goals,tails))
    d=w*sum(goals)+sum(tails)
    C={}
    P=unit(s)
    for maps,k,b in zip(blocks,goals,tails):
        F=exterior_counts(maps,k+1)
        for key,x in times(F[k+1],free(s,d-k-1)).items():
            inc(C,key,x)
        P=times(P,times(power(F[k],w,s),F[b]))
    h=comb(d+s-1,d)
    r=degree(C,h)
    for key,x in P.items():
        inc(C,key,x)
    u=degree(C,h)
    assert 0<=r<=u<=h
    return dict(copies=d,width=w,states=h,base=r,marked=u,gain=u-r)


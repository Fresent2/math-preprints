"""Independent test for arbitrary rectangular width, r=1 or 2.
Construct highest lines as nested minors of the commuting raising operators.
Use a diagonal sl_2 projection, but all auxiliary rows in the last equation.
No published jump positions enter the kernels.
"""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import permutations
import time
from check_gt import gt,compose,add,bracket,residual,compress,integral,rank,lift
from duality import dim,spectra
from sanity import eye
from rectangles import subpartitions,compare,sizes
from catalog import canonical,dump,DATA

def check(n,r,D,w,full=True,trace=False):
    f,m,k,p=sizes(n,r,D,w)
    assert r in (1,2)
    E,W=gt(n,(w,)*D)
    h=k*w
    unit=eye(len(W))
    partner=list(range(n-r,n))+list(range(n-r-1,n-r-1-p,-1))
    def minor(l):
        result={}
        for perm in permutations(range(l)):
            v=unit
            for i,j in enumerate(perm):v=compose(E[i,partner[j]],v)
            sign=(-1)**sum(x>y for i,x in enumerate(perm) for y in perm[i+1:])
            result=add((1,result),(sign,v))
        return integral(result)
    generators={i:minor(i) for i in range(1,f+1)}
    def sym(T,delta):
        if r==1:return T
        size=delta[0]-delta[1]
        result=T
        for i in range(size):
            t=bracket(E[1,0],bracket(E[n-2,n-1],T))
            T=add((Q(-1,(i+1)*(size-i)),t))
            result=add((1,result),(1,T))
        return integral(result)
    out=defaultdict(list)
    for tau in subpartitions(f,w):
        T=unit
        for i,x in enumerate(tau):
            for z in range(x-(tau[i+1] if i+1<f else 0)):T=compose(generators[i+1],T)
        assert T
        delta=tau[:k]+(0,)*(r-k)
        eta=tau[k:]+(0,)*(m-2*p)+tuple(-x for x in tau[k:][::-1])
        M=sym(T,delta)
        assert M
        if r>1:
            for i,j in ((1,0),(0,1)):
                assert not bracket(add((1,E[i,j]),(1,E[n-r+i,n-r+j])),M)
        assert all(not bracket(E[i,j],M) for i,j in [(r-1,r),(n-r-1,n-r)] if i<j)
        out[sum(delta),eta].append((delta,M))
    first=Counter();gen=0;roots=defaultdict(Counter);records=[]
    for (j,eta),items in sorted(out.items()):
        U=[T for d,T in items]
        if trace:print('  sector',j,eta,len(U),flush=True)
        if full:
            A,B=compress([residual(E,n,r,T) for T in U])
        else:
            from flagcheck import diag
            A,B=compress([diag(E,n,r,T) for T in U])
        free,rs=spectra(A,B,j==h)
        d=dim(eta)
        first[j]+=d*len(U);gen+=d*free
        lifted={}
        for t,c in rs.items():
            roots[str(t)][j]+=int(c)*d
            ns=(A+t*B).nullspace()
            assert len(ns)==c
            lifted[str(t)]=[rank(lift(U,x)) for x in ns]
        records.append(dict(j=j,eta=eta,copies=len(U),delta=[d for d,T in items],degree=d,free=free,
                      roots={str(t):int(c) for t,c in rs.items()},A=A.tolist(),B=B.tolist(),highest_ranks=lifted))
    z=dict(N=n,r=r,shape=(w,)*D,dimension=len(W),sectors=records,
           generic_dimension=gen,first=[first[j] for j in range(h+1)],roots=dict(roots),
           method='raising minors, all auxiliary rows' if full else 'raising minors, paired diagonal rows')
    ans=compare(n,r,D,w,z)
    if ans['rank_sets'] is not None:
        for rec in records:
            for t,a in rec['highest_ranks'].items():
                assert a==[max(ans['rank_sets'][t])],(t,a,ans['rank_sets'])
    return canonical(z)

def name(n,r,D,w): return f'N{n}r{r}D{D}w{w}'
def run(trace=False):
    models=[(4,2,2,3),(4,2,2,4),(4,1,2,3),(5,2,2,3),(5,2,3,3),(5,1,3,3),
            (4,2,1,5),(5,2,4,3),(5,2,3,1),(6,2,3,3)]
    out={}
    for a in models:
        t=time.time()
        z=check(*a,full=True,trace=trace)
        print(name(*a),round(time.time()-t,2),z['dimension'],z['roots'],flush=True)
        out[name(*a)]=z
    return out

if __name__=='__main__':
    dump(DATA/'rectangles.json',run(True))


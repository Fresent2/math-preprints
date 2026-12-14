"""Three presentations by independent coefficient rows and a finite q-series check.
No division by factorials and no change to the original quadratic or cubic equations.
"""
from pathlib import Path
from coefficients import *
import sys
from time import perf_counter

# Truncated integer power series.
LIMIT=32
def series(a=1):return (a,)+(0,)*LIMIT
def add(*X):return tuple(map(sum,zip(*X))) if X else series(0)
def mul(*X):
    y=series()
    for v in X:
        z=[0]*(LIMIT+1)
        for i,a in enumerate(v):
            if a:
                for j,b in enumerate(y[:LIMIT+1-i]):z[i+j]+=a*b
        y=tuple(z)
    return y
def shift(x,k):return ((0,)*k+x)[:LIMIT+1]

@cache
def fac(n):return mul(*(add(series(),shift(series(-1),i)) for i in range(1,n+1)))
@cache
def inv(n):return mul(*(tuple(int(j%i==0) for j in range(LIMIT+1)) for i in range(1,n+1)))
@cache
def split(m,d):
    if m==1:return inv(d)
    return add(*(mul(inv(i),split(m-1,d-i)) for i in range(d+1)))
@cache
def rank1(d):return mul(split(3,d),split(3,d),fac(d))
@cache
def missing(d):
    return add(*(shift(mul(rank1(d-r),inv(r),series((-1)**r)),r*(r-1)//2) for r in range(d+1)))
@cache
def eight(d):
    return add(*(shift(mul(inv(r),missing(d-2*r)),r*(r-1)+r*(d-2*r))
                  for r in range(d//2+1)))
@cache
def nine(d):
    return add(*(shift(mul(inv(r),eight(d-r)),r*(r-1)//2) for r in range(d+1)))
def product_target(n):
    return mul(*(add(series(),shift(series(),i)) for i in range(1,LIMIT+1) for j in range(n)))
def compare():
    A=add(*(shift(eight(d),d) for d in range(LIMIT+1)))
    B=add(*(shift(nine(d),d) for d in range(LIMIT+1)))
    check(A==product_target(8))
    check(B==product_target(9))
    return dict(through=LIMIT,eight=A,nine=B)

# Coordinates and equations at one argument.
def v(a):return {(a,):1}
def difference(a,b):return total([a,scaled(b,-1)])
def root(i,j):return tuple(int(i==k)-int(j==k) for k in range(3))
def presentation(kind):
    if kind in ('sl3','twisted'):
        wt=[root(i,j) for i,j in product(range(3),repeat=2)]
        X=[v(i) for i in range(9)]
        if kind=='twisted':
            return wt,[{(3*i+k,3*k+j):1 for k in range(3)}
                       for i,j in product(range(3),repeat=2)]
        if kind=='sl3':
            X[8]=scaled(total([X[0],X[4]]),-1)
            wt=wt[:8]
        Q=[total(times([X[3*i+k],X[3*k+j]]) for k in range(3))
           for i,j in product(range(3),repeat=2)]
        if kind=='sl3':
            Q=[x if i not in (0,4) else difference(x,Q[8]) for i,x in enumerate(Q[:8])]
        return wt,Q
    X,Y,Z,P,Q,R,A,B=map(v,range(8))
    weights=[(2,0,0,0),(0,2,0,0),(1,1,0,0),(1,0,1,0),
             (0,1,1,0),(0,0,2,0),(1,0,0,1),(0,1,0,1)]
    def quad(x,y,z,w):return difference(times([x,y]),times([z,w]))
    eq=[quad(*args) for args in [(X,Y,Z,Z),(X,R,P,P),(Y,R,Q,Q),(X,Q,Z,P),
         (Z,Q,Y,P),(Z,R,P,Q),(X,B,Z,A),(Z,B,Y,A)]]
    h=quad(P,B,Q,A)
    if kind=='contracted':eq.extend(times([h,J]) for J in (R,A,B))
    elif kind=='reduced':eq.append(h)
    else:raise ValueError(kind)
    return weights,eq

@cache
def compositions(k,n):
    if k==1:return ((n,),)
    return tuple((i,)+p for i in range(n+1) for p in compositions(k-1,n-i))

@cache
def mons(n,d,e,lo=(0,0)):
    if not d:return ((),) if not e else ()
    return tuple(((i,x),)+z for i in range(lo[0],e//d+1)
                   for x in range(n) if (i,x)>=lo for z in mons(n,d-1,e-i,(i,x)))

def pol_rows(kind,n,eq,d,e):
    for f in eq:
        k=len(next(iter(f)))
        if k>d:continue
        for r in range(e+1):
            g={}
            for z,a in f.items():
                for I in compositions(k,r):
                    b=a
                    if kind=='twisted' and I[1]%2:b=-a
                    update(g,tuple(sorted(zip(I,z))),b)
            if g:
                for w in mons(n,d-k,e-r):
                    yield {tuple(sorted(y+w)):b for y,b in g.items()}

def rank(rows,V,field):
    if field==2:
        idx={x:j for j,x in enumerate(V)}
        pivots={}
        for f in rows:
            p=sum(1<<idx[k] for k,a in f.items() if a%2)
            while p:
                j=p.bit_length()-1
                z=pivots.get(j)
                if z is None:
                    pivots[j]=p
                    break
                p^=z
        return len(pivots),digest(sorted(pivots.items()))
    Q=Quotient(1,0,0,(0,))
    Q.col={x:j for j,x in enumerate(V)}
    return Q.add(rows),digest(Q.pivs)

def test(kind,d,e,fields):
    wt,eq=presentation(kind)
    n=len(wt)
    V=mons(n,d,e)
    G=defaultdict(list)
    W={}
    for u in V:
        w=tuple(map(sum,zip(*(wt[x] for i,x in u))))
        G[w].append(u)
        W[u]=w
    P=defaultdict(list)
    for z in pol_rows(kind,n,eq,d,e):
        w=W[next(iter(z))]
        check(all(W[k]==w for k in z))
        P[w].append(z)
    expected={'reduced':missing,'sl3':eight,'contracted':eight,'twisted':nine}[kind](d)[e]
    cert=[]
    for field in fields:
        rows=[(w,*rank(P[w],G[w],field)) for w in sorted(G)]
        r=sum(x[1] for x in rows)
        check(len(V)-r==expected,(kind,d,e,field,len(V),r,expected))
        cert.append(dict(field='Q' if field==0 else 'F2',rank=r,blocks=len(rows),pivots=digest(rows)))
    return dict(kind=kind,length=d,index=e,columns=len(V),rows=sum(map(len,P.values())),dimension=expected,certificates=cert)

def graph_check(D):
    out=[]
    for graph in ['xy xr yr xq yp zr xb ya pb',None]:
        # Replace the second list by the nine literal inversion pairs of
        # (* x p / y z q / b a r) in row-major order.
        L='xyzpqrab'
        M='*xpyzqbar'
        if graph is None:
            graph=' '.join(M[3*i+j]+M[3*k+l] for i,k in combinations(range(3),2)
                           for l,j in combinations(range(3),2))
        edges=[tuple(L.index(a) for a in e) for e in graph.split()]
        rows=[]
        for d in range(D+1):
            result=Counter()
            for w in compositions(8,d):
                result[tuple(sorted(w)),sum(w[i]*w[j] for i,j in edges)]+=1
            P=add(*(shift(mul(series(n),*(inv(a) for a in w if a)),k)
                    for (w,k),n in result.items()))
            check(P==missing(d),('graph',graph,d))
            rows.append(digest(P))
        out.append(dict(edges=graph,through_length=D,digests=rows))
    return out

def run(quick=False):
    t=perf_counter()
    out=dict(total=compare(),graph=graph_check(4 if quick else 9),tests=[])
    for kind in ('sl3','reduced','contracted','twisted'):
        for D in range(1,(5 if quick else (7 if kind=='twisted' else 8))+1):
            for d in range(1,D+1):
                fields=(0,2) if kind in ('sl3','twisted') else (0,)
                out['tests'].append(test(kind,d,D-d,fields))
            mons.cache_clear()
            print(kind,D,len(out['tests']),round(perf_counter()-t,2),flush=True)
    return out
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'rank_three.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')


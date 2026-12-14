"""Two independent ranks in the original zero-product ring, over Q.

For each (m,d,e) compute multiplication by (tr K)^m on the shifted
quotient and, separately, the simultaneous kernel of all entries of K.
Zero weight detects nonzero GL_m modules with trivial scalar action.
"""
from pathlib import Path
import sys
from coefficients import *
from fractions import Fraction
from math import lcm

def coordinates(Q,u):
    # Keep the actual scale of each vector until the matrix is transposed.
    r=Q.convert(u)
    todo=[]
    for k in r:
        if k in Q.position:heappush(todo,Q.position[k])
    seen=set(todo)
    while todo:
        k,f=Q.table[heappop(todo)]
        if k not in r:continue
        t=Fraction(r[k],f[k])
        for j,a in f.items():
            update(r,j,-t*a)
            if j in Q.position and Q.position[j] not in seen:
                seen.add(Q.position[j]);heappush(todo,Q.position[j])
    return r

def cleared(r):
    d=lcm(*(x.denominator for x in r.values()))
    return {k:int(x*d) for k,x in r.items()}

def basis(Q):
    return [v for v,i in Q.col.items() if i not in Q.position]

def test(m,d,e):
    w=(0,)*m
    R=Quotient(m,d,e,w)
    base=R.summary()
    n=R.dim()
    v=basis(R)
    h=d-m
    z=rk=0
    source=None
    if 0<=h<=e:
        R0=Quotient(m,h,e-h,w)
        z=R0.dim()
        source=R0.summary()
        top=times([theta(m)]*m)
        rk=R.add(times([top,{tuple((i+1,a,b) for i,a,b in mon):1}])
                 for mon in basis(R0))
    Q=Quotient(1,0,0,(0,))
    Q.col={j:j for j in range(n)}
    Q.nc=n
    targets=[]
    for a,b in product(range(m),repeat=2):
        if Q.rank==n:break
        wt=list(w)
        wt[a]+=1
        wt[b]-=1
        W=Quotient(m,d+1,e,tuple(wt))
        A=defaultdict(dict)
        for j,x in enumerate(v):
            for k,c in coordinates(W,{tuple(sorted(x+((0,a,b),))):1}).items():
                A[k][j]=c
        Q.add(cleared(row) for row in A.values())
        targets.append([a,b,W.summary(),Q.rank])
    check(n-Q.rank==z==rk,('two annihilators',m,d,e,n,z,rk,n-Q.rank))
    words.cache_clear()
    return dict(m=m,length=d,index=e,zero_weight=base,
                shifted_source=source,shifted_dimension=z,
                trace_multiplication_rank=rk,annihilator_dimension=n-Q.rank,
                augmented_pivots=digest(R.pivs),simultaneous_pivots=digest(Q.pivs),
                targets=targets)

def run(quick=False):
    result=[]
    for m,D in ((1,7),(2,9),(3,7),(4,6)):
        if quick:D=min(D,6 if m<=3 else 5)
        for u in range(D+1):
            for d in range(int(u>0),u+1):
                result.append(test(m,d,u-d))
            print('done',m,u,len(result),flush=True)
    return dict(field='Q',weight='zero',tests=result)
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'socle.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')


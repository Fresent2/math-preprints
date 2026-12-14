"""Coefficient-ideal, Jordan-image and character computations for determinantal jets.
No use of radical membership. Monomials split by row and column multiplicities
and pole sum. Each representative is weighted by its permutation orbit size.
"""
from coefficients import *
from currents import parts,weak_weights
from math import factorial,prod,comb
from time import perf_counter
from pathlib import Path
import sys

def dim_schur(m,lam):
    mu=lam+(0,)*(m-len(lam))
    pairs=list(combinations(range(m),2))
    return prod(mu[i]-mu[j]+j-i for i,j in pairs)//prod(j-i for i,j in pairs)

def cauchy(a,b,lam,d):
    H=[1]+[0]*d
    for i in range(lam[0]):
        r=sum(u>i for u in lam)
        G=[sum(dim_schur(a,p)*dim_schur(b,p) for p in parts(k,k)
            if len(p)<=min(a,b,r)) for k in range(d+1)]
        H=[sum(G[j]*H[k-j] for j in range(k+1)) for k in range(d+1)]
    return H[d]

def mult(L):
    return factorial(len(L))//prod(factorial(n) for n in Counter(L).values())

def monos(L,A,B):
    R=tuple(i for i,c in enumerate(A) for _ in range(c))
    def extend(r,b,p):
        if r==len(R):yield ();return
        for j,z in enumerate(b):
            if not z:continue
            for i in range(L):
                t=(R[r],j,i)
                if p and t<p:continue
                for rest in extend(r+1,b[:j]+(z-1,)+b[j+1:],t):
                    yield (t,)+rest
    yield from extend(0,B,())

def minors(L,lam,A,B):
    for q in range(1,min(len(A),len(B),sum(A))+1):
        bound=sum(lam[:q])
        if L*q<=bound:continue
        for I in combinations([i for i,a in enumerate(A) if a],q):
            for J in combinations([i for i,b in enumerate(B) if b],q):
                pools=defaultdict(dict)
                for z in product(range(L),repeat=q):
                    if sum(z)+q<=bound:continue
                    for p in permutations(range(q)):
                        w=tuple((a,J[p[i]],z[i]) for i,a in enumerate(I))
                        sign=(-1)**sum(p[i]>p[j] for i,j in combinations(range(q),2))
                        update(pools[sum(z)],w,sign)
                a=tuple(x-int(i in I) for i,x in enumerate(A))
                b=tuple(x-int(i in J) for i,x in enumerate(B))
                for t in monos(L,a,b):
                    for h,P in pools.items():
                        yield h+sum(x[2] for x in t),{tuple(sorted(t+s)):c for s,c in P.items()}

@cache
def jordan(lam,a,b,i):
    return {((0,a,r,u),(1,b,r,u+i)):1 for r,n in enumerate(lam) for u in range(n-i)}

def exact(V,rows):
    q=Quotient(1,0,0,(0,))
    q.col={s:i for i,s in enumerate(V)}
    q.nc=len(V)
    q.add(rows)
    return [q.nc,q.nr,q.rank,digest(q.pivs)]

def case(a,b,L,lam,d,sub=True):
    t=perf_counter()
    dims=ambient=ideals=0
    records=[]
    for A,B in product(weak_weights(a,d),weak_weights(b,d)):
        basis=defaultdict(list)
        for v in monos(L,A,B):basis[sum(x[2] for x in v)].append(v)
        rows=defaultdict(list)
        for i,r in minors(L,lam,A,B):rows[i].append(r)
        times0=mult(A)*mult(B)
        for k in sorted(basis):
            V=basis[k]
            E=exact(V,rows[k])
            F=None
            if sub:
                P=[times(jordan(lam,*u) for u in v) for v in V]
                M=sorted(set(s for h in P for s in h))
                F=exact(M,P)
                check(F[2]+E[2]==E[0],(a,b,L,lam,d,k,A,B,E,F))
                # Direct inclusion of each coefficient equation in the kernel
                z=dict(zip(V,P))
                for eq in rows[k]:
                    check(not total(scaled(z[u],x) for u,x in eq.items()))
            records.append((A,B,k,E,F))
            ambient+=times0*E[0]
            ideals+=times0*E[2]
            dims+=times0*(E[0]-E[2])
    check(ambient==comb(a*b*L+d-1,d))
    H=cauchy(a,b,lam,d)
    check(H==dims,(a,b,L,lam,d,H,dims))
    jordan.cache_clear()
    print(a,b,L,lam,d,ambient,ideals,dims,sub,round(perf_counter()-t,2),flush=True)
    return dict(shape=[a,b],length=L,jordan_type=list(lam),degree=d,
       monomials=ambient,ideal_rank=ideals,quotient=dims,cauchy_product=H,
       verified_jordan_image=sub,weight_blocks=len(records),rank_data_sha256=digest(records))

def run(quick=False):
    cases=[(2,4,3,(3,),4,True),(3,3,2,(2,),4,True),(3,3,3,(3,1),3,True),
           (3,4,2,(2,2),3,True),(2,3,4,(3,1),3,True),(3,3,3,(2,2,2,1),2,True)]
    if not quick:cases.extend([(3,3,3,(3,1),4,True),(4,4,3,(3,2,1),4,False),
        (3,4,3,(3,3),5,False),(3,4,3,(3,),5,False),(2,4,4,(4,),5,False),
        (4,4,3,(3,1,1),4,True)])
    out=[case(*args) for args in cases]
    return dict(field='Q',tests=out,negative_control=dict(shape=[3,3],length=2,rank_bound=1,
        jet='z I_3',order_of_2_minors=2,order_of_determinant=3,required_order=4))

if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'poles.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')

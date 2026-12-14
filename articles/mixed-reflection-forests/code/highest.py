"""Independent highest-vector elimination in a tensor product of columns.
The target grade is specified, but no jump parameter or multiplicity is used.
Full operators are formed and every auxiliary coefficient is checked.
"""
from collections import defaultdict,Counter
from fractions import Fraction as Q
from math import factorial
from check_gt import add,bracket,integral,inc,pivot_add,recover,residual,compress,rank,lift
from duality import dim,parts,spectra
from flagcheck import column_model

def highest(E,weights,index,gamma):
    n=len(gamma)
    units=[(i,j) for j,wt in enumerate(weights)
          for i in index.get(tuple(x+y for x,y in zip(wt,gamma)),())]
    if not units:return []
    piv={}
    for b in range(n-1):
        left=defaultdict(list);right=defaultdict(list)
        for (i,j),x in E[b,b+1].items():
            left[j].append((i,x))
            right[i].append((j,x))
        rows=defaultdict(dict)
        for k,(a,c) in enumerate(units):
            if k in piv and len(piv[k])==1:continue
            for u,t in left[a]:inc(rows[u,c],k,t)
            for v,t in right[c]:inc(rows[a,v],k,-t)
        for row in sorted(rows.values(),key=len):pivot_add(piv,row)
        if len(piv)==len(units):return []
    z=[{units[i]:c for i,c in q.items()} for q in recover(piv,len(units))]
    assert all(not bracket(M,E[b,b+1]) for M in z for b in range(n-1))
    return z

def project(E,n,T):
    # Total sl_2 extremal projector at weight zero.
    e=add((1,E[0,1]),(1,E[n-1,n-2]))
    f=add((1,E[1,0]),(1,E[n-2,n-1]))
    P=T;U=T
    k=0
    while True:
        U=bracket(e,U)
        if not U:break
        k+=1
        W=U
        for i in range(k):W=bracket(f,W)
        P=add((1,P),(Q((-1)**k,factorial(k)*factorial(k+1)),W))
    P=integral(P)
    assert P and not bracket(e,P) and not bracket(f,P)
    return P

def check(n,shape,degrees,trace=False):
    E,weights=column_model(n,shape)
    r=2;m=n-4
    lam=tuple(shape)+(0,)*(n-len(shape));w=lam[0]-lam[-1]
    h=sum(lam[:2])-sum(lam[-2:])
    order=list(range(n-2))+[n-1,n-2]
    # Convert the reversed pairing to the pairing in the full residual routine.
    std={(i,j):E[order[i],order[j]] for i in range(n) for j in range(n)}
    index=defaultdict(list)
    for i,wt in enumerate(weights):index[wt].append(i)
    sectors=[];roots=defaultdict(Counter);first=Counter()
    if trace: print('ambient dimension',len(weights),flush=True)
    for j in sorted(set(degrees)):
        for sub in parts(m*w,m,2*w):
            eta=tuple(x-w for x in sub)
            labels=[];U=[]
            for d in parts(j,2,w):
                if m and d[-1]<max(eta[0],-eta[-1]):continue
                gamma=d+eta+(-d[1],-d[0])
                for T in highest(E,weights,index,gamma):
                    M=project(E,n,T)
                    assert all(not bracket(M,E[i,k]) for i in range(n-r) for k in range(r,n) if i<r or k>=n-r)
                    U.append(M);labels.append(d)
            if U:
                if trace:print('grade',j,'middle',eta,'labels',labels,flush=True)
                A,B=compress([residual(std,n,r,T) for T in U])
                f,rs=spectra(A,B,j==h)
                d=dim(eta)
                for t,k in rs.items():roots[str(t)][j]+=d*int(k)
                first[j]+=d*len(U)
                sectors.append(dict(j=j,eta=eta,delta=labels,degree=d,copies=len(U),
                         free=f,roots={str(t):int(b) for t,b in rs.items()},A=A.tolist(),B=B.tolist()))
    return dict(N=n,r=r,shape=shape,dimension=len(weights),sectors=sectors,tested_degrees=list(degrees),
                first=dict(first),roots=dict(roots),method='complete positive-root kernel on exterior columns, all auxiliary rows')
if __name__=='__main__':
    from catalog import dump,canonical,DATA
    import time
    out={}
    for shape,n,j in [([3,3,2,1],5,[3,4]),([3,3,2,1,1],6,[3,4]),([3,3,3,2,1],6,[3,4])]:
        st=time.time()
        z=canonical(check(n,shape,j,True))
        print(shape,round(time.time()-st,2),z['first'],z['roots'],flush=True)
        out[str(n)+'_2_'+''.join(map(str,shape))]=z
    dump(DATA/'highest.json',out)

"""Local dual spaces for transverse slices. Directly use all coefficients
of S(x)S(-x), without the nodal description or a radical operation.
The test for stabilization is m^d / m^(d+1)=0 in the local ring.
"""
from coefficients import *
from pathlib import Path
from math import comb,lcm
from time import perf_counter
from fractions import Fraction
import sys

def nullspace(rows,n):
    piv={}
    for row in rows:
        while row:
            k=min(row)
            if k not in piv:
                piv[k]=primitive(row)
                break
            row=eliminate(row,piv[k],k)
    solutions=[{} if i in piv else {i:1} for i in range(n)]
    for k in sorted(piv,reverse=True):
        w=piv[k]
        v=total(scaled(solutions[x],a) for x,a in w.items() if x!=k)
        solutions[k]={j:(-x/w[k] if type(x)==Fraction else Fraction(-x,w[k])) for j,x in v.items()}
    C={i:{} for i in range(n) if i not in piv}
    for i,p in enumerate(solutions):
        for k,c in p.items():C[k][i]=c
    for k,c in C.items():
        d=lcm(*(x.denominator for x in c.values()))
        yield {i:int(x*d) for i,x in c.items()}

def step(A,n,F):
    # x_i D belongs to the preceding dual. Include every compatibility
    # equation, including zero components beyond its monomial support.
    b=len(A)
    coeffs=defaultdict(dict)
    for i in range(n):
        for j,p in enumerate(A):
            r=i*b+j
            for mon,x in p.items():
                y=tuple(sorted(mon+(i,)))
                coeffs[y].setdefault(i,{})[r]=x
    rows=[]
    lift={}
    for y,M in coeffs.items():
        first=M.get(y[0],{})
        for i in sorted(set(y[1:])-{y[0]}):
            rows.append(total([first,scaled(M.get(i,{}),-1)]))
        lift[y]=first
    for f in F:
        rows.append(total(scaled(lift[y],x) for y,x in f.items() if y in lift))
    check(all(() not in f for f in F))
    # Retain the old basis and extend it. Columns correspond to the
    # coordinates of x_i D. A new vector has no constant term.
    P={min(f,key=lambda y:(-len(y),y)):f for f in A}
    check(len(P)==b)
    inv=defaultdict(list)
    for y,t in lift.items():
        for a,c in t.items():inv[a].append((y,c))
    for z in nullspace(rows,b*n):
        f={}
        for a,x in z.items():
            for y,c in inv[a]:update(f,y,c*x)
        f=primitive(f)
        while f:
            k=min(f,key=lambda y:(-len(y),y))
            if k not in P:
                P[k]=f
                break
            f=eliminate(f,P[k],k)
    return list(P.values())

def slice_equations(l,j):
    L=2*l
    k=L-j
    # B=x^j, D=0, A=5 x^k, C=2 x^k+3 x^(k+1) up to order L.
    # Fix the high terms and vary the first k entries of the first
    # column and the first j entries of the second.
    a=0
    S={}
    for r,c in product(range(2),repeat=2):
        for i in range(L):
            if i<(j if c else k):
                p={(a,):1}
                a+=1
            else:
                v={(0,1,j):1,(0,0,k):5,(1,0,k):2,(1,0,k+1):3}.get((r,c,i),0)
                p={():v} if v else {}
            S[r,c,i]=p
    check(a==4*l)
    # The second column in degrees j,...,L-1 is triangular, with
    # leading coefficient (-1)^j for each of the unknown entries of
    # the first column. Solve exactly from the highest degree down.
    for r in range(2):
        for i in reversed(range(k)):
            R=total(scaled(times([S[r,z,i+j-u],S[z,1,u]]),(-1)**(u+j+1))
                    for z in range(2) for u in range(i+j+1)
                    if not (z==0 and u==j))
            S[r,0,i]=R
    F=[]
    for r,c in product(range(2),repeat=2):
        for u in range(L):
            f=total(scaled(times([S[r,z,u-i],S[z,c,i]]),(-1)**i)
                    for i in range(u+1) for z in range(2))
            if f:
                check(c!=1 or u<j)
                F.append(f)
    idx=sorted({x for f in F for mon in f for x in mon})
    check(len(idx)==2*j)
    return 2*j,[{tuple(idx.index(x) for x in mon):c for mon,c in f.items()} for f in F]

def node_equations(l,j):
    # F=2 u^p + (1/2) v^q + lower terms, norm=(u-v)^(2*l).
    p=j+1
    q=2*l-p
    h=2*l-1
    A={-q:{():1},p:{():4}}
    for i in range(-q+1,p):A[i]={(i+q-1,):1}
    F=[{} for i in range(2*l+1)]
    for i,f in A.items():
        for k,g in A.items():
            if i<k:continue
            a=(abs(i)+abs(k)-(i-k))//2
            F[i-k]=total([F[i-k],times([f,g,{(h,)*a:1}])])
    for i in range(l+1):
        update(F[2*l-2*i],(h,)*i,-4*(-1)**i*comb(2*l,i))
    check(not F[-1])
    return 2*l,F[:-1]

def local(l,j,fct):
    t=perf_counter()
    n,F=fct(l,j)
    A=[{():1}]
    hilb=[1]
    while hilb[-1]:
        z=step(A,n,F)
        hilb.append(len(z)-len(A))
        A=z
        check(len(hilb)<100)
    actual=len(A)
    expected=sum((j+1-i)*comb(2*l,i) for i in range(j+1))
    check(expected==actual,(fct,l,j,actual,expected))
    print(fct.__name__,l,j,actual,hilb,round(perf_counter()-t,3),flush=True)
    return dict(l=l,j=j,model=fct.__name__,variables=n,nonzero_equations=len(F),
                hilbert=hilb,length=actual,formula=expected,
                dual_sha256=digest([sorted(u.items()) for u in A]))

def run(quick=False):
    out=[]
    for l in range(1,5 if quick else 6):
        for j in range(min(l,3 if l<=4 else 2)):
            if quick and j==2 and l==4:continue
            for fct in [node_equations,slice_equations]:
                out.append(local(l,j,fct))
            check(out[-1]['hilbert']==out[-2]['hilbert'])
    return dict(field='Q',tests=out)

if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'lengths.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')

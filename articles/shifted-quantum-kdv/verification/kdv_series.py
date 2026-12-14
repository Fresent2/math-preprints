"""Formal quantum KdV spectra in shifted coordinates, hbar=1 and c=0.
Python 3.10+, standard library. A tuple (i,j,...) encodes Q_i Q_j ...
The empty tuple denotes 1. No numerical interpolation is used.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import factorial as fact, comb
from functools import lru_cache
from pathlib import Path
import argparse, json, time

@lru_cache(None)
def bernoulli(n):
    if not n: return F(1)
    if n > 1 and n%2: return F(0)
    return -sum(comb(n+1,k)*bernoulli(k) for k in range(n))/(n+1)

def stirling(n):
    rho=[F(1)]
    for i in range(1,n+1):
        rho.append(-sum(bernoulli(d+1)*rho[i-d]/(d+1)
                       for d in range(1,i+1,2))/i)
    return rho

def plus(p,q,mul=1):
    for a,x in q.items():
        p[a]+=x*mul

def trimmed(p):
    return {a:x for a,x in p.items() if x}

def product_add(out,p,q):
    for a,x in p.items():
        for b,y in q.items():
            out[tuple(sorted(a+b, reverse=True))]+=x*y

def coeffs(n,top=1,verbose=False):
    """Returns E[m][k][monomial] for k+m<=top+n and m<=n, and rho."""
    start=time.time()
    rho=stirling(n)
    E=[]
    # W^j at e^d, exponent of the integration variable is d+j-sum(monomial).
    W=[[{():F(1)}]] 
    for m in range(n+1):
        if m:
            w=defaultdict(F)
            w[()]=rho[m]/fact(m+1)
            for h in range(1,m+1):
                for b in range(h):
                    plus(w,E[m-h][b],(-1)**b*rho[h]/fact(h-1-b))
            W.append([{},trimmed(w)])
            for j in range(2,m+1):
                out=defaultdict(F)
                for h in range(1,m-j+2):
                    product_add(out,W[h][1],W[m-h][j-1])
                W[m].append(trimmed(out))
        row=[]
        for k in range(n+top-m+1):
            poly=defaultdict(F)
            for i in range(m+1):
                for j,S in enumerate(W[m-i]):
                    c=(-1)**j*rho[i]/(fact(j)*fact(k+i))
                    for a,x in S.items():
                        r=k+m-sum(a)
                        assert r+j>=k+i
                        if r < -2 or r==-1: continue
                        mon=tuple(sorted(a+(r+2,),reverse=True)) if r!=-2 else a
                        poly[mon]+=c*x*fact(r+j)
            poly=trimmed(poly)
            assert all(sum(a)==k+m+2 and min(a)>=2 for a in poly)
            if k==0: assert poly==({(2,):F(1)} if m==0 else {})
            row.append(poly)
        E.append(row)
        if verbose: print("order",m,"k=1 terms",len(row[1]),"a_m",row[1].get((m+3,),0),
                          "seconds",round(time.time()-start,2),flush=True)
    return E,rho

def primitives(n):
    """One-variable Lagrange inversion, independent of coeffs."""
    rho=stirling(n)
    x=[r/fact(i+1) for i,r in enumerate(rho)]
    a=[]; g=[F(0)]
    for i in range(n+1):
        v=[F(1)]
        for m in range(1,i+1):
            v.append(-sum((i*j+m)*x[j]*v[m-j] for j in range(1,m+1))/m)
        a.append(v[-1]*fact(i+1))
        if i:
            g.append(a[i]/(i+1)-sum(g[j]*a[i-j]*F(comb(i,j),i-j+1)
                                        for j in range(1,i)))
    return a,g

def save(E,n,top,path):
    out={str(m):{str(k):{' '.join(map(str,a)):str(c)
                          for a,c in sorted(row[k].items(),reverse=True)}
                  for k in range(top+1)} for m,row in enumerate(E)}
    Path(path).write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--order',type=int,default=12)
    cli.add_argument('--top',type=int,default=3)
    cli.add_argument('--out',default="spectra.json")
    cli.add_argument('--baseline',help="Optional path to Research I shifted_polynomials.json")
    args=cli.parse_args()
    assert args.top>=1
    E,rho=coeffs(args.order,args.top,True)
    a,g=primitives(args.order)
    for m in range(args.order+1):
        assert E[m][1].get((m+3,),0)==a[m]
        if m:
            h=-sum((-1)**b*rho[b+1]*E[m-b-1][b].get((m+1,),0) for b in range(m))
            assert h==g[m], (m,h,g[m])
    print("PASS Lagrange inversion and reciprocal derivative",args.order,flush=True)
    if args.baseline:
        total=0
        for m,tab in json.loads(Path(args.baseline).read_text(encoding='utf8')).items():
            if int(m)>args.order: continue
            prev={tuple(a):F(c) for a,c in zip(tab['basis'],tab['coefficients']) if F(c)}
            assert prev==E[int(m)][1],(m,prev,E[int(m)][1])
            total+=len(tab['basis'])
        print("PASS Research I comparison",total,'coefficients')
    save(E,args.order,args.top,args.out)



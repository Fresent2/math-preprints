"""Labelled tests for Collision ideals and powers of linear forms.
Compute entries by expanding subsets, determinants by subtraction.
Compare the raw power conditions, the minor span and the U-initial
span on every weighted piece. Only sparse integer elimination is used.
"""
from itertools import product,combinations,combinations_with_replacement
from pathlib import Path
from functools import cache
from math import comb
from time import perf_counter
import sys,json
from coefficients import update,eliminate,primitive,digest,check
from path_degrees import words,rank

def add(u,v):
    return tuple(i+j for i,j in zip(u,v))
def mult(f,g):
    out={}
    for u,x in f.items():
        for v,y in g.items():update(out,add(u,v),x*y)
    return out
def minus(f,g):
    r=f.copy()
    for u,x in g.items():update(r,u,-x)
    return r
@cache
def blocks(m,h,a):
    n=len(h)
    one={(0,)*(n+1):1}
    U={(0,)*n+(1,):1}
    B=[]
    for s in range(1,(m+1)//2+1):
        M=one
        active=[]
        for j,i in enumerate(h):
            if i>m-s:
                M=mult(M,minus({(0,)*j+(2,)+(0,)*(n-j):1},U))
            elif i>=s:active.append(j)
        if 2*s>m:
            B.append(((one,),(mult(M,U) if a else M,)))
            break
        b=max(0,min(2,a+2*s-m))
        E,O={},{}
        for mask in product((0,1),repeat=len(active)):
            t=b+len(mask)-sum(mask)
            v=[0]*n
            for j,y in zip(active,mask):v[j]=y
            update(O if t%2 else E,tuple(v)+(t//2,),1)
        A=mult(E,M);C=mult(O,M)
        D=minus(mult(A,A),mult(U,mult(C,C)))
        B.append(((one,),tuple(g for g in (A,C) if g),(D,)))
    return tuple(B)
def weight(f):
    u=next(iter(f))
    return sum(u)+u[-1]
def minors(m,h,a,p,D):
    S=blocks(m,h,a)
    def recur(j,b,f):
        if not b:
            yield f
            return
        if j==len(S) or b>m-2*j:return
        for k,L in enumerate(S[j]):
            if k>b:break
            for g in L:
                if weight(f)+weight(g)<=D:yield from recur(j+1,b-k,mult(f,g))
    return list(recur(0,p,{(0,)*(len(h)+1):1}))
@cache
def basis(n,d):
    return tuple(u+(b,) for b in range(d//2+1) for u in words(n,d-2*b))
def column(m,h,a,p,u):
    # Taylor coefficients in U-z_i^2, and then in z_i+z_j.
    z=u[:-1];k=u[-1];R=m-a
    out={}
    if k<p-R:return {('U',u):1}
    for i,t in enumerate(h):
        if z[i]+2*k<2*(p-R)+min(2*t,R):return {('one',u):1}
        for l in range(min(k+1,p+t-m)):
            out['div',i,l,z[:i]+z[i+1:],z[i]+2*k]=comb(k,l)
        for j in range(i+1,len(h)):
            c=p-max(0,m-t-h[j])
            w=2*(p-R)+min(2*t,R)+min(2*h[j],R)
            L=z[i]+z[j]+2*k
            rem=z[:i]+z[i+1:j]+z[j+1:]
            for b in range(min(z[j]+1,max(c,w-L))):
                q=comb(z[j],b)*(-1)**(z[j]-b)
                if L+b<w:out['origin',i,j,b,L,k,rem]=q
                for l in range(min(k+1,c-b)):
                    out['pair',i,j,b,L,l,rem]=q*comb(k,l)
    return out
def case(m,h,a,p,D):
    n=len(h);G=minors(m,h,a,p,D);rows=[]
    for d in range(D+1):
        V=basis(n,d)
        C={u:column(m,h,a,p,u) for u in V}
        null=len(V)-rank(C.values())
        A=[];B=[]
        for g in G:
            for t in basis(n,d-weight(g)):
                F={add(u,t):y for u,y in g.items()}
                l=min(v[-1] for v in F)
                A.append(F)
                B.append({v:y for v,y in F.items() if v[-1]==l})
                X={}
                for v,y in F.items():
                    for j,b in C[v].items():update(X,j,y*b)
                check(not X,(m,h,a,p,d,'equations'))
        check(null==rank(A)==rank(B),(m,h,a,p,d,'rank',null,rank(A),rank(B)))
        rows.append([len(V),len(A),null])
    return rows
def run(quick=False):
    data=[];t=perf_counter()
    cases=[(3,2,5),(4,2,5),(5,3,4)] if quick else [(m,2,9) for m in range(2,8)]+[(m,3,7) for m in range(2,7)]+[(4,4,6)]
    for m,n,D in cases:
        rows=[]
        for h in combinations_with_replacement(range(1,m),n):
            for a in range(m+1):
                for p in range(1,m+1):
                    rows.append([list(h),a,p,case(m,h,a,p,D)])
            blocks.cache_clear()
        data.append(dict(m=m,columns=n,weight=D,blocks=(D+1)*len(rows),sha=digest(rows),rows=rows))
        print(m,n,D,data[-1]['blocks'],round(perf_counter()-t,2),flush=True)
    return dict(field='Q',variables='labelled',row='heights,a,p,[[ambient,products,common_rank]] from weight zero',tests=data)
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'minors.json').write_text(json.dumps(A,separators=(',',':'))+'\n',encoding='utf8')


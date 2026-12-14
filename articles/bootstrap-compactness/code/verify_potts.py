"""S3 doublet exclusion, 3d. Exact arithmetic with no external dependencies."""
from fractions import Fraction as Q
from collections import defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path
import json
from verify_bernstein import S,R,check
from potts_basis import actions
from verify_quintic import onevar
FILE=Path(__file__).resolve().parents[1]/"certificates"/"potts_3d.json"
ZERO=S(Q(0))
HALF=Q(1,2)

@lru_cache(None)
def independent_values(N,E,j,a):
    """Ordinary rational series with the cross-ratio prefactor multiplied last.
    Angular summation and monomial ordering are independent of potts_basis.
    """
    order=[(n-i,i) for parity in (1,0) for n in range(parity,N+1,2)
           for i in range(n//2+1)]
    v=[ZERO for _ in order]
    for l in range(j+1):
        m=2*l-j
        w=Q(comb(2*l,l)*comb(2*j-2*l,j-l),4**j)
        left=onevar(Q(E+m,2),a,N)
        right=onevar(Q(E-m,2),a,N)
        for k,(i,r) in enumerate(order):
            v[k]+=w*left[i]*right[r]
    return v

def independent_identity(N,fun,polys):
    """Check the polynomials themselves on an unisolvent simplex."""
    q=sum(n//2+1 for n in range(1,N+1,2))
    def dot(x,y):return sum((a*b for a,b in zip(x,y)),ZERO)
    for E in range(N+1):
        for j in range(N+1-E):
            for a in range(N+1-j-E):
                v=independent_values(N,E,j,a)
                U=dot(v[:q],fun[:q]);V=dot(v[:q],fun[q:2*q]);H=dot(v[q:],fun[2*q:])
                for name,value in (('S',U+H),('V',U+V-2*H),('A',-V-H)):
                    got=sum((z*(E**i*j**l*a**k) for (i,l,k),z in polys[name].items()),ZERO)
                    check(value==got,f"polynomial mismatch {N,E,j,a,name}")
def group(poly,self_exchange):
    p=defaultdict(lambda:ZERO)
    # Multiply by 6 (D-1/2)(D+1), no division at the endpoint.
    for h,j,t in ((0,0,[-3,3,6]),(2,0,[0,R,R]),(2,2,[0,-4*R,8*R])):
        for (i,l,k),z in poly.items():
            if j==0 and l>0:continue
            for u in range(i+1):
                v=z*(comb(i,u)*h**(i-u)*j**l)
                if v==ZERO:continue
                for d,f in enumerate(t):
                    if f==0:continue
                    if self_exchange:p[0,0,k+u+d]+=v*f
                    else:p[u+d,0,k]+=v*f
    return p

def region(poly,E0,j0,tail):
    # E=E0+x (+y in a tail), j=j0 (+y in a tail).
    p=defaultdict(lambda:ZERO)
    for (i,l,k),z in poly.items():
        for u in range(i+1):
            for v in range(l+1 if tail else 1):
                w=z*(comb(i,u)*comb(l,v)*j0**(l-v))
                if w==ZERO:continue
                for d in range(i-u+1 if tail else 1):
                    p[u,v+d,k]+=w*(comb(i-u,d)*E0**(i-u-d))
    return p

@lru_cache(None)
def transform(n,lo,hi):
    # Matrix taking power coefficients to ordinary or Bernstein coefficients.
    def t(i,j):
        if hi is None:return comb(i,j)*lo**(i-j) if i>=j else Q(0)
        return sum(Q(comb(i,d)*comb(j,d),comb(n,d))*lo**(i-d)*(hi-lo)**d
                    for d in range(min(i,j)+1))
    return [[t(i,j) for i in range(n+1)] for j in range(n+1)]
def cast(raw,n,lo,hi):
    T=transform(n,lo,hi)
    out=defaultdict(lambda:ZERO)
    for (i,j,k),z in raw.items():
        if z==ZERO:continue
        check(0<=k<=n,"parameter degree")
        for u in range(n+1):
            if T[u][k]:out[i,j,u]+=z*T[u][k]
    return out
def per_sector(N,f,lo,hi,limit,gap):
    P=actions(N,f)
    independent_identity(N,f,P)
    stats={}
    def verify_piece(name,raw,nx,ne,edges=None):
        T=cast(raw,ne,lo,hi)
        bounds=[(key,z) for key,z in T.items() if z!=ZERO]
        check(all(i+j<=nx for (i,j,k),z in bounds),"ray degree")
        signs=count=0
        if edges is None:
            for key,z in bounds:check(z.sign()>=0,name+" coefficient "+str(key))
            check(all(T[0,0,u].sign()>0 for u in range(ne+1)),name+" strict constant")
            signs=len(bounds)
            count=(nx+1)*(nx+2)//2*(ne+1)
        else:
            check(all(j==0 for (i,j,k),z in bounds),"unexpected second ray")
            for left,right in zip(edges,edges[1:]):
                M=transform(nx,left,right)
                for E in range(nx+1):
                    row=[(i,M[E][i]) for i in range(nx+1) if M[E][i]]
                    for k in range(ne+1):
                        v=sum((T[i,0,k]*t for i,t in row),ZERO)
                        check(v.sign()>=0,name+" chart "+str((left,right,E,k)))
                        signs+=int(v.sign()>0)
                        count+=1
        stats[name]=[signs,count-signs]
    verify_piece("identity",{(i,j,k):v for (i,j,k),v in P['S'].items() if i+j==0},0,N)
    verify_piece("self",group(P['V'],True),0,N+2)
    sing=list(map(Q,"1/2 3/5 4/5 1 11/10 6/5 13/10 3/2 7/4 2 5/2 3 4 5 6 8 12 16 28 64".split()))+[None]
    rays=list(map(Q,"0 1/4 1/2 3/4 1 5/4 3/2 2 5/2 3 4 5 6 8 10 15 25 40 100".split()))+[None]
    verify_piece("S scalar",group(P['S'],False),N+2,N,sing)
    for sector in ['S','V','A']:
        for j in range(int(sector=='A'),limit+2,2):
            tail=j>=limit
            E0=(gap if sector=='V' else Q(9,2)) if j==0 else (j+Q(1) if sector=='A' or j==2 else j+HALF)
            verify_piece(sector+str(j)+("+" if tail else ""),region(P[sector],E0,j,tail),N,N,None if tail else rays)
    return stats
def verify(file=FILE,verbose=True):
    data=json.loads(Path(file).read_text(encoding="ascii"))
    check(data["d"]==3,"sector assumptions")
    start=HALF
    rows=[]
    for row in data["tests"]:
        lo=Q(row["lo"]);hi=Q(row["hi"]);N=row["degree"];limit=row["tail_even"]
        gap=Q(row["gap"])
        check(lo==start and hi>lo and limit%2==0 and limit>=4 and N>0 and 1<=gap<=3,"incomplete coverage")
        stats=per_sector(N,row["functional"],lo,hi,limit,gap)
        out={"range":[str(lo),str(hi)],"degree":N,"gap":str(gap),"positive":sum(z[0] for z in stats.values()),"zero":sum(z[1] for z in stats.values()),"by_chart_positive_zero":stats}
        if verbose: print(out,flush=True)
        rows.append(out)
        start=hi
    check(start>=Q(7,10),"insufficient certified interval")
    return rows
if __name__=='__main__': verify()


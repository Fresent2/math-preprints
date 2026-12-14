"""Exact finite-field checks of the Lacroix–Molines WZNW simple-spectrum conjecture.
Requires Python 3 and SymPy. Run: python wznw_simple_spectrum.py 7
This checks PBW quotients by f_0, not a numerical eigenspectrum.
Parameters k=47, ell=10, prime=1000003. No guarantee beyond the computed grades.
Reference: arXiv:2601.20960v2, eq. (4.17); scalar terms are omitted per grade.
"""
from functools import lru_cache
from collections import defaultdict,Counter
import sympy as S
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import GF
P=1000003; k=47; l=10
inv=lambda x: pow(x,-1,P)
# generator (absolute negative mode, type 0=e 1=h 2=f)
e,h,f=range(3); f0=(0,f)
wt=(1,0,-1)
def plus(d,w,c):
    d[w]=(d.get(w,0)+c)%P
    if not d[w]: del d[w]
def add(d,src,c=1):
    for w,v in src.items(): plus(d,w,c*v)
def bracket(a,b):
    n,t=a; m,u=b
    # actual mode is -n
    C=0; v=None; z=0
    if (t,u)==(h,e): z,v=2,e
    if (t,u)==(e,h): z,v=-2,e
    if (t,u)==(h,f): z,v=-2,f
    if (t,u)==(f,h): z,v=2,f
    if (t,u)==(e,f): z,v=1,h
    if (t,u)==(f,e): z,v=-1,h
    if n+m==0:
        if (t,u) in [(e,f),(f,e)]: C=-n*k
        if t==u==h: C=-2*n*k
    return z,(n+m,v),C
@lru_cache(None)
def J(a,w):
    n,t=a
    if n>0 or a==f0:
        if not w or a<=w[0]:return { (a,)+w:1 }
    if not w:
        return {():2*l%P} if a==(0,h) else {}
    b,*tail=w; tail=tuple(tail); d={}
    for v,c in J(a,tail).items():add(d,J(b,v),c)
    z,g,C=bracket(a,b)
    if z:add(d,J(g,tail),z)
    if C:plus(d,tail,C)
    return d

def applyJ(a,d):
    out={}
    for w,c in d.items():add(out,J(a,w),c)
    return out
@lru_cache(None)
def L(n,w): # n actual mode
    if not w:
        if n>=0:return {} if n else {():l*(l+1)*inv(k+2)%P}
        p=-n; d={}
        add(d,J((p,h),()),2*l)
        add(d,J((p,e),(f0,)),2)
        for a in range(1,p):
            for t,u,c in [(h,h,inv(2)),(e,f,1),(f,e,1)]:
                add(d,J((a,t),((p-a,u),)),c)
        return {w:c*inv(2*(k+2))%P for w,c in d.items() if c}
    b=w[0]; tail=w[1:]; d=applyJ(b,L(n,tail))
    if b[0]:add(d,J((b[0]-n,b[1]),tail),b[0])
    return d

def applyL(n,d):
    out={}
    for w,c in d.items():add(out,L(n,w),c)
    return out

def I(n,w):
    d={}
    for j in range(1,n+1):
        add(d,applyL(-j,L(j,w)),2)
        for a,b,c in [(h,h,inv(4)),(e,f,inv(2)),(f,e,inv(2))]:
            add(d,applyJ((j,a),J((-j,b),w)),c*j*j*4*inv(3*(k+2)))
    return {v:c for v,c in d.items() if not v or v[0]!=f0}
@lru_cache(None)
def basis(n,lo=(1,0)):
    if n==0:return ((),)
    out=[]
    for j in range(lo[0],n+1):
        for t in range(lo[1] if j==lo[0] else 0,3):
            a=(j,t)
            for w in basis(n-j,a):out.append((a,)+w)
    return tuple(out)

def check(N):
    for n in range(N+1):
        blocks=defaultdict(list)
        for w in basis(n): blocks[sum(wt[t] for j,t in w)].append(w)
        results=[]
        for r,bs in sorted(blocks.items()):
            d=len(bs); ids={w:i for i,w in enumerate(bs)}
            mat=[[0]*d for _ in bs]
            for j,w in enumerate(bs):
                for v,c in I(n,w).items():mat[ids[v]][j]=c
            dm=DomainMatrix.from_list(mat,GF(P)); coeff=dm.charpoly(); poly=S.Poly.from_list([int(c) for c in coeff],S.Symbol('x'),modulus=P)
            g=S.gcd(poly,poly.diff()); results.append((r,d,g.degree()))
            if g.degree()>0: print('REPEATED',n,r,d,g,flush=True)
        print('grade',n,'total',sum(v[1] for v in results),'max',max(v[1] for v in results),'blocks',results,flush=True)
        # avoid high memory
        J.cache_clear(); L.cache_clear()
if __name__=='__main__':
    import sys
    assert S.isprime(P)
    assert I(1,((1,e),)).get(((1,e),))==2*(k-2*l)*inv(3*(k+2))%P
    bs=[a for a in basis(2) if sum(wt[t] for j,t in a)==1]
    M=S.Matrix([[I(2,a).get(b,0) for a in bs] for b in bs])
    disc=4*(k+1)**2-8*k*l+l**4+4*l**3+8*l**2-8*l
    assert int(M.trace()**2-4*M.det())%P==16*disc*inv((k+2)**2)%P
    for n in range(1,5):
        expected=(2*n*l*(l+1)*inv(k+2)+(n**3-n)*3*k*inv(12*(k+2)))%P
        assert applyL(n,L(-n,()))=={():expected}
    for n in range(2,8):
        a=((1,e),)*(n-1)+((1,h),); b=((1,e),)*(n-2)+((2,e),)
        assert I(n,b).get(a)==4*(l+n)*inv(k+2)%P
    print('Low-level and extremal-block cross-checks passed.',flush=True)
    J.cache_clear(); L.cache_clear()
    check(int(sys.argv[1]) if len(sys.argv)>1 else 5)

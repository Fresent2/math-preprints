"""Independent exact oscillator check of the vacuum response.
Python 3.11+ with python-flint. No affine Bethe equations or matrix inversion.
Only integer additions and multiplications in the large spaces.
"""
from math import factorial
from collections import defaultdict,Counter
from time import perf_counter
from flint import fmpq as Q, fmpq_poly as Poly
X=Poly([0,1])

def polys(r):
    # x=H^2. Coefficients of Phi in the article, in the t variable.
    d=[Poly([1])]
    for i in range(1,r):
        d.append((X-r*r)*sum(d[j]*Q((-1)**(i-j),factorial(i-j)) for j in range(i))/(4*i*(r-i)))
    def c(j):
        return sum((d[a]*d[b]*Q((-1)**(j-a-b),factorial(j-a-b)) for a in range(j+1)
                    for b in range(j+1-a)),Poly())
    p=sum(d[j]*Q((-1)**j,factorial(r-j)) for j in range(r))
    assert p.degree()==r-1 and c(r-1)==(-1)**(r-1)*r*p
    return p,c(r-2)*Q((-1)**(r-1),r)

def sign(q):
    return int(q>0)-int(q<0)

def interlaces(a,b):
    """Signs of residues of b/a by a signed Euclidean chain.
    Return 1 or -1 when the poles are simple, real and residues of the same sign.
    """
    if b.degree()!=a.degree()-1:return 0
    sg=sign(a.leading_coefficient())*sign(b.leading_coefficient())
    a=a/a.leading_coefficient(); b=b/b.leading_coefficient()
    while b.degree():
        rem=-(a%b)
        if rem.degree()!=b.degree()-1 or rem.leading_coefficient()<=0:return 0
        a,b=b,rem/rem.leading_coefficient()
    return sg

def count(a,low,high):
    """Sturm count. Reject multiple roots and roots at endpoints."""
    assert a(low) and a(high)
    b=a.derivative()
    def variations(L):
        return sum(x!=y for x,y in zip(L,L[1:]))
    vals=[[],[]]
    while a:
        for i,x in enumerate([low,high]):
            if a(x):vals[i].append(sign(a(x)))
        if b.degree()<=0:
            assert b
            for l in vals:l.append(sign(b[0]))
            break
        a,b=b,-(a%b)
    return variations(vals[0])-variations(vals[1])

def positive_partitions(d,n,hi=None):
    if not n:
        if not d:yield ()
        return
    if hi is None:hi=d
    for i in range(min(d-n+1,hi),(d+n-1)//n-1,-1):
        for w in positive_partitions(d-i,n-1,i):
            yield w+(i,)

def all_words(d):
    for n in range(1,d//2+1):
        for a in range(n,d-n+1):
            for p in positive_partitions(d-a,n):
                for m in positive_partitions(a,n):
                    yield tuple(-i for i in reversed(m))+p

def gram(w):
    t=1
    for x,n in Counter(w).items():t*=abs(x)**n*factorial(n)
    return t

def ladders(words,r):
    # Lower T_s once. Recover the upper action by the Hall adjoint.
    edges=defaultdict(list)
    for i,w in enumerate(words):
        norm=gram(w)
        for j,a in enumerate(w):
            v=w[:j]+w[j+1:]
            for s in range(1,abs(a)):
                t=tuple(sorted(v+(a-s if a>0 else a+s,)))
                edges[(s,t)].append((i,abs(a),norm))
            if a<0:
                for k,b in enumerate(v):
                    if b>0:edges[(b-a,v[:k]+v[k+1:])].append((i,-a*b,norm))
    for (_,v),cols in edges.items():
        c=Counter()
        for i,x,norm in cols:c[i,norm]+=x
        t=gram(v)
        assert all(x*t%norm==0 for (i,norm),x in c.items())
        yield [(i,x,12*r*(x*t//norm)) for (i,norm),x in c.items()]

def oscillator(r,p,full=True):
    # q(z) equals a nonzero multiple of z^(2r-2)*p((3rz)^-2).
    q=[0 for _ in range(2*r+1)]
    for j,c in enumerate(p.numer().coeffs()):
        q[2*(r-1-j)]=int(c)*(3*r)**(2*(r-1-j))
    W=list(all_words(r)); layers=list(ladders(W,r))
    pair=[(i,-sum(w),gram(w)) for i,w in enumerate(W) if len(w)==2]
    assert len(pair)==r-1 and len(set(W))==len(W)
    slopes=[-2*sum(a*abs(a) for a in w) for w in W]
    diag=[3*r*(3*r**3-2*r*r-2*(sum(abs(a)**3 for a in w)-r)//3) for w in W]
    A=B=[0]*len(W)
    num=[0]*(2*r+1)
    for j in range(1,2*r+1):
        C=[s*b+t*a for s,b,t,a in zip(slopes,B,diag,A)]
        for layer in layers:
            u=sum(x*A[i] for i,x,y in layer)
            if u:
                for i,x,y in layer:C[i]-=y*u
        for i,w,norm in pair:
            C[i]+=3*q[j-1]+3*r*w*q[j-2]
            num[j-1]+=norm*C[i]
            num[j]+=norm*r*w*C[i]
        if j>=2*r-1:assert not any(C),(r,j)
        A,B=B,C
    assert not any(num[1::2]+num[2*r-1:])
    f=Poly([Q(num[2*(r-1-j)],r*int(p.denom())*(3*r)**(2*(r-1-j))) for j in range(r)])
    assert f.leading_coefficient()==p.leading_coefficient()*Q(r*r-1,2)
    return f,len(W),sum(map(len,layers))

def fmt(f):
    return ','.join(map(str,f.coeffs()))

def main(start,stop,path,only=False):
    T=perf_counter()
    with open(path,'w',encoding='utf-8') as file:
        print('r','dim','edges','nroots','K_residue_sign','F_residue_sign','P','K','F',sep='\t',file=file)
        for r in range(start,stop+1):
            t=perf_counter()
            p,k=polys(r)
            num=count(p,0,r*r)
            ki=interlaces(p,k)
            assert num==r-1 and p.gcd(k).degree()==0
            f=Poly();dim=edges=fi=0
            if not only:
                f,dim,edges=oscillator(r,p)
                fi=interlaces(p,f%p)
                assert f.gcd(p).degree()==0
            print(r,dim,edges,num,ki,fi,fmt(p),fmt(k),fmt(f),sep='\t',file=file,flush=True)
            print('r',r,'dim',dim,'edges',edges,'roots in (0,r^2)',num,'K sign',ki,'F sign',fi,
                  's',round(perf_counter()-t,3),flush=True)
    print('PASS. t =',round(perf_counter()-T,3),flush=True)
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],len(sys.argv)>4)


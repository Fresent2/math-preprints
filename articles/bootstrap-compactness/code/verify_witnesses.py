"""Independent integer interval proof for actual d=4 blocks, d_phi=3/2.

No dependency beyond Python >=3.10. Intervals are pairs (lo,hi)/T. The
witness files store just integers for the proposed centres and left inverses.
Neither their provenance nor the floating-point search is trusted. No assert
statements, so that -O is harmless. All reported powers of two are upper
or lower bounds in the indicated direction, not rounded decimal evidence.
"""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]/"certificates"
M=640     # first omitted hypergeometric index
BITS=512  # denominator for every block interval
P=320     # denominator for trial weights and preconditioner
T=1<<BITS
S=1<<P
SPECS={"open":(31,3), "pole":(31,3), "square":(21,0)}

def check(c,msg):
    if not c: raise ArithmeticError(msg)
def scale(l,u,p,d):
    if d<0:p,d=-p,-d
    if p<0:l,u=u,l
    return (l*p)//d,-((-u*p)//d)
def mul(x,y):
    z=[a*b for a in x for b in y]
    return min(z)//T, -((-max(z))//T)

@lru_cache(None)
def series(h,N,a=Q(3,2)):
    # Direct differentiated hypergeometric series, independent of the
    # ODE recurrence and the evaluation library used by the producer.
    check(-Q(1,2)<h<=40 and h!=0 and N+1<=32 and a in (Q(3,2),Q(15,2)),"series domain")
    p=h.numerator
    d=h.denominator
    A=[0]*(N+2);B=[0]*(N+2)
    lo=hi=T
    for n in range(M+1):
        # c_n = (h)_n^2/(2^n (2h)_n n!)
        L,U=lo,hi
        for k in range(N+2):
            # t_nk = c_n * binom(n+h+1-a,k)
            if n<M:
                A[k]+=L;B[k]+=U
            else:
                # n>=640: ratio in n is at most
                # (17/16)^2/(2*(1-1/640^2))*(633/601) < 3/4
                # for all displayed h and all k<=32. Allow either sign.
                tail=4*max(abs(L),abs(U))
                A[k]-=tail;B[k]+=tail
            if k<=N:
                L,U=scale(L,U,2*p+d*(2*n+2-int(2*a)-2*k),2*d*(k+1))
        if n<M:lo,hi=scale(lo,hi,(p+d*n)**2,2*d*(2*p+d*n)*(n+1))
    return list(zip(A,B))

def column(delta,ell,N,a=Q(3,2)):
    f=series((delta+ell)/2,N,a)
    g=series((delta-ell-2)/2,N,a)
    # [s^i t^j] of ( f(s)g(t)-f(t)g(s) ) / (s-t)
    # telescopes from the j=0 boundary.
    result=[]
    for n in range(1,N+1,2):
        l=u=0
        for j in range(1+n//2):
            i=n-j
            a,b=mul(f[i+1],g[j]);c,d=mul(f[j],g[i+1])
            l+=a-d;u+=b-c
            result.append((l,u))
    return result

def identity(N,a=Q(3,2)):
    p=[Q(1)]
    for k in range(1,N+1):p.append(p[-1]*(-a+1-k)/k)
    target=[-T*p[n-j]*p[j] for n in range(1,N+1,2) for j in range(1+n//2)]
    check(all(v.denominator==1 for v in target),"identity denominator")
    return list(map(int,target))

def central(delta,ell,N,a=Q(3,2)):
    f=series((delta+ell)/2,N,a)
    g=series((delta-ell-2)/2,N,a)
    l,u=mul(f[1],g[0]);r,s=mul(f[0],g[1])
    return (l-s,u-r)

def enclose_centre(atoms,N,a,weights,error,rows):
    lo=hi=Q(0)
    for index,((d,l),v) in enumerate(zip(atoms,weights)):
        l0,u0=central(d,l,N,a)
        check(l0>0,"central block positivity")
        e=error if index<rows else 0
        z=[x*y/T for x in (l0,u0) for y in (v-e,v+e)]
        lo+=min(z);hi+=max(z)
    return lo,hi

def decimal_interval(lo,hi,places=20):
    check(lo<=hi,"reversed interval")
    def fmt(t):
        return str(t//(10**places))+"."+str(t%(10**places)).zfill(places) if t>=0 else "-"+fmt(-t)
    return [fmt((lo*10**places).__floor__()),fmt((hi*10**places).__ceil__())]

def labels(kind,N,extra):
    shift=Q(1,1<<(2*N))
    out=[]
    for m in range((N+1)//2+extra):
        for ell in range(0,2*m+1,2):
            delta=Q(3+2*m)
            if kind=="open" and ell==2*m:delta+=shift
            if kind=="pole" and m==0:delta=1+shift
            check(ell%2==0 and (delta>1 if not ell else delta>=ell+2),"unitarity")
            if kind=="open":check(delta-ell>3,"strict twist")
            if kind=="pole":
                ok=(ell==0 and (1<delta<=Q(5,4) or delta>=5)) or (ell>=2 and delta-ell>=3)
                check(ok,"pole support")
            out.append((delta,ell))
    return out

def dot(x,y):return sum(a*b for a,b in zip(x,y))
def up(n,k):
    check(n>0,"nonpositive bound")
    return (n-1).bit_length()-k
def down(n,k):
    check(n>0,"no positive lower bound")
    return n.bit_length()-1-k

def verify(kind,certificate=None,verbose=True):
    N,extra=SPECS[kind]
    c=certificate if certificate is not None else json.loads((ROOT/("witness_"+kind+".json")).read_text(encoding="ascii"))
    check((c["kind"],c["N"],c["extra"],c["P"])==(kind,N,extra,P),"metadata")
    check(Q(17,16)**2/(2*(1-Q(1,640**2)))*Q(633,601)<Q(3,4),"tail ratio")
    y=identity(N);m=len(y)
    atoms=labels(kind,N,extra)
    X=c["centre"];B=c["left"]
    check(len(X)==len(atoms) and len(set(atoms))==len(X) and
          all(type(v)==int for v in X),"basis and weights")
    check(len(B)==m and all(len(r)==m and all(type(v)==int for v in r) for r in B),"preconditioner")
    mat=[column(D,l,N) for D,l in atoms]
    # Enclose all columns by (center +- radius)/T
    center=[[(l+u)//2 for l,u in col] for col in mat]
    radius=[[(u-l+1)//2 for l,u in col] for col in mat]
    R=[sum(r) for r in zip(*radius[:m])]
    res=[abs(rhs*S-dot(row,X))+dot(err,map(abs,X)) for rhs,row,err in
         zip(y,zip(*center),zip(*radius))]
    # Norms: residual res/(ST), inverse B/S, defect/(ST), correction/(S^2 T).
    defect=correction=0
    for i,row in enumerate(B):
        a=list(map(abs,row))
        err=dot(a,R)
        err+=sum(abs((S*T if i==j else 0)-dot(row,col)) for j,col in enumerate(center[:m]))
        defect=max(defect,err)
        correction=max(correction,dot(a,res))
    check(defect*2<S*T,"inverse test failed")
    # If A is the leading m x m matrix, then ||A^-1|| <=2 ||B/S||.
    # Exact weights for first m columns lie within 2*correction/(S^2 T).
    # Remaining variables are frozen at the displayed dyadic centres.
    lower=min(map(abs,X))*S*T-2*correction
    check(lower>0,"unresolved sign")
    neg=[i for i,v in enumerate(X) if v<0]
    check(len(neg)==(10 if kind=="square" else 0),"unexpected sign pattern")
    coeff_rad=max(max(r) for r in radius)
    result={"case":kind,"order":N,"rows":m,"atoms":len(X),
            "min_Delta":str(min(d for d,l in atoms)),"max_Delta":str(max(d for d,l in atoms)),
            "max_spin":max(l for d,l in atoms),
            "enclosure_bits":BITS,"witness_bits":P,"first_omitted":M,
            "negative_indices_zero_based":neg,
            "power2_upper":{"entry_radius":up(coeff_rad,BITS),
                "centre_residual":up(max(res),P+BITS),
                "inverse_defect":up(defect,P+BITS),
                "inverse_norm":up(2*max(sum(map(abs,r)) for r in B),P),
                "solution_error":up(2*correction,2*P+BITS)},
            "power2_lower_min_absolute_scaled_weight":down(lower,2*P+BITS)}
    if not neg:
        lo,hi=enclose_centre(atoms,N,Q(3,2),[Q(v,S) for v in X],Q(2*correction,S*S*T),m)
        result["central_mass_including_identity"]=decimal_interval(1+lo,1+hi,30)
    if verbose:print(json.dumps(result,sort_keys=True))
    return result
if __name__=="__main__":
    for kind in SPECS:verify(kind)
    print("EXACT integer enclosures and invertibility checks PASS")


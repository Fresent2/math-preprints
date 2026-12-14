"""Independent scalar normal forms on all diagonal lines for the trace
and determinant algebra. Checks spanning, independence, and a column of
the common annihilator. All arithmetic is integral or over Q."""
from coefficients import *
from rank_three import compositions
from pathlib import Path
import sys

@cache
def normal(W):
    # W is a sorted tuple of (line,index). Coefficient at x^(2i) rewrites s_i^2.
    for k,((a,i),v) in enumerate(zip(W,W[1:])):
        if (a,i)==v:
            t=W[:k]+W[k+2:]
            return total(scaled(normal(tuple(sorted(t+((a,j),(a,2*i-j))))),
                         2*(-1)**(i+j+1)) for j in range(i))
    return {W:1}

def prod(A,B):
    out={}
    for u,x in A.items():
        for v,y in B.items():
            for t,f in normal(tuple(sorted(u+v))).items():update(out,t,f*x*y)
    return out

def generators(m,n):
    G=[(1,0,0,{((j,0),):1 for j in range(m)})]
    for k in range((n-1)//2):
        B={}
        for j in range(m):
            for i in range(2*k+1):
                w=tuple(sorted(((j,2*k+1-i),(j,i))))
                update(B,w,(2*k+1-i)*(-1)**i)
        G.append((2*k+3,1,k,B))
    for k in range(n-m+1):
        G.append((m+k,2,k,{tuple(enumerate(a)):1 for a in compositions(m,k)}))
    return G

def admissible(m,v):
    a=sum(k==0 for k,i in v)
    f=Counter(i for k,i in v if k==1)
    h=[i for k,i in v if k==2]
    if a+f[0]>m or any(f[i]+f[i+1]>m for i in f):return 0
    if h and (min(h)<1+a+2*sum(f.values()) or
              any(j-i<=m for i,j in zip(h,h[1:]))):return 0
    return 2 if a+f[0]==m else 1

def rank(A):
    rows={}
    for X in A:
        T=X.copy()
        while T:
            j=min(T)
            if j not in rows:
                rows[j]=primitive(T);break
            T=eliminate(T,rows[j],j)
    return len(rows),digest(sorted(rows))

def diag(m,n):
    G=generators(m,n)
    H=[{():{():1}}]
    e=[1]+[0]*n
    for d in range(1,n+1):
        for i in range(n,d-1,-1):e[i]+=e[i-d]
    k={( (m-1,0), ):1}
    rows=[]
    for d in range(1,n+1):
        A={}
        for b,j,i,g in G:
            if b>d:continue
            for v,Y in H[d-b].items():
                w=tuple(sorted(v+((j,i),)))
                if w not in A:A[w]=prod(Y,g)
        B={w:X for w,X in A.items() if admissible(m,w)}
        U=[X for w,X in B.items() if admissible(m,w)==2]
        check(not any(prod(k,X) for X in U))
        rb=rank(B.values())
        ra=rank(A.values())
        rk=rank(prod(k,X) for X in B.values())
        check(len(B)==rb[0]==ra[0]==e[d],(d,m,rb[0],ra[0],len(B),e[d]))
        check(rk[0]+len(U)==len(B),(d,m,rk[0],len(U)))
        # Character of shifted kernel. Each original entry gains one mode.
        D=Counter()
        for v,X in B.items():
            D[len(next(iter(X)))]+=1
        H.append(B)
        z=sum(j+len(next(iter(X)))+m==d for j,Z in enumerate(H) for X in Z.values())
        check(z==len(U))
        rows.append(dict(mode=d,candidates=len(A),length=sorted(D.items()),
                         generators_rank=ra,basis_rank=rb,after_last_entry=rk,
                         saturated=z))
        normal.cache_clear()
    return dict(m=m,through=n,rows=rows)

def character(m,n):
    # Independent transfer recursion, including the boundary injections.
    E=[1]+[0]*n
    F=[1]+[0]*n
    X=[[1]+[0]*n for _ in range(m+1)]
    for d in range(1,n+1):
        for i in range(n,d-1,-1):E[i]+=E[i-d]
        for i in range(d,n+1):F[i]+=F[i-d]
        k=(m+1)*d*(d+1)//2
        Y=[]
        for j in range(m+1):
            y=([0]*min(k,n+1)+F)[:n+1]
            for i in range(m+1-j):
                t=(i+j)*d
                for h in range(t,n+1):y[h]+=X[i][h-t]
            Y.append(y)
        X=Y
    check(X[0]==E)
    return dict(m=m,through=n,transfer=digest(X[0]),last=E[-1])

def run(quick=False):
    A=[]
    for m in range(1,4 if quick else 7):
        A.append(diag(m,7 if quick else (16 if m<=2 else 13 if m<=4 else 12)))
        print('diagonal',m,A[-1]['through'],flush=True)
    return dict(field='Q',diagonal=A,transfer=[
          character(m,30 if quick else 160) for m in range(1,6 if quick else 14)])

if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'trace_det.json').write_text(
              json.dumps(A,indent=2,ensure_ascii=False)+'\n',encoding='utf8')


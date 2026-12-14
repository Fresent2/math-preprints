"""Check the one moving exterior power theorem by bidegree, including all
primitive types. Uses direct Q ranks on scalar relations, separately
checks the two-variable interpolation and polynomial transfer formulas."""
from trace_det import *
from currents import parts
from math import comb
from time import perf_counter

def folded(m,x):return min(x,m-x)

@cache
def primitive_slot(m,u,x,n):
    if not x:return {():1} if not n else {}
    def letters(s,i):
        if s<u:return {((s,i),):1,((m-1-s,i),):-1}
        return {((s,i),):1}
    return total(times(letters(s,i) for s,i in zip(tuple(range(u))+J,L))
                 for J in combinations(range(u,m-u),x-u) for L in compositions(x,n))

def scalar_basis(m,D):
    G=generators(m,D)
    B=[{():{():1}}]
    for i in range(1,D+1):
        A={}
        for b,j,h,g in G:
            if b>i:continue
            for w,Y in B[i-b].items():
                v=tuple(sorted(w+((j,h),)))
                if v not in A and admissible(m,v):A[v]=prod(Y,g)
        B.append(A)
    return B

def free(s,den,D):
    if s>D:return []
    t=[0]*(D+1)
    t[s]=1
    for v in den:
        for i in range(s+v,D+1):t[i]+=t[i-v]
    return [(i,j) for i,j in enumerate(t) if j]

def mode(m,k,u,D):
    z=defaultdict(int)
    for x in sorted(set((k,m-k))):
        for h in range(D//m+1):
            for a in range(m+1):
                x0=(m+1)*h*(h+1)//2+(h+1)*(x+a)+h+k-u
                for t in range(max(0,a+2*x-m) if x==k else a+1,D-x0+1):
                    l=min(a,x,(t+max(0,2*x-m-1))//2)
                    A=a+x-l
                    check(A<=m and l<=A)
                    for r in range((D-x0-t)//(2*h+3)+1):
                        d=a+x+2*r+m*h
                        for p in parts(r,m):
                            n=x0+t+sum((3+4*j+2*h)*v+2*max(0,v+A-m)+2*max(0,v+l-m)
                                       for j,v in enumerate(p))
                            for N,c in free(n,list(range(1,h+1))+
                                [2*i for b in Counter(p).values() for i in range(1,b+1)],D):
                                z[N,d]+=c
    return z

def one(m,D):
    B=scalar_basis(m,D)
    R=[]
    for u in range(m//2+1):
        rows=defaultdict(list)
        for k in range(u,m//2+1):
            formula=mode(m,k,u,D) if k else {}
            for N in range(D+1):
                P=defaultdict(list)
                for x in (sorted(set([k,m-k])) if k else [0]):
                    for n in range(N-x+1):
                        slot=primitive_slot(m,u,x,n)
                        if not slot:continue
                        for W in B[N-x-n].values():
                            d=x+len(next(iter(W)))
                            P[d].append(prod(W,slot))
                for d in range(N+1):
                    R0=rows[N,d]
                    if not P[d]:
                        check(not formula.get((N,d)))
                        continue
                    rk0=rank(R0)[0] if R0 else 0
                    R0.extend(P[d])
                    rk,sha=rank(R0)
                    if k:check(rk-rk0==formula.get((N,d),0),(m,k,u,N,d,rk-rk0,formula.get((N,d),0)))
                    R.append([k,u,N,d,len(P[d]),rk0,rk,sha])
                normal.cache_clear()
            if k:
                E=[1]+[0]*D
                for i in range(1,D+1):
                    for j in range(D,i-1,-1):E[j]+=E[j-i]
                s=1+int(2*k==m)
                for j in range(s,D+1):E[j]+=E[j-s]
                for N in range(D+1):
                    check(sum(c for (t,d),c in formula.items() if t==N)
                          ==(E[N-2*k+u] if N>=2*k-u else 0))
    primitive_slot.cache_clear()
    return dict(m=m,max_mode=D,columns='k,u,mode,length,products,before,after,pivot_hash',rows=R)

def interpolation(m,k,x,a,p):
    b=m-2*k
    D=a+2*p+x-k
    points=[]
    for n in range(m+1):
        for j in range(m+1-n):
            v=D-n-2*j
            if not 0<=v<=b:continue
            if v in (0,b) and (j>p or (j==p and n>a)):continue
            if (n,j)!=(a,p):points.append((n,j))
    points.append((a,p))
    # Form a row basis by total degree, without using the explicit separator.
    rows={}
    def red(A):
        while A:
            t=min(A)
            if t not in rows:break
            A=eliminate(A,rows[t],t)
        return A
    for c in range(D+1):
        for i in range(c+1):
            R=red({h:comb(n,i)*comb(j,c-i) for h,(n,j) in enumerate(points)
                  if n>=i and j>=c-i})
            if R:rows[min(R)]=R
        if not red({len(points)-1:1}):break
    s=D-c-p
    d0=max(0,a-b) if x==k else a+1
    bound=max(d0,2*(a+p+x-m)-max(0,2*x-m-1))
    check(s>=bound,(m,k,x,a,p,s,bound))
    return (x,a,p,c,s,bound)

def transfer(m,k):
    # Laurent polynomials in T,q using integer coefficient dictionaries.
    for j in range(m+1):
        out={}
        for x in set((k,m-k)):
            for a in range(m+1):
                for f in range(m+1-max(a,x)):
                    v=max(0,a+x+f-m)
                    if f+v!=j:continue
                    L=max(max(a+2*x-m,0) if x==k else a+1,2*v-max(0,2*x-m-1))
                    for t in range(1+int(2*k==m)):
                        update(out,(1+a+x+f-v,L-v-k-1+t),1)
        for b in range(m+1-j):
            update(out,(j+b,0),-1)
            for a in range(min(k,b,m-b)+1):
                update(out,(j+b,-a),1)
                update(out,(j+b+1,-a-1),-1)
        for a in range(min(k,j,m-j)+1):update(out,(m+1,-a),-1)
        check(not out,(m,k,j,out))
    return m+1

def run(quick=False):
    C=[]
    for m,d in ((2,13),(3,11),(4,10),(5,9),(6,9)):
        start=perf_counter()
        if quick and m>4:break
        C.append(one(m,6 if quick else d))
        print('one column',m,len(C[-1]['rows']),round(perf_counter()-start,2),flush=True)
    L=[]
    for m in range(2,6 if quick else 11):
        b=[interpolation(m,k,x,a,p) for k in range(1,m//2+1)
           for x in sorted(set((k,m-k))) for a in range(m+1) for p in range(m-a+1)]
        L.append((m,len(b),sum(s>v for *_,s,v in b),digest(b)))
    T=[(m,sum(transfer(m,k) for k in range(1,m//2+1))) for m in range(2,8 if quick else 24)]
    return dict(field='Q',diagonal=C,interpolation=L,transfer=T)
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        check('--quick' not in sys.argv)
        (Path(__file__).resolve().parents[1]/'data'/'one_column.json').write_text(
              json.dumps(A,indent=2,ensure_ascii=False)+'\n',encoding='utf8')


"""Check the orders, cyclic character and trace formulas directly in original equations."""
from coefficients import *
from math import factorial
from pathlib import Path

def parts(k,m):
    if k==0:yield ()
    for p in range(min(k,m),0,-1):
        for n in parts(k-p,p):yield (p,)+n

def weak_weights(r,b):
    for s in parts(b,b):
        if len(s)<=r:yield s+(0,)*(r-len(s))

def split(m,lam,a):
    return sorted([z for k in lam for z in (k//2,(k+1)//2)]+[1]*a+[0]*(m-2*len(lam)-a))

def gordon(nu,r,b):
    """Repeated-cluster orders and the Gordon filtration in E (3.3)."""
    result=0
    for pp in parts(r,len(nu)):
        base=sum(sum(nu[:x])+2*i*x for i,x in enumerate(pp))
        if base>b:continue
        tmp=[1]+[0]*(b-base)
        for ct in Counter(pp).values():
            for a in range(1,ct+1):
                for u in range(a,b-base+1):tmp[u]+=tmp[u-a]
        result+=tmp[-1]
    return result

def eta_power(m,p,b):
    def term(block):
        z=factorial(len(block))
        for n in Counter(block).values():z//=factorial(n)
        return scaled(times(eta(m,j) for j in block),z)
    return total(term(u) for u in weak_weights(p,b))

def test_case(m,lam,d,e,tri=False):
    k=len(lam)
    w=tuple(lam)+(0,)*(m-2*k)+tuple(-n for n in reversed(lam))
    x=Quotient(m,d,e,w,tri)
    h=corner(m,lam)
    tests=[]
    rels=[]
    for a in range(m-2*k+1):
        length=d-sum(lam)-a
        if length<0 or length%2:continue
        r=length//2
        if e<r or (e-r)%2:continue
        b=(e-r)//2
        nu=split(m,lam,a)
        base=times([h]+[theta(m)]*a)
        family=[times([base]+[eta(m,j) for j in ii]) for ii in weak_weights(r,b)]
        if not family:continue
        target=gordon(nu,r,b)
        tests.append((a,r,b,nu,len(family),target))
        if r:
            rel=times([base,eta_power(m,r,b)])
            van=(not x.reduce(rel))
            check(van==(r>m or b<sum(nu[:r])),(x.case,tests,van))
            rels.append((a,r,b,van))
    for a,r,b,nu,l,target in tests:
        base=times([h]+[theta(m)]*a)
        rank=x.add([times([base]+[eta(m,j) for j in ii]) for ii in weak_weights(r,b)])
        check(rank==target,(x.case,tests,rank,target))
    nums=x.summary()
    if not tests:return None
    nums['partition']=list(lam)
    nums['highest_spaces']=tests
    nums['power_vanishes']=rels
    return nums

def tri_hilbert(D):
    def scalar(n):
        a=[1]+[0]*D
        for i in range(1,D+1):
            for j in range(D,i-1,-1):a[j]+=a[j-i]
        return a
    def formula(n,j):
        f=scalar(j)
        t=[sum(f[i]*f[k-i] for i in range(k+1)) for k in range(D+1)]
        for v in range(1,n+1):
            for i in range(2*v,D+1):t[i]+=t[i-2*v]
        return t[j]
    out=[]
    for N in range(1,D+1):
        for n in range(N+1):
            dim=0
            rows=[]
            for d in range(max(1,n),N+1):
                x=Quotient(2,d,N-d,(n,-n),True)
                dim+=x.dim();rows.append((d,x.nc,x.rank))
            check(dim==formula(n,N-n),(rows,N,n,dim))
            out.append([N,n,dim,rows])
    return out

def run(quick=False):
    out=[]
    cases=set()
    for m,N in ((2,7 if quick else 9),(3,5 if quick else 6),(4,4 if quick else 5)):
        for k in range(N+1):
            for lam in parts(k,k):
                if len(lam)>m//2:continue
                for d in range(max(k,1),N+1):
                    for e in range(N-d+1):
                        if any(d>=k+a and not (d-k-a)%2 and e>=(d-k-a)//2 and
                         not (e-(d-k-a)//2)%2 and ((d-k-a)>0 or not e) for a in range(m-2*len(lam)+1)):
                            cases.add((m,lam,d,e,False))
    for n in range(1,(3 if quick else 6)+1):
        for r in (1,2):
            for s in (0,1):
                e=r+2*(n if r==2 else n//2)-2*s
                if e<r:continue
                cases.add((2,(n,),n+2*r,e,True))
                if n<=(1 if quick else 4):cases.add((2,(n,),n+2*r,e,False))
    for r in range(1,(3 if quick else 5)+1):
        for b in range(4 if r<=2 else 3):
            cases.add((2,(1,),1+2*r,r+2*b,True))
    if not quick:
        for c0 in ((4,(2,1),5,1),(4,(2,2),6,1),(4,(3,2),7,1),(4,(2,1),5,3),
                   (3,(2,),6,2),(3,(2,),5,3),(3,(),6,2),(3,(1,),6,2),
                   (2,(1,),5,6),(2,(2,),6,6)):
            cases.add(c0+(False,))
    for i,(m,lam,d,e,tri) in enumerate(sorted(cases)):
        row=test_case(m,lam,d,e,tri)
        if row:out.append(row)
        if i%25==0 or (row and row['columns']>1000):print('case',i,m,lam,d,e,tri,0 if not row else row['columns'],flush=True)
        if i%20==0:words.cache_clear()
    record=dict(test='polynomial action on highest vectors over Q',orders_and_ranks=out,
                triangular_hilbert=tri_hilbert(5 if quick else 9))
    print('highest',len(out),'trace_spaces',sum(len(x['highest_spaces']) for x in out),digest(record))
    return record

if __name__=='__main__':
    import sys
    r=run('--quick' in sys.argv)
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'currents.json').write_text(json.dumps(r,indent=1)+'\n',encoding='utf-8')

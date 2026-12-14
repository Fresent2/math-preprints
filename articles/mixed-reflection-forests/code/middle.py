"""The transverse one-box tests on the highest multiplicities in End W.
Uses lowest and highest vectors, without any other reflection-equation data.
All row labels passed to cuts() are zero based.
"""
from collections import defaultdict,Counter
from check_gt import gt,inc,integral,sparse_null,add,compose,bracket,rank
from bottom import rows_of,apply,vectors,restrict
from duality import dim,parts

def rotated(rho,i):
    a=rho[i]; b=rho[-1]
    return tuple(x-b for x in rho[i+1:])+tuple(a-x for x in rho[:i+1][::-1])

def character(rho,maps=False):
    n=len(rho);u=rho[0]-rho[-1]
    E,w=gt(n,rho)
    L=rows_of(E)
    groups=defaultdict(list)
    for j,z in enumerate(w):groups[z].append(j)
    lo,=groups[rho[::-1]]
    roots=[(j,j+1) for j in range(n-1)]
    total=0
    for v in parts(n*u,n,2*u):
        eta=tuple(x-u for x in v)
        x=tuple(a+b for a,b in zip(eta,rho[::-1]))
        if x not in groups:continue
        pts=vectors(L,groups[x],rho[::-1])
        if not pts:continue
        total+=dim(eta)*len(pts)
        if not maps:yield eta,len(pts)
        else:yield eta,[restrict(L,roots,lo,p,set(range(len(w)))) for p in pts],E,w
    assert total==dim(rho)**2

def project(E,rho,idx,v,dual=False):
    # On Q^* tensor W the negative cross Casimir has entries E_ab.
    # The formula below omits the scalar denominator of its spectral projector.
    m=len(rho)
    for j in range(m):
        if j==idx or (j<m-1 and rho[j]==rho[j+1]):continue
        z=rho[j]+m-j-1
        u={(a,k):-z*c for (a,k),c in v.items() if z}
        cols=defaultdict(dict)
        for (b,k),x in v.items():cols[b][k]=x
        for b,c in cols.items():
            for a in range(m):
                M=E[b,a] if dual else E[a,b]
                for (k,l),y in M.items():
                    if dual:k,l=l,k
                    if l in c:inc(u,(a,k),y*c[l])
        v=u
        if not v:break
    return v

def cuts(rho):
    # Projection to the i-th remove summand from the last, and the reverse.
    m=len(rho)
    out={i:Counter() for i in range(m-1) if rho[i]>rho[i+1]}
    other={i:Counter() for i in out}
    for eta,maps,E,w in character(rho,True):
        lo=w.index(rho[::-1]);hi=w.index(rho)
        for i in out:
            rows=defaultdict(dict)
            for l,T in enumerate(maps):
                v={(0,a):x for (a,b),x in T.items() if b==lo}
                u={(m-1,b):x for (a,b),x in T.items() if a==hi}
                for q,z in enumerate([project(E,rho,i,v),project(E,rho,i,u,True)]):
                    for j,x in z.items():rows[q,j][l]=x
            count=len(sparse_null(rows.values(),len(maps)))
            half=len(sparse_null([z for (a,b),z in rows.items() if a==0],len(maps)))
            if count:out[i][eta]=count
            if half:other[i][eta]=half
    for i,v in out.items():
        yield i,v,other[i]

def summary(rho):
    for i,v,half in cuts(rho):
        pred=rotated(rho,i)
        a=sum(dim(k)*z for k,z in v.items())
        b=sum(dim(k)*z for k,z in half.items())
        u=Counter(dict(character(pred)))
        yield dict(rho=rho,i=i+1,delta=pred,square=dim(pred)**2,actual=a,one_side=b,
                   extra={str(k):z for k,z in (v-u).items()},missing={str(k):z for k,z in (u-v).items()},
                   character={str(k):z for k,z in v.items()})
if __name__=='__main__':
    import sys,json
    print(json.dumps(list(summary(tuple(map(int,sys.argv[1:])))),indent=2))


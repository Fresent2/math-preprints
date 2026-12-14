"""From a single trace polynomial to all invariant solutions.
The test uses only GT matrices, integer arc labels and the leading projected
coefficients. It never solves for the first commutant or the mixed pencil.
"""
from collections import defaultdict,Counter
from fractions import Fraction as Q
from math import comb
from check_gt import gt,patterns,integral,add,bracket,compose,residual,rank,save,inc
from bottom import rows_of,apply
from sanity import eye
from sumrule import profile
from lattice import evaluate
from arcs import prepare

def trace(E,n,r,K,j):
    # j is the current degree in the chain. Auxiliary coefficient BA.
    J=add(*[(1,E[i,n-r+i]) for i in range(r)])
    out=[{} for _ in range(j+2)]
    factor=Q(1,2*(j+1))
    for b,W in enumerate(K):
        A=add(*[(factor,compose(compose(E[k,n-r+i],W),E[i,k])) for i in range(r) for k in range(n)])
        B=add((factor,compose(J,W)),(factor,compose(W,J)))
        out[b]=add((1,out[b]),(1,A))
        out[b+1]=add((1,out[b+1]),(1,B))
    return out

def leading(K,t):
    for a in range(len(K)):
        M=add(*[(comb(i,a)*t**(i-a),T) for i,T in enumerate(K) if i>=a])
        if M:return a,integral(M)
    raise ValueError('polynomial projection identically zero')

def restore(E,n,r,top,endpoint):
    # Rows are covectors. From the top dual, multiply rows by positive
    # transfers. The paired rows must agree for every linear dependency.
    transpose={(i,j):{(v,u):x for (u,v),x in E[i,j].items()}
               for i in range(n-r) for j in range(n-r,n)}
    step=rows_of(transpose)
    byrow=defaultdict(dict)
    for (i,j),x in endpoint.items():
        assert i in top
        byrow[i][j]=x
    piv={};todo=[({i:1},byrow[i]) for i in sorted(top)]
    while todo:
        a,b=todo.pop()
        while a:
            i=min(a)
            if i not in piv:break
            p,q=piv[i]
            c=a[i]
            a=add((1,a),(-c,p))
            b=add((1,b),(-c,q))
        if not a:
            assert not b
            continue
        i=min(a)
        c=Q(1,a[i])
        a=add((c,a));b=add((c,b))
        piv[i]=a,b
        for op in step.values():
            a0,b0=apply(op,a),apply(op,b)
            if a0:todo.append((a0,b0))
            else:assert not b0
    ans={}
    for i in sorted(piv,reverse=True):
        a,b=piv[i]
        for j,c in a.items():
            if j!=i:b=add((1,b),(-c,ans[j]))
        ans[i]=b
    W=integral({(i,j):x for i,v in ans.items() for j,x in v.items()})
    assert integral({k:x for k,x in W.items() if k[0] in top})==endpoint
    assert W and all(not bracket(E[s],W) for s in transpose)
    return W

def check(n,r,shape,verbose=False,entries=False):
    L,m,h,A,M,B=prepare(n,r,shape)
    E,w=gt(n,L)
    idx=defaultdict(set)
    for i,P in enumerate(patterns(L)):idx[P[n-r-1]].add(i)
    top=idx[L[:n-r]]
    pol=[eye(len(w))]
    data={}
    for lo,hi,k in profile(n,r,shape):
        for u in range(lo,hi+1):
            g=evaluate(n,r,shape,u,True)
            assert g['order']==k
            data[str(-Q(u,2))]=dict(v=str(-Q(u,2)),k=k,labels=g['labels'],orders=[],lines=[])
    for j in range(h+1):
        for v,rec in data.items():
            t=Q(v)
            want=rec['k']-max(len(a['ideal']) for a in rec['labels'] if a['j']>=j)
            val,_=leading(pol,t)
            assert val==want,(n,r,L,v,j,val,want)
            rec['orders'].append(val)
            for a in rec['labels']:
                if a['j']!=j:continue
                cols=idx[a['nu']]
                proj=[{p:x for p,x in W.items() if p[1] in cols} for W in pol]
                b,endpoint=leading(proj,t)
                assert b==rec['k']-len(a['ideal']),(v,a,b,rec['k'])
                T=restore(E,n,r,top,endpoint)
                lower=[E[i,p] for i in range(r) for p in range(r,n-r)]
                diagonal=[add((1,E[i,l]),(1,E[n-r+i,n-r+l])) for i in range(r) for l in range(r)]
                central=[E[i,l] for i in range(r,n-r) for l in range(r,n-r)]
                assert all(not bracket(Y,T) for Y in lower+diagonal+central)
                a0,a1=residual(E,n,r,T)
                assert not add((1,a0),(t,a1))
                z=dict(j=j,order=b,projected_rank=rank(endpoint),rank=rank(T),nu=a['nu'])
                if entries:z['matrix']=save(T)
                rec['lines'].append(z)
                if verbose:print(' ',v,z['j'],a['nu'],b,rank(T),flush=True)
        if j<h:pol=trace(E,n,r,pol,j)
    return dict(N=n,r=r,shape=shape,dimension=len(w),h=h,points=data)

def run(verbose=False):
    bank={}
    for n,r,shape in [(4,2,[2,2]),(5,2,[3,3,2,1]),(5,1,[2,1,1]),(4,2,[4,3,1]),(6,2,[2,2,2]),
                      (6,3,[3,3,2,1,1]),(6,2,[3,3,2,1,1])]:
        k=f'{n}_{r}_'+''.join(map(str,shape))
        if verbose:print(k,flush=True)
        bank[k]=check(n,r,shape,verbose,entries=(k=='5_2_3321'))
    return bank

if __name__=='__main__':
    import json,sys
    n,r,*shape=map(int,[x for x in sys.argv[1:] if x!='--matrices'])
    print(json.dumps(check(n,r,shape,entries='--matrices' in sys.argv),indent=2))

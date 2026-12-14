"""Independent column exterior model. Construct L_lambda as the cyclic
highest component in a tensor product, then use a SINGLE diagonal residual.
It shares the Cartan solver with check_gt.py but not the Lie matrices or
the pencil rows. The archive uses this path for m<=1.
"""
from collections import defaultdict,Counter
from fractions import Fraction as Q
from duality import one,put,ortho,trans,dim,matrix,spectra
from check_gt import first,compose,add,bracket

def column_model(n,shape):
    lam=tuple(shape)+(0,)*(n-len(shape))
    heights=trans(lam,lam[0])
    def root(u,i,j):
        out={}
        for state,c in u.items():
            for k,a in enumerate(state):
                step=one(a,i,j)
                if step:
                    put(out,state[:k]+(step[0],)+state[k+1:],c*step[1])
        return out
    layer={lam:[{tuple((1<<h)-1 for h in heights):1}]}
    weights=[];basis=[];positions=defaultdict(list)
    while layer:
        nxt=defaultdict(list)
        for wt,vecs in layer.items():
            for v,norm in ortho(vecs):
                positions[wt].append(len(basis))
                weights.append(wt)
                basis.append((v,norm))
                for i in range(n-1):
                    x=root(v,i+1,i)
                    if x:
                        w=list(wt);w[i]-=1;w[i+1]+=1
                        nxt[tuple(w)].append(x)
        layer=nxt
    assert len(basis)==dim(lam)
    E={}
    for i in range(n):
        for j in range(n):
            M={}
            for k,(v,_) in enumerate(basis):
                w=list(weights[k]);w[i]+=1;w[j]-=1
                x=root(v,i,j)
                for a in positions.get(tuple(w),()):
                    y,d=basis[a]
                    z=Q(sum(x.get(e,0)*c for e,c in y.items()),d)
                    if z:
                        M[a,k]=z
                        for e,c in y.items():put(x,e,-z*c)
                assert not x
            E[i,j]=M
    for i in range(n):
        for j in range(i):
            assert bracket(E[i,j],E[j,i])==add((1,E[i,i]),(-1,E[j,j]))
    return E,weights

def diag(E,n,r,T):
    a=0;b=n-r
    A=add(*[(s,compose(compose(E[k,i],T),E[i,k]))
            for s,i in [(1,b),(-1,a)] for k in range(n)])
    B=add(*[(s,Y) for s,i in [(1,b),(-1,a)] for Y in (compose(E[i,i],T),compose(T,E[i,i]))])
    from check_gt import integral
    both=integral({(c,)+k:t for c,u in enumerate((A,B)) for k,t in u.items()})
    return tuple({k[1:]:t for k,t in both.items() if k[0]==c} for c in range(2))

def compute(n,r,shape):
    assert n-2*r in (0,1)
    E,w=column_model(n,shape)
    bas,_=first(E,w,n,r)
    h=max(bas);gen=0;roots=defaultdict(Counter);sectors=[]
    for j,U in sorted(bas.items()):
        A,B=matrix([diag(E,n,r,T) for T in U])
        free,rs=spectra(A,B,j==h)
        gen+=free
        for t,d in rs.items():roots[str(t)][j]+=int(d)
        sectors.append(dict(j=j,eta=(0,)*(n-2*r),copies=len(U),degree=1,free=free,
                            roots={str(t):int(d) for t,d in rs.items()},A=A.tolist(),B=B.tolist()))
    assert gen==1
    return dict(N=n,r=r,shape=shape,dimension=len(w),first=[len(bas.get(j,[])) for j in range(h+1)],
                roots=dict(roots),generic_dimension=gen,sectors=sectors,
                method='exterior columns, orthogonal cyclic basis, one diagonal equation')

if __name__=='__main__':
    from catalog import canonical,load,dump,DATA
    models=load(DATA/'gt.json')
    flags={}
    for k in ['5_2_31','5_2_32']:
        g=models[k]
        f=canonical(compute(g['N'],g['r'],g['shape']))
        for key in ('dimension','first','roots','generic_dimension'):assert f[key]==g[key]
        print(k,f['first'],f['roots'])
        flags[k]=f
    dump(DATA/'flags.json',flags)

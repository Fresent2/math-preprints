"""Full degree-j exterior check, rank-one seed. No arc, GT or strip input."""
from collections import defaultdict, Counter
from highest import highest, column_model, parts, dim, residual, compress, spectra
from catalog import DATA,dump

def critical(n=6,shape=(3,2,2,1),j=2,trace=False):
    E,w=column_model(n,shape)
    m=n-2
    index=defaultdict(list)
    for i,a in enumerate(w):index[a].append(i)
    out=[];first=0;tot=Counter()
    if trace:print('column basis',len(w),flush=True)
    for sub in parts(m*j,m,2*j):
        eta=tuple(x-j for x in sub)
        basis=highest(E,w,index,(j,)+eta+(-j,))
        if not basis:continue
        if trace:print('weight',eta,'copies',len(basis),flush=True)
        A,B=compress([residual(E,n,1,T) for T in basis])
        f,rs=spectra(A,B,False)
        degree=dim(eta)
        first+=len(basis)*degree
        for t,k in rs.items():tot[str(t)]+=int(k)*degree
        out.append(dict(eta=eta,copies=len(basis),degree=degree,roots={str(t):int(k) for t,k in rs.items()},
                        A=A.tolist(),B=B.tolist()))
    return dict(N=n,r=1,shape=shape,dimension=len(w),j=j,first=first,sectors=out,roots=dict(tot),
                method="column tensor highest vectors, all auxiliary coefficients")
if __name__=='__main__':
    a=critical(trace=True)
    print(a['first'],a['roots'])
    dump(DATA/'critical.json',a)

"""Uniform primal certificate for an entire five-dimensional closed box."""
import json
import time
from pathlib import Path
from fractions import Fraction as F
from flint import arb, arb_mat, ctx
from true_jets import exact, require
from param_jets import Jets, DEG, Z5, indices, shifted, unit, plus


def load_rays(path):
    raw=json.loads(Path(path).read_text(encoding='utf8'))
    rays=[]
    seen=set()
    for row in raw:
        sector,dim,j,s,w,*p=row
        require(sector in ('e','o') and type(j)==int and 0<=j<=60 and len(p)==5,'ray format')
        require(all(type(x)==str for x in [dim,s,w]+p),'only rational strings')
        D,r,x=F(dim),F(s),F(w)
        require(D>=3 if j==0 else
                D>j+1 if sector=='o' else
                (j%2==0 and D >= (F(19,4) if j==2 else j+1)),'gap or spin')
        require(sector=='e' or r==0,'odd direction')
        key=(sector,D,j,r)
        require(key not in seen,'duplicated direction')
        seen.add(key)
        v=list(map(F,p))
        require(x>0 and sum(map(abs,v))<1,'nonpositive affine profile')
        rays.append((sector,D,j,r,x,v))
    return rays


def family(rays,N,H,progress=None):
    jets=Jets(N,H,max(t[2] for t in rays))
    rhs,rem=jets.marked_rhs(progress)
    columns={shifted(k):[] for k in indices()}
    errors=[]
    profiles=[]
    even={}
    zeros=[arb(0)]*(jets.m*5)
    for i,(sector,dim,j,s,w,v) in enumerate(rays):
        if sector=='e':
            if (dim,j) not in even:
                even[dim,j]=jets.even_parts(exact(dim),j)
            D,e=jets.even_ray(even[dim,j],exact(s))
        else:
            D,e=jets.odd_ray(exact(dim),j)
        x=exact(w)
        for key in columns:
            columns[key].append([x*y for y in D.get(key,zeros)])
        errors.append([x*y for y in e])
        profiles.append([arb(1)]+list(map(exact,v)))
        if progress and (i+1)%25==0:
            progress('ray',i+1)
    for key,rows in columns.items():
        columns[key]=arb_mat(rows).transpose()
    return columns,arb_mat(errors).transpose(),rhs,rem,arb_mat(profiles)


def abs_root(x):
    # The exact value is a sum of squared norms. This upper bound also
    # works in the presence of cancellation of interval midpoints.
    return x.abs_upper().sqrt().upper()


def verify(M,E,b,e,V):
    Q=M[Z5]
    m=Q.nrows()
    G=Q*Q.transpose()
    B=G.inv()
    rows=V.tolist()
    vmax=[sum((v.abs_upper() for v in row[1:]),arb(0)) for row in rows]
    margin=1-max(x.upper() for x in vmax)
    require(margin>0,'affine positivity')
    eta=[arb(0) for _ in range(DEG+2)]
    theta=[arb(0) for _ in range(DEG+1)]
    res=dict(b)
    for key,A in M.items():
        y=(A*V).transpose().tolist()
        for j,r in enumerate(y):
            dst=key if j==0 else plus(key,unit(j-1))
            old=res.get(dst,[arb(0)]*m)
            res[dst]=[p-q for p,q in zip(old,r)]
        if key!=Z5:
            theta[sum(key)]+=abs_root((B*(A*A.transpose())).trace())
    R=arb_mat(list(res.values()))
    vals=R*B*R.transpose()
    for j,key in enumerate(res):
        eta[sum(key)]+=abs_root(vals[j,j])
    # For the two remainders use the norms of the individual row vectors
    # after left multiplication by a square root of the inverse Gram matrix.
    et,tt=arb(0),arb(0)
    for i,row in enumerate(E.tolist()):
        scale=abs_root(B[i,i])
        et+=scale*(e[i]+sum((x*(1+y) for x,y in zip(row,vmax)),arb(0)))
        tt+=scale*abs_root(sum((x*x for x in row),arb(0)))
    th=sum(theta,tt).upper()
    er=sum(eta,et).upper()
    stats=dict(margin=margin.lower(),defect=th,residual=er,
               defect_remainder=tt.upper(),residual_remainder=et.upper())
    stats.update({'defect_'+str(i):x.upper() for i,x in enumerate(theta) if i})
    stats.update({'residual_'+str(i):x.upper() for i,x in enumerate(eta)})
    if th<1:
        stats['correction']=(er/(1-th)).upper()
    return stats


def check(stats):
    require(stats['defect']<1,'Neumann expansion failed')
    require(stats['correction']<stats['margin'],'positivity failed')


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('path',nargs='?',default=Path(__file__).resolve().parents[1]/'certificates'/'box15.json')
    p.add_argument('--bits',type=int,default=256)
    p.add_argument('--levels',type=int,default=216)
    p.add_argument('--order',type=int,default=15)
    args=p.parse_args()
    require(args.order>=1 and args.order%2==1,'odd order')
    ctx.cap=DEG+1
    ctx.prec=args.bits
    start=time.monotonic()
    def progress(tag,n):
        print(tag,n,'seconds',round(time.monotonic()-start,2),flush=True)
    rays=load_rays(args.path)
    progress('profiles',len(rays))
    data=family(rays,args.order,args.levels,progress)
    progress('jet generation complete',len(rays))
    stats=verify(*data)
    for k,v in stats.items():
        print(k,v.str(16))
    check(stats)
    progress('verified order',args.order)


if __name__=='__main__':
    main()


"""Uniform spectral formula for a square-zero seed in Schur modules.
All variables are integral, except the displayed v=-u/2.
Enumeration and the colour test need no representation matrices. Only a
proper middle summand needs weight multiplicities and two sets of columns
in L_rho(Q). The optional --support stops before this last step.
"""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import factorial
from matching import channels
from colour_cut import colour_pass
from duality import dim
from check_gt import patterns,gt,integral,add,sparse_null
from bottom import rows_of,apply
from middle import character

def interlace(x):
    return product(*(range(b,a+1) for a,b in zip(x,x[1:])))

def layer_cost(alpha,x,u):
    h=len(x)
    lo=alpha[h] if len(alpha)>h else 0
    hi=alpha[h-1]
    return sum(lo<u+i+1-z<=hi for i,z in enumerate(x))

@lru_cache(None)
def minimum(alpha,gamma,u):
    a=layer_cost(alpha,gamma,u)
    if len(gamma)==1:return a
    return a+min(minimum(alpha,x,u) for x in interlace(gamma))

def pattern_minima(alpha,gamma,u,b,k):
    r=len(alpha)
    assert k>0
    assert b==r-1 or gamma[b]-k>=gamma[b+1]
    val=minimum(alpha,gamma,u)
    if b==r-1:return val,val
    test=layer_cost(alpha,gamma,u)+min(minimum(alpha,x,u)
                    for x in interlace(gamma) if x[b]<=gamma[b]-k)
    if r==2:
        assert (test>val)==(alpha[0]-alpha[1]>gamma[0]-gamma[1]-k)
    return val,test

def swap_end(L,n,v):
    # e_1 and e_n are interchanged up to sign by the elementary Weyl action.
    for p,q,c in [(0,n-1,1),(n-1,0,-1),(0,n-1,1)]:
        z=v;j=1
        while z:
            z=apply(L[p,q],z)
            v=add((1,v),(Q(c**j,factorial(j)),z))
            j+=1
    return v

@lru_cache(None)
def transverse(rho,i,k):
    """Return the full GL_m-character with its multiplicities."""
    assert k>0 and i<len(rho)-1 and rho[i]-k>=rho[i+1]
    bad={b for b,p in enumerate(patterns(rho)) if p[-2][i]<=rho[i]-k}
    out={}
    L=None
    for eta,maps,E,w in character(rho,True):
        if L is None:
            L=rows_of(E);lo=w.index(rho[::-1]);hi=w.index(rho)
        rows=defaultdict(dict)
        for l,T in enumerate(maps):
            z=swap_end(L,len(rho),{a:x for (a,b),x in T.items() if b==lo})
            for j,x in z.items():
                if j in bad:rows[0,j][l]=x
            for (a,b),x in T.items():
                if a==hi and b in bad:rows[1,b][l]=x
        c=len(sparse_null(rows.values(),len(maps)))
        if c:out[eta]=c
    assert out.get((0,)*len(rho))==1
    return out

def paired_row(shape,last_content):
    i,= [i for i,v in enumerate(shape) if v-i-1==last_content]
    return i

def inspect(n,r,L,z,support=False):
    m=n-2*r
    a=L[:r];mu=L[r:n-r];beta=L[n-r:]
    nu=z['nu'];rho=z['rho'];omega=z['omega'];gam=z['gamma']
    u=-2*Q(z['v']);assert u.denominator==1;u=int(u)
    assert z['kappa']==rho
    info=dict(v=z['v'],j=z['j'],nu=nu,gamma=gam,rho=rho,unrestricted=dim(rho)**2)
    if nu[0]>a[-1]:
        k=a[-1]-L[r]+1
        b=paired_row(gam,u-L[r])
        w,y=colour_pass(a,gam,u,b,k)
        if r==2:assert (y>w)==(b==0 and a[0]-a[1]>gam[0]-gam[1]-k)
        info['colour_cut']=dict(row=b+1,length=k,minimum=w,restricted=y)
        if w==y:
            info.update(survives=False,dimension=0)
            return info
    info['survives']=True
    if m and gam[0]>rho[-1]:
        assert omega[0]==beta[0] and rho[-1]==mu[-1]
        k=mu[-1]-beta[0]+1
        i=paired_row(rho,u-beta[0])
        assert i<m-1 and rho[i]-k>=rho[i+1]
        info['middle_cut']=dict(row=i+1,length=k)
        if not support:
            types=transverse(rho,i,k)
            info['dimension']=sum(dim(eta)*a for eta,a in types.items())
            info['types']=[dict(weight=x,copies=c) for x,c in types.items()]
    elif not support:info['dimension']=info['unrestricted']
    return info

def solve(n,r,lam,support=False):
    L=tuple(lam)+(0,)*(n-len(lam))
    assert 0<=2*r<=n and n==len(L) and L[-1]>=0 and all(a>=b for a,b in zip(L,L[1:]))
    h=sum(L[:r])-sum(L[n-r:]);q=dim(L[r:n-r])
    result=dict(N=n,r=r,shape=tuple(lam),h=h,generic_dimension=q*q,
                convention='u=-2v; displayed keys are v',support_only=support)
    records=[];R=defaultdict(Counter)
    if r:
        for z in channels(n,r,lam):
            a=inspect(n,r,L,z,support)
            records.append(a)
            if a['survives']:R[a['v']][a['j']]+=1 if support else a['dimension']
    result['records']=records
    result['labels_surviving' if support else 'roots']={t:dict(R[t]) for t in sorted(R,key=Q)}
    if not support:result['delta']={t:sum(R[t].values()) for t in sorted(R,key=Q)}
    return result

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('N',type=int)
    p.add_argument('r',type=int)
    p.add_argument('partition',nargs='*',type=int)
    p.add_argument('--support',action='store_true',help='report scalar label counts without middle ranks')
    args=p.parse_args()
    print(json.dumps(solve(args.N,args.r,args.partition,args.support),indent=2))


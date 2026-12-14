"""Arc formula. No enumeration of diagrams or tableaux.
Coordinates are integers. The spectral integer is u=-2v.
A pair of equal positions cancels before ordinary parenthesis matching.
All integer spans returned by intervals() are closed and inclusive.
"""
from bisect import bisect_left,bisect_right
from fractions import Fraction as Q
from collections import Counter,defaultdict
from itertools import chain

def positions(shape,offset=0):
    return tuple(z-i-1+offset for i,z in enumerate(shape))

def recover(values,offset=0):
    return tuple(z+i+1-offset for i,z in enumerate(sorted(values,reverse=True)))

def flip(values,centre):
    return tuple(centre-x for x in values)

def match(left,right):
    X=set(left);Y=set(right)
    stack=[];arcs=[];p=0
    for z in sorted(X^Y):
        if z in X:stack.append(z)
        elif stack:arcs.append((stack.pop(),z))
        else:p+=1
    return arcs,p

def ideals(arcs):
    # 'match' orders children before their parents.
    # Enumerate down-sets by selecting a bit for each closing bracket.
    masks=[sum(1<<j for j,(c,d) in enumerate(arcs) if a<c<d<b) for a,b in arcs]
    for mask in range(1<<len(arcs)):
        if all(not mask>>i&1 or mask&q==q for i,q in enumerate(masks)):
            yield [(a,b) for i,(a,b) in enumerate(arcs) if mask>>i&1]

def move(left,right,cups):
    a={x for x,y in cups};b={y for x,y in cups}
    assert a<=set(left) and b<=set(right)
    l=(set(left)-a)|b
    t=(set(right)-b)|a
    assert len(l)==len(left) and len(t)==len(right)
    return l,t

def prepare(n,r,shape):
    L=tuple(shape)+(0,)*(n-len(shape))
    assert len(L)==n and 0<=2*r<=n and n>=1 and L[-1]>=0 and all(x>=y for x,y in zip(L,L[1:]))
    m=n-2*r
    A=positions(L[:r],r)
    M=positions(L[r:n-r])
    B=positions(L[n-r:],-m)
    h=sum(L[:r])-sum(L[n-r:])
    return L,m,h,A,M,B

def diagnostics(n,r,shape,u):
    L,m,h,A,M,B=prepare(n,r,shape)
    c=u-1-m;Y=flip(B,c)
    _,p=match(A,Y)
    middle,q=match(M,Y[:p])
    base,_=match(B[:q],Y[:q])
    return dict(p=p,q=q,middle_arcs=middle,base_arcs=base,jump=bool(middle or base))

def intervals(n,r,shape):
    L,m,h,A,M,B=prepare(n,r,shape)
    if not r or not h:return []
    lo,hi=2*L[-1]-n+2,L[0]+L[-r]-1
    breaks={lo,hi+1}
    for x in A+M+B:
        for b in B:
            u=1+m+x+b
            if lo<=u<=hi:breaks.update([u,u+1])
    parts=sorted(breaks)
    out=[]
    for x,y in zip(parts,parts[1:]):
        if diagnostics(n,r,L,x)['jump']:
            if out and out[-1][1]+1==x:out[-1][1]=y-1
            else:out.append([x,y-1])
    return out

def labels(n,r,shape,u,include_top=False):
    L,m,h,A,M,B=prepare(n,r,shape)
    c=u-1-m;Y=flip(B,c)
    _,p=match(A,Y)
    _,q=match(M,Y[:p])
    pairs,_=match(B[:q],Y[:q])
    found=set()
    for low in ideals(pairs):
        if set(low)!={(c-z,c-x) for x,z in low}:continue
        W,YW=move(B,Y,low)
        assert YW==set(flip(W,c))
        Z=max(W) if W else None
        t=bisect_right(Y,Z) if W else 0
        assert t<=q
        right=Y[t:p]
        routed,_=match(M,right)
        for high in ideals(routed):
            if not (low or high or include_top):continue
            R,YG=move(M,YW,high)
            if W and R and max(W)>=min(R):continue
            om=recover(W,-m);rho=recover(R);gamma=recover(flip(YG,c),-m)
            nu=rho+om
            d=sum(b-a for a,b in low+high);e=sum(b-a for a,b in high)
            assert 0<=d<=h and sum(nu)-sum(L[r:])==d and sum(gamma)-sum(L[n-r:])==d
            assert gamma[p:]==L[n-r+p:] and nu not in found
            found.add(nu)
            yield dict(v=str(-Q(u,2)),j=h-d,d=d,e=e,nu=nu,gamma=gamma,rho=rho,omega=om,kappa=rho,
                       cap=p,inner_cap=q,low=low,high=high)
    assert len(found)<=2**p
    assert bool(len(found)-int(include_top))==diagnostics(n,r,L,u)['jump']

def formula(n,r,shape,u,details=False):
    from cup_weights import dimension,transverse_dimension,dimension_cut
    L,m,h,A,M,B=prepare(n,r,shape)
    out=diagnostics(n,r,L,u)
    out.update(u=u,v=str(-Q(u,2)),h=h,generic_dimension=dimension(L[r:n-r])**2)
    rows=[];grades=Counter()
    for x in labels(n,r,L,u):
        rho=x['rho'];gamma=x['gamma']
        rec={k:x[k] for k in ('low','high','j','d','e','rho','omega','nu','gamma')}
        rec['unrestricted']=dimension(rho)**2
        if m and gamma[0]>rho[-1]:
            assert rho[-1]==L[n-r-1] and x['omega'][0]==L[n-r]
            l=L[n-r-1]-L[n-r]+1
            i,=(j for j,z in enumerate(rho) if z-j-1==u-L[n-r])
            rec['middle_cut']=dict(row=i+1,length=l)
            if details:
                p=dimension_cut(rho,i,l,True)
                rec['cup_table']=p
                rec['dimension']=p['dimension']
            else:rec['dimension']=transverse_dimension(rho,i,l)
        else:rec['dimension']=rec['unrestricted']
        grades[x['j']]+=rec['dimension']
        rows.append(rec)
    out.update(records=rows,extra_by_degree=dict(sorted(grades.items())),delta=sum(grades.values()))
    out['total']=out['generic_dimension']+out['delta']
    return out

def complement(z):
    return tuple(z[0]-x for x in reversed(z))

def threshold(a,b):
    r=len(a)
    return tuple(max(a[r-1-h]+b[j+h] for h in range(r-j))-j-1 for j in range(r))

def orders(a,b,u):
    if not a:return 0
    s=a[0]+b[0]-len(a)
    p=sum(z>=u for z in threshold(a,b))
    q=sum(z>=s-u for z in threshold(complement(a),complement(b)))
    ans=len(a)-p-q
    assert ans>=0
    return ans

def colour(n,r,shape):
    L,m,h,A,M,B=prepare(n,r,shape)
    a=L[:r];b=L[n-r:]
    if r==0:return dict(degree=0,thresholds=[],drops=[])
    s=a[0]+b[0]-r;D=threshold(a,b);R=threshold(complement(a),complement(b))
    size=sum(a)+sum(b)-sum(z+j+1 for j,z in enumerate(D))
    changes=sorted(set(x+1 for x in D)|set(s-x for x in R))
    losses=[]
    for x,y in zip(changes,changes[1:]):
        t=orders(a,b,x)
        if t:
            if losses and losses[-1]['last_u']==x-1 and losses[-1]['largest_exponent']==t:
                losses[-1]['last_u']=y-1
            else:losses.append(dict(first_u=x,last_u=y-1,largest_exponent=t))
    return dict(degree=size,thresholds=D,drops=losses)

def study(n,r,shape,details=False,support=False):
    from cup_weights import dimension
    L,m,h,A,M,B=prepare(n,r,shape)
    s=intervals(n,r,L)
    ans=dict(N=n,r=r,shape=shape,h=h,generic_dimension=dimension(L[r:n-r])**2,
             u_intervals=s,coordinate='u=-2v; inclusive integer intervals',colour=colour(n,r,L))
    if not support:
        d=[formula(n,r,L,u,details) for i,j in s for u in range(i,j+1)]
        ans.update(roots={a['v']:a['extra_by_degree'] for a in d},
                   delta={a['v']:a['delta'] for a in d},jumps=d)
    return ans

if __name__=='__main__':
    import argparse,json
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument('N',type=int)
    par.add_argument('r',type=int)
    par.add_argument('partition',type=int,nargs='*')
    par.add_argument('--u',type=int,default=None,help='integer u=-2v, e.g. --u 1 at v=-1/2')
    par.add_argument('--support',action='store_true')
    par.add_argument('--details',action='store_true',help='expand the noncrossing matching sums')
    a=par.parse_args();args=(a.N,a.r,a.partition)
    if a.u is not None:
        z=diagnostics(*args,a.u) if a.support else formula(*args,a.u,a.details)
    else:
        z=study(*args,details=a.details,support=a.support)
    print(json.dumps(z,indent=2))


"""Order of the top scalar factor and height of the flag of labels.
Orders are nonnegative; consecutive factors below are in the coordinate u=-2v.
"""
from fractions import Fraction as Q
from collections import Counter
from arcs import prepare,threshold,diagnostics,flip,study

def factors(n,r,shape):
    L,m,h,A,M,B=prepare(n,r,shape)
    levels=threshold(L[:r],L[n-r:])
    nums=tuple((2*x+2+m,y) for x,y in zip(B,levels))
    den=tuple(sorted([1+m+x+b for x in M for b in B]+
                     [1+m+x+b for i,x in enumerate(B) for b in B[i+1:]]))
    assert all(x<=y+1 for x,y in nums)
    return nums,den

def order(n,r,shape,u):
    L,m,h,A,M,B=prepare(n,r,shape)
    c=u-1-m;Y=set(flip(B,c))
    z=diagnostics(n,r,L,u)
    p=z['p']
    a=p-len(set(M)&set(Y))-sum(2*x>=c for x in B)-sum(x in Y and 2*x<c for x in B)
    assert a==len(z['middle_arcs'])+sum(x+y<=c for x,y in z['base_arcs'])
    assert a>=0 and (a>0)==z['jump']
    return a

def profile(n,r,shape):
    nums,den=factors(n,r,shape)
    changes=Counter()
    for x,y in nums:
        changes[x]+=1;changes[y+1]-=1
    for x in den:
        changes[x]-=1;changes[x+1]+=1
    keys=sorted(x for x,k in changes.items() if k)
    out=[];cost=0
    for i,x in enumerate(keys):
        cost+=changes[x]
        assert cost==order(n,r,shape,x)
        if cost:out.append((x,keys[i+1]-1,cost))
    assert cost==0
    return out

def height(records):
    # Longest strict inclusion chain excluding the empty choice.
    seq=sorted(records,key=lambda r:r['d'])
    values=[]
    for i,a in enumerate(seq):
        values.append(1+max([values[j] for j,b in enumerate(seq[:i])
                    if all(x<=y for x,y in zip(b['nu'],a['nu']))],default=0))
    return max(values,default=0)

def check(z):
    n=z['N'];r=z['r'];shape=z['shape']
    sums=profile(n,r,shape)
    orders={str(-Q(u,2)):k for a,b,k in sums for u in range(a,b+1)}
    assert set(z['roots'])==set(orders)
    assert sum(orders.values())==z['h']-z['colour']['degree']
    for rec in z['jumps']:assert height(rec['records'])==orders[rec['v']]
    return orders

if __name__=='__main__':
    import sys,json
    n,r,*shape=map(int,sys.argv[1:])
    print(json.dumps(dict(inclusive_u_min_max_order=profile(n,r,shape),factors=factors(n,r,shape)),indent=2))


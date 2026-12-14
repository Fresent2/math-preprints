"""Exact checks for Finite-order obstructions to conformal positivity.

The determinant norm, its permutation expansion, disjoint-edge pole graphs
and three Albert pair representatives are checked by independent formulas.
No floating point, external solvers or high-energy cutoff.
"""
from fractions import Fraction as F
from itertools import permutations,combinations
from math import prod,factorial
from collections import Counter
import argparse,json
from verify_joint import require,reject,hermitian


def lengths(p):
    unseen=set(range(len(p)))
    out=[]
    while unseen:
        l=0
        i=next(iter(unseen))
        while i in unseen:
            unseen.remove(i)
            i=p[i]
            l+=1
        out.append(l)
    return sorted(out)


def graphs(k):
    """By relabeling, fix one permutation to be the identity."""
    counts=Counter()
    for p in permutations(range(k)):
        paired=[i+k for i in range(k)]+list(p)
        # Eligible neighboring edges u->v are paired with v->w or t->u.
        adj=[set() for i in range(2*k)]
        for i,j in combinations(range(2*k),2):
            if paired[i]==j or paired[j]==i:
                adj[i].add(j)
                adj[j].add(i)
        require(all(1<=len(v)<=2 for v in adj),'incident degree')
        lens=lengths(p)
        require([2*c for c in lens]==lengths(paired),'graph cycles')
        require(sum(len(v)==1 for v in adj)==2*lens.count(1),'simple pair poles')
        inv=sum(p[i]>p[j] for i,j in combinations(range(k),2))
        counts[len(lens)]+=(-1)**inv
    # Direct signed count versus a separately multiplied falling factorial.
    poly=[1]
    for j in range(k):
        nxt=[0]*(len(poly)+1)
        for l,c in enumerate(poly):
            nxt[l]-=j*c
            nxt[l+1]+=c
        poly=nxt
    require([counts[i] for i in range(k+1)]==poly,'permutation norm')
    return dict(k=k,permutations=factorial(k),signed_cycle_counts=poly)


def determinant(k,t=None):
    require(isinstance(k,int) and k>=3,'order')
    if t is None:
        t=F(2*k-3,2)
    require(isinstance(t,(F,int,str)),'use exact rationals')
    t=F(t)
    require(k-2<t<k-1,'color range')
    f=[F(1)]
    for j in range(k):
        f.append(f[-1]*(t-j))
    require(min(f[:-1])>0 and f[-1]<0,'first sign')
    small=min(f[l]/factorial(l) for l in range(k))
    norm=2**k*factorial(k)*f[k]
    require(norm<0,'negative norm')
    return dict(k=k,lambda_color=str(t),species_sufficient=2*k,
                positive_through=2*k-1,first_failure=2*k,
                minimum_binomial=str(small),squared_norm=str(norm),
                bilocal_squared_norm=str(norm/2**k))


def triality(fault=0):
    """Use real integer Jordan multiplication on the octonionic 3x3 algebra.
    Real basis labels 0..2 diagonal; 3..10,11..18,19..26 off diagonal.
    Norms below computed using R4=4 R in the trace metric (kappa=1).
    """
    P,g=hermitian(8)
    def S(i,j,k,l):
        return sum(c*P[k][l].get(a,0)*g[a] for a,c in P[i][j].items())
    def R(i,j,k,l):
        return S(i,k,j,l)-S(i,l,j,k)
    edges=[3,11,19]
    keys=[list(combinations(range(x,x+8),2)) for x in edges]
    ref=keys[0][0]
    expected=[1,1,1,-1]
    signs=[1,1,1,-1+fault]
    reps=[[(2,*ref)]] # coefficients are twice the pair weights
    for h in (1,2):
        z=edges[h]
        reps.append([((3-2*h)*a,z+2*i,z+2*i+1) for i,a in enumerate(signs)])
        tested=[R(*ref,z+2*i,z+2*i+1) for i in range(4)]
        require(tested==[(3-2*h)*4*a for a in expected],'overlaps')
    data={}
    for h,key in enumerate(keys):
        require(all(R(*a,*b)==8*int(a==b) for a in key for b in key),'orthogonality')
        missing=2-h
        for label in range(edges[h],edges[h]+8):
            require(P[missing][label]=={},'opposite product')
            require(all(R(missing,label,i,j)==0 for i,j in combinations(range(27),2)),
                    'opposite commutator')
        require(all(sum(c*R(u,v,i,j) for c,u,v in reps[h])==2*R(*ref,i,j)
                    for i,j in combinations(range(27),2)),'triality relation')
        data[str(h)]=reps[h]
    require(R(*ref,*ref)==8,'nonzero spectator pole')
    # Explicit noncoincident null pair in complexified Euclidean space,
    # written in Minkowski coordinates with signature (-,+,+,+).
    pts=[(0,0,0,0),(1,1,0,0),(0,0,2,0),(0,3,0,0)]
    def rho(i,j):
        x,y=pts[i-1],pts[j-1]
        return sum((x[k]-y[k])**2*(1 if k else -1) for k in range(4))
    require(rho(1,2)==0,'null')
    def D(i,j):return F(1,rho(i,j))
    pole=4*F(R(*ref,*ref),4)*D(3,4)*(D(1,4)*D(2,3)-D(1,3)*D(2,4))
    require(pole!=0,'generic pole')
    return dict(scale_of_pair_coefficients=2,twice_representatives=data,
                null_pair_tests=3*351,edge_zero_tests=3*8*351,
                kappa=8,four_point_pole=str(8*pole))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--json',action='store_true')
    cli.add_argument('--k',type=int)
    cli.add_argument('--color')
    args=cli.parse_args()
    if args.k is not None:
        print(json.dumps(determinant(args.k,args.color),indent=2))
    else:
        reject(triality,2)
        reject(determinant,3,'2')
        reject(determinant,3,'1')
        reject(determinant,2)
        result={'arithmetic':'exact integer and rational',
                'graphs':[graphs(k) for k in range(3,9)],
                'color':[determinant(k) for k in (3,4,5,6,7,8,10,20,50,128)],
                'triality':triality(),'negative_controls':4}
        require(F(result['color'][0]['squared_norm'])==-18,'six-point norm')
        result['status']='PASS'
        if args.json:
            print(json.dumps(result,indent=2))
        else:
            print('PASS',result['color'][0],result['triality'])


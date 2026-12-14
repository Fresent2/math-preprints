"""Exact checks for Common realizations of mixed scalar crossing data.
No third-party dependencies. Integer Jordan multiplication, rational pencils
and exact real Clifford matrices. All finite checks use zero tolerance.
"""
import argparse,json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product,combinations,combinations_with_replacement


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise RuntimeError('negative control accepted')


def add(v,key,a):
    c=v.get(key,0)+a
    if c:
        v[key]=c
    elif key in v:
        del v[key]


@lru_cache(maxsize=None)
def cayley(d,i,j):
    """Unit product e_i e_j = sign e_k by Cayley-Dickson doubling."""
    if d==1:
        return 0,1
    h=d//2
    if i<h and j<h:
        return cayley(h,i,j)
    if i<h:
        k,s=cayley(h,j-h,i)
        return k+h,s
    if j<h:
        k,s=cayley(h,i-h,j)
        return k+h,s if j==0 else -s
    k,s=cayley(h,j-h,i-h)
    return k,-s if j==h else s


def associative(d):
    for i,j,k in product(range(d),repeat=3):
        a,s=cayley(d,i,j)
        b,t=cayley(d,j,k)
        l,u=cayley(d,a,k)
        m,v=cayley(d,i,b)
        if (l,s*u)!=(m,t*v):
            return [i,j,k,[l,s*u],[m,t*v]]
    return None


def hermitian(d,r=3):
    """Basis of Herm_r. Return 2 times its Jordan multiplication and metric."""
    diag=[{(i,i,0):1} for i in range(r)]
    basis=diag+[{(i,j,t):1,(j,i,t):1 if t==0 else -1}
                for i,j in combinations(range(r),2) for t in range(d)]
    coord={next(iter(b)):i for i,b in enumerate(basis)}
    n=len(basis)
    metric=[len(b) for b in basis]
    P=[[{} for _ in basis] for _ in basis]
    for i,j in combinations_with_replacement(range(n),2):
        z={}
        for x,y in ((i,j),(j,i)):
            for (a,b,t),u in basis[x].items():
                for (c,e,f),v in basis[y].items():
                    if b==c:
                        q,s=cayley(d,t,f)
                        add(z,(a,e,q),s*u*v)
        coefficients={coord[k]:val for k,val in z.items() if k in coord}
        trial={}
        for m,val in coefficients.items():
            for key,w in basis[m].items():
                add(trial,key,val*w)
        require(trial==z,'not Hermitian')
        P[i][j]=P[j][i]=coefficients
    return P,metric


def sparse_rank(rows):
    basis={}
    for r in rows:
        v={key:F(a) for key,a in r.items() if a}
        while v:
            i=min(v)
            a=v[i]
            if i not in basis:
                basis[i]={j:b/a for j,b in v.items()}
                break
            for j,b in basis[i].items():
                add(v,j,-a*b)
    return len(basis)


def jordan(P,g,d,r=3):
    n=len(g)
    pairs=list(combinations_with_replacement(range(n),2))
    skew=list(combinations(range(n),2))
    for i,j,k in product(range(n),repeat=3):
        require(P[i][j]==P[j][i],'commutative')
        require(P[i][j].get(k,0)*g[k]==P[i][k].get(j,0)*g[j],'trace metric')
    def S4(i,j,k,l):
        return sum(c*P[k][l].get(a,0)*g[a] for a,c in P[i][j].items())
    # D=4[L_i,L_j], with D[col] a sparse vector.
    deriv=[]
    for i,j in skew:
        D=[]
        for l in range(n):
            v={}
            for a,b,s in ((i,j,1),(j,i,-1)):
                for u,c in P[b][l].items():
                    for t,w in P[a][u].items():
                        add(v,t,s*c*w)
            D.append(v)
        for k,l in pairs:
            v={}
            for a,c in P[k][l].items():
                for t,w in D[a].items():
                    add(v,t,c*w)
            for x,y in ((k,l),(l,k)):
                for a,c in D[x].items():
                    for t,w in P[a][y].items():
                        add(v,t,-c*w)
            require(not v,'derivation identity')
        deriv.append({(t,l):a for l,v in enumerate(D) for t,a in v.items()})
    for (i,j),D in zip(skew,deriv):
        for (k,l),H in zip(skew,deriv):
            R4=S4(i,k,j,l)-S4(i,l,j,k)
            require(R4==D.get((k,l),0)*g[k],'R reshuffle')
            require((4+d*(r-2))*R4==
                    -sum(c*H.get((b,a),0) for (a,b),c in D.items()),'curvature Gram')
    mats=[]
    for i,j in pairs:
        row={}
        for col,(k,l) in enumerate(pairs):
            L4=S4(i,k,j,l)+S4(i,l,j,k)-S4(i,j,k,l)
            if L4:
                # 16L in a basis e_i sym e_j, with metric g_i*g_j/(1+[i!=j]).
                row[col]=(4//(g[i]*g[j]))*(1+int(i!=j))*L4
        mats.append(row)
    for i,row in enumerate(mats):
        v={i:-128*d}
        for k,u in row.items():
            add(v,k,-(16-8*d)*u)
            for l,w in mats[k].items():
                add(v,l,u*w)
        require(not v,'quadratic minimal polynomial')
    m=len(pairs)
    positive=F(sum(v.get(i,0) for i,v in enumerate(mats))+8*d*m,16+8*d)
    require(positive.denominator==1 and 0<positive<m,'eigenvalue counts')
    return dict(peirce=d,rank=r,n=n,dim_sym=m,dim_skew=len(skew),
                L_plus_one=int(positive),L_minus_half_d=m-int(positive),
                R_rank=sparse_rank(deriv),ward_count=len(pairs)*len(skew),
                associator=associative(d))


def jordan_tests():
    groups=[]
    for d in (1,2,4,8):
        P,g=hermitian(d)
        z=jordan(P,g,d)
        require(bool(z['associator'])==(d==8),'octonions')
        require(z['R_rank']=={1:3,2:8,4:21,8:52}[d],'derivation dimensions')
        groups.append(z)
    P,g=hermitian(8)
    P[0][1]={0:1}
    reject(jordan,P,g,8)
    return groups



# Signed permutation matrices stored as signed (row+1) for each column.
def smul(x,y):
    return tuple((1 if v>0 else -1)*x[abs(v)-1] for v in y)


def negate(x):
    return tuple(-v for v in x)


def strace(x):
    return sum(int(v==i)-int(v==-i) for i,v in enumerate(x,1))


def clifford5(sign):
    Z=tuple(range(1,5))+tuple(range(-5,-9,-1))
    X=(5,6,7,8,1,2,3,4)
    gs=[Z,X]
    for unit in (1,2,3):
        action=[]
        for b,l in product(range(2),range(4)):
            k,t=cayley(4,unit,l)
            action.append((1 if b else -1)*t*((1-b)*4+k+1))
        gs.append(tuple(action))
    if sign==1:
        gs[4]=negate(gs[4])
    return gs


def check_cliff(gs,sign):
    ident=tuple(range(1,9))
    for i,g in enumerate(gs):
        require(smul(g,g)==ident,'positive square')
        for h in gs[:i]:
            require(smul(g,h)==negate(smul(h,g)),'anticommutation')
    rank_rows=[]
    for l in range(6):
        for word in combinations(range(5),l):
            v=ident
            for index in word:
                v=smul(v,gs[index])
            require(strace(v)==(8 if l==0 else 8*sign if l==5 else 0),'Clifford trace')
            sym={}
            for j,u in enumerate(v):
                i=abs(u)-1
                add(sym,(i,j),1 if u>0 else -1)
                add(sym,(j,i),1 if u>0 else -1)
            rank_rows.append(sym)
    require(sparse_rank(rank_rows)==6,'spin-two rank')
    return 32


def dim(s):
    return (1,1,2,4,8,8,16,16)[s%8]*16**(s//8)


def kernel_tests():
    require(sum(check_cliff(clifford5(i),i) for i in (-1,1))==64,'two modules')
    fake=clifford5(1)
    fake[-1]=fake[0]
    reject(check_cliff,fake,1)
    for s in range(2,259):
        require(dim(s)>=2*(s-1),'spin local threshold')
        if s%8 in (3,4):
            require(dim(s-1)>=2*(s-2) and 2*dim(s-1)==dim(s),'dimension obstruction')
    # Two-field cases in the normalization of the article.
    for h,passed in [(F(1,7),False),(F(1,6),True),(F(1,4),True),(F(1,3),True),
                     (F(1,2),True),(F(3,5),False)]:
        y=F(1,4)-h/2
        eigS=[F(1,2)+h,F(1,2)-h,2*y]
        eigL=[1-2*h,2*h,2*h]
        r=h-y
        yes=min(eigS)>=0 and r>=0 and min(eigL)>=-F(1,2) and max(eigL)<=1
        require(yes==passed,'two-field interval')
    # Actual generators for h=1/4, 1/2, in scaled bases.
    # Shared direction e0, symmetric edges to e1,e2.
    def hreal(U,V):
        def mm(x,y):
            return [[sum(p*q for p,q in zip(row,col)) for col in zip(*y)] for row in x]
        def tr(x):return sum(row[i] for i,row in enumerate(x))
        u2,v2=mm(U,U),mm(V,V)
        require(tr(u2)==tr(v2)==2 and tr(mm(U,V))==0,'Gram')
        for a,b in ((1,0),(0,1),(1,1),(1,-1),(1,2),(2,3)):
            v=[[a*x+b*y for x,y in zip(r,s)] for r,s in zip(U,V)]
            v3=mm(mm(v,v),v)
            require(v3==[[(a*a+b*b)*z for z in row] for row in v],'rank-two pencil')
        return F(tr(mm(u2,v2)),4)
    require(hreal([[0,1,0],[1,0,0],[0,0,0]],[[0,0,1],[0,0,0],[1,0,0]])==F(1,4),
            'three species')
    require(hreal([[1,0],[0,-1]],[[0,1],[1,0]])==F(1,2),'two species')
    return dict(spin_factors_through=258,clifford_5_monomials=64,
                spin_two_multiplicities=[6,12],two_field_thresholds=6)


def lagrange(alpha,i):
    coeff=[F(1)]
    for j,t in enumerate(alpha):
        if j==i:
            continue
        z=[F(0)]*(len(coeff)+1)
        for k,w in enumerate(coeff):
            z[k]-=t*w/(alpha[i]-t)
            z[k+1]+=w/(alpha[i]-t)
        coeff=z
    return coeff


def filters(M):
    require(M>=20,'order')
    a,b=divmod(M-20,5)
    rr=[a+j-1+int(j>5-b) for j in range(1,6)]
    h=max(rr)+1
    require(sum(rr)+10==M and len(set(rr))==5,'order match')
    alpha=list(range(1,h+1))
    w=[]
    for i in range(h):
        co=lagrange(alpha,i)
        w.append([co[j] for j in rr])
    eta=1/(2*max(sum(map(abs,v)) for v in w))
    wi=[[eta*x for x in v] for v in w]
    require(all(sum(t*t for t in v)<1 for v in wi),'positive leaf matrices')
    for k in range(h):
        for d in range(5):
            require(sum(t**k*v[d] for t,v in zip(alpha,wi))==eta*int(k==rr[d]),
                    'Vandermonde filter')
    return rr,alpha,wi,eta


def star_test(M):
    rr,alpha,wi,eta=filters(M)
    h=len(alpha)
    # Contract the actual P_i = F_i^2 in each module. A closed walk with
    # any nonzero leaf exponent starts at the centre for the displayed word.
    def traced(choice):
        gs=clifford5(choice)
        points=[]
        for v in wi:
            p={(i,i):F(1) for i in range(8)}
            for g,q in zip(gs,v):
                for j,u in enumerate(g):
                    add(p,(abs(u)-1,j),q if u>0 else -q)
            points.append(p)
        word={(i,i):F(1) for i in range(8)}
        for l in rr:
            step={}
            for v,T in zip(alpha,points):
                for k,x in T.items():
                    add(step,k,v**l*x)
            nxt={}
            for (i,j),u in word.items():
                for (k,m),w in step.items():
                    if j==k:
                        add(nxt,(i,m),u*w)
            word=nxt
        return sum(word.get((i,i),0) for i in range(8))
    delta=traced(1)-traced(-1)
    require(delta==16*eta**5,'first trace difference')
    # The unmarked multiplicities follow from the two real images
    # Mat_{2(h+1)}(H) and its doubled copy.
    dimq=2*(h+1)
    currents=dimq*(2*dimq-1)
    return dict(first_order=M,c=16*(h+1),exponents=rr,eta=str(eta),
                unnormalized_difference=str(delta),currents=[currents,2*currents])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--json',action='store_true')
    cli.add_argument('--order',type=int,help='construct the two-field pencil at this order')
    args=cli.parse_args()
    if args.order is not None:
        print(json.dumps(star_test(args.order),indent=2))
    else:
        reject(filters,19)
        result={'arithmetic':'exact integer and rational','hermitian':jordan_tests(),
                'kernels':kernel_tests(),'negative_controls':3,
                'stars':[star_test(m) for m in (20,21,22,23,24,25,37,64,128)]}
        result['status']='PASS'
        if args.json:
            print(json.dumps(result,indent=2))
        else:
            print('PASS',result['hermitian'][-1],result['kernels'],
                  'two-field orders',[z['first_order'] for z in result['stars']])


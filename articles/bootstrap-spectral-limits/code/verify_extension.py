"""Exact finite checks of the construction in Low-order OPE extensions.
Only the Python standard library is used. The dimension is symbolic.
"""
from itertools import combinations, combinations_with_replacement
from math import comb,factorial
from fractions import Fraction as F
from pathlib import Path
import json,argparse


def require(ok,message):
    if not ok:
        raise ValueError(message)


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise RuntimeError('accepted a negative control')


def product4(a,b):
    # Polynomial multiplication in F_2[x]/(x^2+x+1), encoded in two bits.
    x=b<<1
    return (b if a&1 else 0)^((x if x<4 else x^7) if a&2 else 0)


def scale4(c,d):
    return sum(product4(c,(d>>(2*i))&3)<<(2*i)
               for i in range((d.bit_length()+1)//2))


def geometry(n):
    L=4
    while (L-1)//3 < n*(n+1)//2:
        L*=4
    keys=tuple(combinations_with_replacement(range(n),2))
    directions=sorted({min(scale4(c,x) for c in (1,2,3)) for x in range(1,L)})
    require(len(directions)==(L-1)//3,'directions')
    data={}
    for k,(key,d) in enumerate(zip(keys,directions)):
        rows=set()
        for a in range(L):
            line=tuple(sorted(a^scale4(c,d) for c in range(4)))
            rows.add(line)
        data[key]=[(s,tuple((-1)**((k&x).bit_count()) for x in s))
                   for s in sorted(rows)]
    return L,data


def check_lines(L,data):
    pairs=set()
    for rows in data.values():
        require(sorted(x for line,_ in rows for x in line)==list(range(L)),
                'not a partition')
        for line,profile in rows:
            require(len(line)==len(profile)==4 and len(set(line))==4,'line')
            for p in combinations(line,2):
                require(p not in pairs,'distinct lines share a pair')
                pairs.add(p)


def line_check(n):
    L,data=geometry(n)
    check_lines(L,data)
    b=L//4
    # Store the coefficients (Re,Im) of each oriented holomorphic monomial.
    # All external common normalizations are stripped here.
    words=[]
    for i in range(n):
        w={}
        for j in range(n):
            for line,profile in data[min(i,j),max(i,j)]:
                w[line]=(profile,(1,0) if i<=j else (0,-1))
        require(len(w)==b*n,'state count')
        words.append(w)
    U=[]
    J=[]
    for i,j in combinations_with_replacement(range(n),2):
        left,right=words[i],words[j]
        scalar={}
        current=[0]*L
        stress=[0]*L
        inner=0
        for s in left.keys() & right.keys():
            h,(a,b0)=left[s]
            g,(c,d)=right[s]
            require(h==g,'profile')
            # (a+i b0)(c-i d), plus the conjugate term and the 1/2.
            plus=a*c+b0*d
            minus=b0*c-a*d
            inner+=plus
            for u,v in combinations(s,2):
                scalar[u,v]=scalar.get((u,v),0)+plus
            for u,sign in zip(s,h):
                stress[u]+=plus
                current[u]+=minus*sign
        require(inner==(n*b if i==j else 0),'two-point matrix')
        require(stress==[n*int(i==j)]*L,'rank-one spin two')
        if i==j:
            require(not any(current),'symmetric charge')
            U.append(scalar)
        else:
            require(not any(scalar.values()),'off-diagonal scalar')
            J.append(current)
    return L,U,J


def dot(x,y):
    return sum(a*b for a,b in zip(x,y))


def ortho(J,L):
    for i,r in enumerate(J):
        for j,s in enumerate(J[:i+1]):
            require(dot(r,s)==L*int(i==j),'current Gram')


def verify(n):
    L,U,J=line_check(n)
    ortho(J,L)
    b=L//4
    diag=F(6,n*b)
    off=diag/n
    M=[[F(sum(x.get(k,0)*v for k,v in y.items()),(n*b)**2)
        for y in U] for x in U]
    for i in range(n):
        for j in range(n):
            require(M[i][j]==(diag if i==j else off),'scalar Gram')
            require(M[i][j]-(diag-off)*(i==j)==off,'rank-one residual')
    require(diag>off>0,'independence')
    if n==2:
        require(diag==F(3,4) and off==F(3,8),'example')
    r=next(k for k in range(n+1) if (n-k)*(n-k+1)<=2*n)
    require(n*r-r*(r-1)//2>=comb(n,2) and
            n*(r-1)-(r-1)*(r-2)//2<comb(n,2),'six-point count')
    return {'n':n,'real_free_scalars':2*L,'current_rank':len(J),
            'diagonal':str(diag),'off_diagonal':str(off),
            'four_minimum':n+1,'five_minimum':2*n,
            'six_lower_zero_cubic':2*n+r}


def moment(D):
    m=len(D)-1
    return [sum((-1)**(l-j)*comb(l,j)*F(D[l],factorial(l))
                for l in range(j,m+1)) for j in range(m+1)]


def moments(w):
    return [sum(F(factorial(j),factorial(j-l))*w[j]
                for j in range(l,len(w))) for l in range(len(w))]


def require_probabilities(w):
    require(min(w)>=0 and sum(w)==1,'occupation probabilities')


def oscillator(m):
    # Exact finite examples. The uniform formulas are proved in the text.
    w=[F(2*(i+1),(m+1)*(m+2)) for i in range(m+1)]
    require_probabilities(w)
    D=moments(w)
    require(moment(D)==w,'binomial inversion')
    v=[F(factorial(m),factorial(m-j)) for j in range(m+1)]
    for j in range(1,m):
        require(v[j]**2==v[j-1]*(v[j]+v[j+1]),'saturated minor')
    v[m]*=F(1,9)
    require(v[m-1]**2>v[m-2]*(v[m-1]+v[m]),'last minor')
    return True


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--json',type=Path)
    a=p.parse_args()
    t=[verify(n) for n in (2,3,4,5,7,9,12,16)]
    L,q=geometry(3)
    q[0,1]=q[0,0]
    reject(check_lines,L,q)
    L,_,J=line_check(4)
    J[0]=J[1]
    reject(ortho,J,L)
    reject(require_probabilities,[F(-1),F(2)])
    reject(require_probabilities,[F(1,2),F(1,4)])
    out={'wick_models':t,'oscillator_orders':sum(oscillator(m) for m in range(2,34)),
         'negative_controls':4}
    s=json.dumps(out,indent=2)
    print(s)
    if a.json:
        a.json.write_text(s+'\n',encoding='utf8')
    print('PASS extension')


if __name__=='__main__':
    main()

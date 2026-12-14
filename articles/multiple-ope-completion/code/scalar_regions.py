"""Exact scalar and mixed four-point tests for the completion theorems.

The code uses raw double Taylor coefficients and an independent coefficient
matrix of hypergeometric functions. Computations through finite order serve
as cross-checks. The infinite-dimensional statements are proved in the text.
"""
from itertools import product, permutations
from fractions import Fraction
from math import factorial, comb, prod
import sympy as s


def delta(i,j):
    return int(i == j)


def t4(i,j,k,l):
    return delta(i,j)*delta(k,l)-delta(i,k)*delta(j,l)+delta(i,l)*delta(j,k)


def polar_gram(r,L):
    """Combinatorial contraction of two arbitrary four-slot labels."""
    pairs=[((0,1),(2,3)), ((0,2),(1,3)), ((0,3),(1,2))]
    labels=[(p,a,b) for p in pairs for a,b in product(range(r),repeat=2)]
    def entry(left,right):
        p,a,b=left
        q,c,d=right
        if p==q:
            return delta(a,c)*delta(b,d)
        # Walk around the four slots along alternating coloured edges.
        link=[{},{}]
        for side,(edges,*colours) in enumerate((left,right)):
            for (i,j),colour in zip(edges,colours):
                link[side][i]=(j,colour)
                link[side][j]=(i,colour)
        word=[]
        v=0
        for side in [0,1,0,1]:
            v,colour=link[side][v]
            word.append(colour)
        assert v==0
        return s.Rational(t4(*word),L)
    gram=s.Matrix([[entry(i,j) for j in labels] for i in labels])
    M=s.Matrix(r*r,r*r,lambda a,b:t4(a//r,b//r,a%r,b%r))
    assert gram==s.eye(len(labels))+s.kronecker_product(s.ones(3)-s.eye(3),M)/L
    return gram


def exact_spectrum(gram):
    ev=gram.eigenvals()
    assert sum(ev.values())==gram.rows
    return {str(v):int(ev[v]) for v in sorted(ev)}


def blocks(n=12):
    """Pairs of powers of z,w after removal of the identity.
    Coordinates give the matrix in the basis k_i(z) k_j(w).
    """
    def power_series(i,j):
        # row i Taylor degree, column j conformal index
        if j==0:
            return delta(i,0)
        if i<j:
            return 0
        q=i-j
        return s.rf(j,q)**2/(factorial(q)*s.rf(2*j,q))
    k=s.Matrix(n+1,n+1,power_series)
    assert k.det()==1
    inv=k.inv()
    def raw(p,h):
        # monomial (zw)^p/(1-z)^h/(1-w)^h times (z-w)/(zw)
        def factor(i,a):
            if h==0:
                return delta(i,a)
            return 0 if i<a else comb(h+i-a-1,i-a)
        return s.Matrix(n+1,n+1,lambda i,j:
                factor(i,p)*factor(j,p-1)-factor(i,p-1)*factor(j,p))
    A,B,C=[inv*f*inv.T for f in
          (raw(2,0)+raw(2,2),raw(1,0)+raw(1,1),raw(2,1))]
    for v in (A,B,C):
        assert v+v.T==s.zeros(n+1)
    for i in range(1,n+1):
        for j in range(i):
            if (i-j)%2==0:
                assert all(v[i,j]==0 for v in (A,B,C))
            elif j==0:
                assert B[i,j]==s.Rational(2,comb(2*i-2,i-1))
                assert A[i,j]==C[i,j]==0
            else:
                f=s.Rational(2,comb(2*i-2,i-1)*comb(2*j-2,j-1))
                assert (A[i,j],B[i,j],C[i,j])==(f*(i-j)*(i+j-1),0,(-1)**i*f)
    x,r,L=s.symbols('x r L')
    def scalar(i,j):
        return s.factor(A[i,j]+4*x*(B[i,j]+C[i,j]))
    def singlet(i,j):
        return s.factor(r*A[i,j]+4*(r*r*B[i,j]+(2*r-r*r)*C[i,j])/L)
    assert scalar(1,0)==8*x and s.expand(scalar(3,2)-2*(1-x)/3)==0
    assert s.cancel(singlet(2,1)-2*r-4*(2*r-r*r)/L)==0
    return dict(max_index=n,strict_lower_triangular_entries=n*(n+1)//2,
                single_h2=str(scalar(1,0)),single_h6=str(scalar(3,2)),
                mixed_trace_h4=str(singlet(2,1)))


def generators(r):
    """Minimal real symmetric solutions for r=2,3."""
    assert r in (2,3)
    I=s.eye(r-1)
    Z=s.zeros(r-1)
    out=[s.diag(I,-I),Z.row_join(I).col_join(I.row_join(Z))]
    if r==3:
        J=s.Matrix([[0,1],[-1,0]])
        out.append(Z.row_join(J).col_join(J.T.row_join(Z)))
    return out


def traces(r):
    a=generators(r)
    p=a[0].rows
    assert all(x==x.T and x.trace()==0 for x in a)
    assert all(v*w+w*v==2*delta(i,j)*s.eye(p)
               for i,v in enumerate(a) for j,w in enumerate(a))
    assert all((v*w*z).trace()==0 for v,w,z in product(a,repeat=3))
    for i,j,k,l in product(range(r),repeat=4):
        assert (a[i]*a[j]*a[k]*a[l]).trace()==p*t4(i,j,k,l)
    # Independent contraction using actual two-pair tensors at size p.
    cols=[]
    for perm in ((0,1,2,3),(0,2,1,3),(0,3,1,2)):
        for A,B in product(a,repeat=2):
            cols.append([A[v[perm[0]],v[perm[1]]]*B[v[perm[2]],v[perm[3]]]/p
                         for v in product(range(p),repeat=4)])
    V=s.Matrix(cols)
    assert V*V.T==polar_gram(r,p)
    return dict(size=p,generators=[v.tolist() for v in a],
                actual_slot_rows=V.rows,actual_slot_cols=V.cols,
                tested_quartics=r**4,diagram_verified=True)


def graph_test():
    # Pair contraction versus the symmetrized analytic four-point function.
    # All 81 choices of labels and 24 permutations of the four sites.
    L=s.Integer(3)
    r=3
    G=polar_gram(r,L)
    locations=(1,3,7,12)
    def prop(i,j):
        return s.Rational(1,(locations[i]-locations[j])**2)
    cycles=((0,1,2,3),(0,1,3,2),(0,2,1,3))
    def analytic(inds):
        ans=s.S.Zero
        for i,j,k,l in ((0,1,2,3),(0,2,1,3),(0,3,1,2)):
            ans+=delta(inds[i],inds[j])*delta(inds[k],inds[l])*prop(i,j)**2*prop(k,l)**2
        for cyc in cycles:
            ans+=4*t4(*(inds[i] for i in cyc))*prod(prop(cyc[j-1],cyc[j]) for j in range(4))/L
        return ans
    def permuted_edges(perm):
        a,b,c,d=perm
        return int({a,b} in ({0,2},{1,3}))+2*int({a,b} in ({0,3},{1,2})), int(min(a,b)>min(c,d))
    def sew(inds,sites):
        a,b,c,d=(inds[v] for v in sites)
        i,j,k,l=sites
        vac=delta(a,b)*delta(c,d)*prop(i,j)**2*prop(k,l)**2
        two=4/L*prop(i,j)*prop(k,l)*(
            t4(b,a,c,d)*prop(i,k)*prop(j,l)+t4(b,a,d,c)*prop(i,l)*prop(j,k))
        four=s.S.Zero
        source=(i,i,j,j)
        target=(k,k,l,l)
        for p in permutations(range(4)):
            q,swap=permuted_edges(p)
            idx=(d*r+c) if swap else (c*r+d)
            four+=G[a*r+b,q*r*r+idx]*prod(prop(source[p[h]],target[h]) for h in range(4))/4
        return vac+two+four
    count=0
    for word in product(range(r),repeat=4):
        expected=analytic(word)
        for perm in permutations(range(4)):
            assert sew(word,perm)==expected,(word,perm)
            count+=1
    return dict(L=int(L),locations=locations,labels=r,
                exact_rational_channel_comparisons=count)


def envelope(x):
    x=s.Rational(x)
    assert 0<=x<=1
    if x==0:
        return (s.S.Zero,)*4
    m=int(1/x)
    a=(1+s.sqrt(((m+1)*x-1)/m))/(m+1)
    b=1-m*a
    assert s.expand(m*a*a+b*b-x)==0
    assert a>=b>=0
    power=s.Rational(3,2)
    return a,b, (a**power-b**power if 2*x>1 else s.S.Zero),m*a**power+b**power


def region_tests():
    examples=[]
    for x in ('0','1/8','1/3','2/5','1/2','2/3','3/4','1'):
        a,b,lo,hi=envelope(x)
        examples.append(dict(x=x,a=str(a),b=str(b),lower=str(lo),upper=str(hi),
                             lower_approx=str(s.N(lo,13)),upper_approx=str(s.N(hi,13))))
    candidates=[Fraction(i,12) for i in range(13)]
    count=0
    # Independent finite check, certified by exact comparisons with algebraic numbers.
    # Use a finite list of rational c_j so x and u stay rational.
    for a,b in product(candidates,repeat=2):
        if not (0<=b<=a and 0<a and a*a+b*b<=1):
            continue
        x=a**4+b**4
        _,_,lo,hi=envelope(x)
        for u in (a**3+b**3,a**3-b**3):
            u=s.Rational(u)
            assert (u-lo).is_nonnegative and (hi-u).is_nonnegative
            count+=1
    return dict(examples=examples,finite_algebraic_tests=count)


def run():
    data={'triangular_expansion':blocks(),
          'slot_spectra':{str(L):exact_spectrum(polar_gram(3,L)) for L in (1,2,3,4)},
          'finite_realizations':[traces(r) for r in (2,3)],
          'exact_channel_sewing':graph_test(),'signed_region':region_tests()}
    assert data['slot_spectra']['3']=={'1/3':11,'1':9,'4/3':2,'7/3':5}
    return data


if __name__=='__main__':
    import json
    print(json.dumps(run(),default=str,indent=2))


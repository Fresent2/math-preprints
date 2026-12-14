"""Finite pair criterion, formal sewings, quantitative gaps and a full-dimensional example.

All inequalities and ranks are computed exactly. The continuous claims are
proved in the manuscript. An X entry here multiplies 4 times a cycle.
"""
from collections import Counter
from itertools import product, permutations, combinations
from functools import lru_cache
import sympy as s
from scalar_regions import t4, delta


def orbit(word):
    a=tuple(word)
    return min(z[i:]+z[:i] for z in (a,a[::-1]) for i in range(4))


def arrays(r,X):
    labels=list(product(range(r),repeat=2))
    F=s.Matrix([[X[j,i,k,l] for k,l in labels] for i,j in labels])
    M=s.Matrix([[X[i,k,j,l] for k,l in labels] for i,j in labels])
    assert F==F.T and M==M.T
    return F,M


def level_a(r,X,U=None):
    """X is a full dihedrally invariant dictionary in an orthonormal basis."""
    assert all(X[k]==X[orbit(k)] for k in product(range(r),repeat=4))
    F,M=arrays(r,X)
    if U is not None:
        assert U.shape==(r,r*r)
        assert all(U[i,r*j+k]==U[j,r*i+k]==U[i,r*k+j]
                   for i,j,k in product(range(r),repeat=3))
        F-=U.T*U
    tests=(F,s.eye(r*r)+2*M,s.eye(r*r)-M)
    result=[a.is_positive_semidefinite for a in tests]
    if None in result:
        raise ArithmeticError("PSD check undecided")
    return all(result)


def formal_channels(r=4):
    """Compare polynomials in six independent edge variables and all X orbits.

    Work at four times the correlator so even the 1/4 factors are integral.
    A monomial records a trace orbit (or the empty tuple) and a multiset of edges.
    """
    pairings=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))
    cycles=((0,1,2,3),(0,1,3,2),(0,2,1,3))
    def mon(word,edges):
        return (orbit(word) if word else (),tuple(sorted(tuple(sorted(x)) for x in edges)))
    def target(w):
        answer=Counter()
        for (i,j),(k,l) in pairings:
            if w[i]==w[j] and w[k]==w[l]:
                answer[mon((),[(i,j),(k,l)]*2)]+=4
        for z in cycles:
            answer[mon(tuple(w[i] for i in z),[(z[i-1],z[i]) for i in range(4)])]+=16
        return answer
    def sew(w,p):
        i,j,k,l=p
        a,b,c,d=[w[u] for u in p]
        g=Counter()
        if a==b and c==d:
            g[mon((),[(i,j),(k,l)]*2)]+=4
        g[mon((b,a,c,d),[(i,j),(k,l),(i,k),(j,l)])]+=16
        g[mon((b,a,d,c),[(i,j),(k,l),(i,l),(j,k)])]+=16
        left=(i,i,j,j)
        right=(k,k,l,l)
        for perm in permutations(range(4)):
            edges=[(left[perm[h]],right[h]) for h in range(4)]
            if perm[0]//2 == perm[1]//2:
                if (a,b)==((c,d) if perm[0]<2 else (d,c)):
                    g[mon((),edges)]+=1
            else:
                g[mon((a,c,b,d),edges)]+=1
        return g
    count=0
    for w in product(range(r),repeat=4):
        ref=target(w)
        for p in permutations(range(4)):
            assert sew(w,p)==ref
            count+=1
    return dict(letters=r,monomial_checks=count,distinct_orbits=len(set(map(orbit,product(range(r),repeat=4)))))


def spectra(A):
    return {str(w):int(k) for w,k in sorted(A.eigenvals().items())}


def star(r,x):
    return {key:x*s.Rational(delta(i,j)*delta(k,l)+delta(i,l)*delta(j,k),2)
            for key in product(range(r),repeat=4) for i,j,k,l in [key]}


def stars():
    q=s.Rational
    spectra_list=[]
    for r in (2,3,4):
        test=[s.eye(r+1)[:,0]*s.eye(r+1)[:,i+1].T+
              s.eye(r+1)[:,i+1]*s.eye(r+1)[:,0].T for i in range(r)]
        assert all((a*b).trace()==2*delta(i,j) for i,a in enumerate(test) for j,b in enumerate(test))
        assert all((a*b*c).trace()==0 for a,b,c in product(test,repeat=3))
        X=star(r,2)
        assert all((test[i]*test[j]*test[k]*test[l]).trace()==t for (i,j,k,l),t in X.items())
        for x in [q(-1,2),q(0),q(1,2),q(3,4),q(1),q(3,2)]:
            assert level_a(r,star(r,x))==(0<=x<=1)
        F,M=arrays(r,star(r,q(3,4)))
        spectra_list.append(dict(r=r,parameter='3/4',F=spectra(F),M=spectra(M)))
    r=2
    x=q(3,4)
    bound=r*r*q(1,16)
    assert x-bound==q(1,2) and x+bound==1 and x/2>bound
    X=star(r,x)
    U=s.zeros(2,4)
    U[0,0]=1
    assert not level_a(2,X,U)
    return dict(traces_and_bounds=spectra_list,strict_tolerance="1/16",critical_operator_change=str(bound))


def quantitative():
    q=s.Rational
    error=q(1,10**6)
    gap=q(1,37)
    assert ((q(1,3)-error)-q(1,4))/3>gap
    leak=4*s.sqrt(error)/gap
    lower=q(1,4)-4*s.sqrt(error)-3*leak**2
    assert lower>0 and lower==q(2817,15625)
    return dict(error=str(error),gap_lower=str(gap),leakage_upper=str(leak),
                compression_lower=str(lower))


def open_basis():
    """Select 21 independent small square-graph tuples for r=3."""
    r=3
    words=list(product(range(r),repeat=4))
    orbits=sorted(set(map(orbit,words)))
    assert len(orbits)==21
    @lru_cache(None)
    def tuple_data(lab):
        C=[s.zeros(4) for _ in range(r)]
        for j,u in enumerate(lab):
            C[u][j,(j+1)%4]=C[u][(j+1)%4,j]=s.Rational(1,4)
        assert sum((a*a).trace() for a in C)<=1
        assert all((a*b*c).trace()==0 for a,b,c in product(C,repeat=3))
        tensors={(i,j):C[i]*C[j] for i,j in product(range(r),repeat=2)}
        return [(tensors[i,j]*tensors[k,l]).trace() for i,j,k,l in orbits]
    # Include graphs with edges omitted. The index -1 labels an absent edge.
    columns=[]
    labels=[]
    for lab in orbits:
        columns.append(tuple_data(lab))
        labels.append(lab)
    A=s.Matrix(columns).T
    if A.rank()!=len(orbits):
        for lab in product(range(-1,r),repeat=4):
            if -1 not in lab: continue
            C=[s.zeros(4) for _ in range(r)]
            for j,u in enumerate(lab):
                if u>=0:
                    C[u][j,(j+1)%4]=C[u][(j+1)%4,j]=s.Rational(1,4)
            assert sum((a*a).trace() for a in C)<=1
            assert all((a*b*c).trace()==0 for a,b,c in product(C,repeat=3))
            col=[(C[i]*C[j]*C[k]*C[l]).trace() for i,j,k,l in orbits]
            if A.row_join(s.Matrix(col)).rank()>A.rank():
                labels.append(lab)
                A=A.row_join(s.Matrix(col))
            if A.rank()==len(orbits):break
    _,cols=A.rref()
    A=A[:,list(cols)]
    assert len(cols)==len(orbits)
    origin=s.Matrix([s.Rational(t4(*w),3) for w in orbits])
    V=A-origin*s.ones(1,len(orbits))
    assert A.det()==s.Rational(1,2**132) and V.det()==-23*A.det()
    # An actual 21-parameter open cube mapped by an invertible linear map.
    weight=s.Rational(1,10**10)
    assert len(orbits)*weight*max(map(abs,V))<s.Rational(1,10**6)
    assert s.sqrt(s.Rational(2,3))+len(orbits)*s.sqrt(weight)<1
    return dict(orbit_dimension=len(orbits),selected_labels=[labels[c] for c in cols],
                edge_weight='1/4',basis_det=str(A.det()),shifted_det=str(V.det()),
                open_coefficient_interval=['0',str(weight)],
                worst_tensor_change=str(len(orbits)*weight*max(map(abs,V))))


def match_weight():
    """Six labels and weights (1,1/2,-1/2), with a common change of basis."""
    n=6
    coeff=(s.S.One,s.Rational(1,2),-s.Rational(1,2))
    variance=sum(a**2 for a in coeff)
    triangle=sum(a**3 for a in coeff)
    N=sum(a**4 for a in coeff)
    assert (variance,triangle,N)==(s.Rational(3,2),1,s.Rational(9,8))
    # Normalize to sum c^2 = sum c^4, leaving zero residual covariance.
    scale2=variance/N
    N=variance*scale2
    assert N==2
    edges=list(combinations(range(n),2))
    basis=s.eye(n)
    A={}
    # Rational reflection deliberately hides each coordinate block.
    u=s.Matrix(range(1,n*len(coeff)+1))
    J=s.eye(u.rows)-2*u*u.T/u.dot(u)
    assert J==J.T and J*J==s.eye(u.rows)
    for i,j in edges:
        B=basis[:,i]*basis[:,j].T+basis[:,j]*basis[:,i].T
        A[i,j]=A[j,i]=J*s.kronecker_product(B,s.diag(*coeff))*J
    sq={k:A[k]*A[k]*scale2 for k in edges}
    T=[]
    for i in range(n):
        j,k=[v for v in range(n) if v!=i][:2]
        get=lambda a,b: sq[tuple(sorted((a,b)))]
        T.append((get(i,j)+get(i,k)-get(j,k))/2)
    assert all(T[i]*T[j]==s.zeros(J.rows) and T[i]+T[j]==sq[i,j] for i,j in edges)
    assert all((Ti*Ti).trace()==N for Ti in T)
    count=0
    for i,k in permutations(range(n),2):
        prev=None
        for j in range(n):
            if j in (i,k):continue
            path=A[i,j]*A[j,k]
            assert prev is None or path==prev
            assert (path*A[k,i]).trace()==triangle
            prev=path
            count+=1
    w=triangle*scale2**s.Rational(3,2)
    assert w**2<N**2
    # Independent nonintegral demonstration of the one-weight realization.
    r=s.Rational(3,2)
    c=r**s.Rational(1,4)
    assert c**4==r and r-c**2>0 and c**3<r
    return dict(labels=n,edges=len(edges),dimension=J.rows,ordered_paths=count,
                recovered_trace4=str(N),triangle_weight=str(w),
                nonintegral_N=str(r),unmeasured_triangle=str(c**3),
                free_remainder=str(r-c**2))


def run():
    return dict(weighted_matching=match_weight(),formal_X=formal_channels(),two_fields=stars(),three_fields=quantitative(),
                explicit_open_cube=open_basis())


if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2,default=str))


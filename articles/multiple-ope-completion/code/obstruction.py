"""Exact finite tests for the bilinear completion obstruction.

Every field below has two DIFFERENT ordinary flavour labels. No colour
space of fractional dimension is allocated. The Wick graph polynomial
and the reduction forced by charge Ward identities are evaluated separately.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations, combinations, product
from math import prod, factorial
from functools import lru_cache
import sympy as sp

N = sp.Symbol("N", real=True)


def matchings(slots):
    if not slots:
        yield ()
        return
    a = slots[0]
    for j, b in enumerate(slots[1:], 1):
        for tail in matchings(slots[1:j] + slots[j+1:]):
            yield ((a, b),) + tail


def components(vertices, edges):
    p = list(range(vertices))
    def root(a):
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a
    for a, b in edges:
        p[root(a)] = root(b)
    return len({root(i) for i in range(vertices)})


def matching_matrix(r):
    a = list(matchings(tuple(range(2*r))))
    return a, sp.Matrix([[N**components(2*r, p+q) for p in a] for q in a])


def remove_edge(m, label):
    for e in m:
        if label in e:
            return (e[1] if e[0] == label else e[0]), tuple(t for t in m if t != e)
    raise ValueError("missing flavour")


def ward_power(m, n):
    """Delete common edges and shorten open paths using two local fusions."""
    if not m:
        assert not n
        return 0
    a = m[0][0]
    b, u = remove_edge(m, a)
    c, v = remove_edge(n, a)
    if b == c:
        return 1 + ward_power(u, v)
    d, u0 = remove_edge(u, c)
    return ward_power(u0 + ((b, d),), v)


def permutation_sign(p):
    return (-1)**sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p)))


def qword(sigma):
    m = len(sigma)
    return tuple((i, m+sigma[i], i) for i in range(m))


def geometric_wick(left, right, n, d, side=F(7, 24), mirror=F(25, 24)):
    """Equal times +/- 1/2. Spatial vertices form an equilateral triangle.

    Slot (a,b,j) means B_ab at vertex j. For this distance table the
    separation between reflected copies of the same vertex is 1.
    """
    assert mirror**2 == 1 + side**2
    sites = [(1, k, a, b) for a,b,k in left] + [(-1,k,a,b) for a,b,k in right]
    by = defaultdict(list)
    for i, (_, _, a, b) in enumerate(sites):
        assert a != b
        by[a].append(i)
        by[b].append(i)
    for ls in by.values():
        if len(ls) % 2:
            return F(0)
    total = F(0)
    for choice in product(*(matchings(tuple(ls)) for ls in by.values())):
        edges = sum(choice, ())
        weight = n**components(len(sites), edges)
        for i, j in edges:
            t, k, *_ = sites[i]
            s, l, *_ = sites[j]
            if t == s:
                assert k != l
                dist = side
            else:
                dist = F(1) if k == l else mirror
            weight *= dist**(2-d)
        total += weight
    return total


def search_finite(n=F(3, 2)):
    ps = list(permutations(range(3)))
    words = [qword(s) for s in ps]
    sign = sp.Matrix([permutation_sign(s) for s in ps])
    out = {}
    for d in (3, 4):
        g = sp.Matrix([[geometric_wick(a,b,n,d) for a in words] for b in words])
        q = F(24,25)**(d-2)
        eigen = n**3 - 3*n**2*q**2 + 2*n*q**3
        symm, std = n**3+3*n**2*q**2+2*n*q**3, n**3-n*q**3
        assert g*sign == eigen*sign and eigen < 0
        assert g.eigenvals() == {sp.Rational(eigen):1,sp.Rational(symm):1,sp.Rational(std):4}
        mins = []
        for k in range(1, 7):
            minors = [g.extract(I,I).det() for I in combinations(range(6), k)]
            mins.append(min(minors))
        # A mixed 2+3 block. The repeated flavour 4 on the triple makes
        # the five-point off-diagonal element nonzero.
        U = ((0,1,0),(2,3,1))
        V = ((0,4,0),(1,4,2),(2,3,1))
        mtx = sp.Matrix([[geometric_wick(w,z,n,d) for w in (U,V)] for z in (U,V)])
        assert mtx[0,1] and mtx[0,0] > 0 and mtx.det() > 0
        assert mtx[0,1] == n**2 * F(7,24)**(2-d) * q
        out[d] = dict(q=str(q),matrix=[[str(t) for t in row] for row in g.tolist()],
                      sign=list(map(int,sign)),eigen_sign=str(eigen),eigen_trivial=str(symm),
                      eigen_standard=str(std),norm_square_signed_sum=str(6*eigen),
                      smallest_principal_minor_by_size=list(map(str,mins)),
                      first_negative_principal_minor_size=next(i+1 for i,k in enumerate(mins) if k<0),
                      gram_2plus3=[[str(x) for x in row] for row in mtx.tolist()],
                      gram_2plus3_det=str(mtx.det()))
    return out


def lattice_search():
    """First Pythagorean shape with negative alternating witness in d=3 and 4.

    Order by hypotenuse, then shorter leg. Also find the smallest denominator
    for a strict colour parameter between 1 and 2 in this family.
    """
    result = []
    for den in range(2, 13):
        for num in range(den+1,2*den):
            n=F(num,den)
            if n.denominator != den: continue
            for hyp in range(2, 301):
                good=False
                for a in range(1,hyp):
                    b2=hyp*hyp-a*a
                    from math import isqrt
                    b=isqrt(b2)
                    if a>b or b*b!=b2: continue
                    q=F(b,hyp)
                    alt=lambda v: n**3-3*n*n*v*v+2*n*v**3
                    if alt(q)<0 and alt(q*q)<0:
                        result.append((str(n), a,b,hyp,str(alt(q)),str(alt(q*q))))
                        good=True
                        break
                if good: break
    assert result[0][:4] == ('3/2',7,24,25)
    return result


def finite_algebra_search():
    """Three-dimensional unital symmetric Frobenius tensors, no CFT claim."""
    results = dict(tensors=0,pass_mixed=0,first_nonassociative=None)
    for a,b,c,d in product(range(-2,3), repeat=4):
        l1=sp.Matrix([[0,1,0],[1,a,b],[0,b,c]])
        l2=sp.Matrix([[0,0,1],[0,b,c],[1,c,d]])
        results["tensors"]+=1
        defect=1+a*c+b*d-b*b-c*c
        comm = l1*l2-l2*l1
        assert comm[1,2] == defect
        assert (comm == sp.zeros(3)) == (defect==0)
        if defect==0:
            results["pass_mixed"]+=1
        elif results["first_nonassociative"] is None:
            results["first_nonassociative"]=[a,b,c,d,defect]
    return results


def run():
    out = {}
    for r in range(1,5):
        mm=list(matchings(tuple(range(2*r))))
        count=0
        for a in mm:
            for b in mm:
                assert ward_power(a,b)==components(2*r,a+b)
                count+=1
        out["matching_pairs_checked_r"+str(r)]=count
    for r in (2,3):
        _,g=matching_matrix(r)
        out["characteristic_gram_r"+str(r)]=str(sp.factor(g.charpoly().as_expr()))
    for m in range(2,8):
        coeff=[0]*(m+1)
        first = tuple((i,i+m) for i in range(m))
        for p in permutations(range(m)):
            second=tuple((i,p[i]+m) for i in range(m))
            coeff[ward_power(first,second)]+=permutation_sign(p)
        x=sum(a*N**j for j,a in enumerate(coeff))
        assert sp.expand(x-prod(N-i for i in range(m)))==0
        out["signed_gram_polynomial_m"+str(m)]=str(sp.factor(x))
    out["finite_geometry"]=search_finite()
    out["pythagorean_search"]=lattice_search()
    out["finite_algebra"]=finite_algebra_search()
    return out


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))


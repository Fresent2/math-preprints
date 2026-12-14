"""Determinant and Pfaffian tests by labelled graph enumeration, no floating point."""
from fractions import Fraction as F
from math import factorial as fac, prod
from itertools import permutations
from collections import Counter


def sign(p):
    return (-1)**sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))


def matchings(points):
    if not points:
        yield ()
        return
    for j in range(1,len(points)):
        for q in matchings(points[1:j]+points[j+1:]):
            yield ((points[0],points[j]),)+q


def pfsign(q):
    return sign([x for pair in q for x in pair])


def mates(q):
    result = [None]*(2*len(q))
    for i,j in q:
        result[i]=(j,1)
        result[j]=(i,-1)
    return result


# Complexification of a quaternionic corner acting on C^2.
# The real structure is J conjugation followed by ordinary conjugation.
id2=(1,0,0,1)
q2=(1,0,0,0)
b=(0,1,0,0)
c=(0,0,-1,0)   # real-structure image of b
J=(0,1,-1,0)


def matmul(A,B):
    a,b,c,d=A
    e,f,g,h=B
    return (a*e+b*g, a*f+b*h,c*e+d*g,c*f+d*h)


def neg(B): return tuple(-a for a in B)


def transpose(A):
    # Complex linear extension of the quaternion involution.
    a,b,c,d=A
    return (d,-b,-c,a)


def quaternion_overlay(P,Q):
    # Direct computation of oriented cyclic traces. Vertex numbering fixes
    # the starting point, with ket P first and bra Q second.
    graph=(mates(P),mates(Q))
    edges=(b,c)
    seen=set()
    factor=1
    loops=0
    for x in range(2*len(P)):
        if x in seen: continue
        y=x
        t=0
        path=id2
        while y not in seen:
            seen.add(y)
            y,sg=graph[t][y]
            A=edges[t]
            path=matmul(path, A if sg==1 else transpose(A))
            t=1-t
        assert y==x and t==0
        factor*=path[0]+path[3]
        loops+=1
    return factor,loops


def product_poly(roots):
    poly=[1]
    for root in roots:
        poly=[v-root*u for u,v in zip(poly+[0],[0]+poly)]
    return poly


def pfaff(m):
    P=tuple((j,j+1) for j in range(0,2*m,2))
    total=[0]*(m+1)
    for Q in matchings(tuple(range(2*m))):
        k,l=quaternion_overlay(P,Q)
        signed=k*pfsign(P)*pfsign(Q)
        assert signed==(-1)**(m-l)
        total[l]+=signed
    expected=product_poly(range(0,2*m,2))
    assert total==expected
    terms=prod(range(1,2*m,2))
    assert sum(map(abs,total))==terms
    return dict(m=m,terms=terms,coefficients=[s*terms for s in total])


def det(m):
    total=[0]*(m+1)
    for p in permutations(range(m)):
        visited=set()
        cycles=0
        for v in range(m):
            if v in visited: continue
            cycles+=1
            while v not in visited:
                visited.add(v)
                v=p[v]
        total[cycles]+=sign(p)
    assert total==product_poly(range(m))
    return dict(m=m,terms=fac(m),coefficients=[s*fac(m) for s in total])


def negative():
    m=3
    ps=list(matchings(tuple(range(2*m))))
    signs=[pfsign(P) for P in ps]
    def value(a,s=3):
        k,l=a
        return k*s**l
    gram=[[value(quaternion_overlay(P,Q)) for Q in ps] for P in ps]
    assert gram==[list(row) for row in zip(*gram)]
    gw=[sum(x*y for x,y in zip(row,signs)) for row in gram]
    assert gw==[-3*t for t in signs] and sum(x*y for x,y in zip(gw,signs))==-45
    # Real rank 3/2 and complex real trace 3 have the same alternating test.
    s=F(3,2)
    norm=fac(3)*s*(s-1)*(s-2)
    assert norm==-F(9,4)
    return dict(s3=dict(real_trace_on_H_projection=6,matchings=ps,signs=signs,
                        gram=gram,eigenvalue=-3,norm=-45),s_three_halves=str(norm))


def run():
    assert matmul(b,c)==neg(q2)
    assert transpose(b)==neg(b)
    assert matmul(matmul(J,b),neg(J))==c
    return dict(determinants=[det(i) for i in range(1,9)],
                pfaffians=[pfaff(i) for i in range(1,7)],exact_obstructions=negative())


if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))


"""Exact closed-set recursion when pivot minors do not split into linear factors."""
from itertools import combinations
import sympy as s
from rank_orbits import normalized

def polys(g):
    return tuple(p.as_expr() for p in g.polys)

def gb(q,X):
    return s.groebner(q,*X,domain=s.QQ)

def sat(q,X,f):
    a=s.Dummy("z")
    return tuple(p.as_expr() for p in gb(list(q)+[1-a*f],(a,)+X).polys
                 if not p.as_expr().has(a))

def bound(A,red):
    B=s.polys.matrices.DomainMatrix.from_Matrix(A)
    _,_,J=B.rref_den()
    k=len(J)
    if not k:return 0,s.Integer(1)
    _,_,I=B.extract(range(A.rows),J).transpose().rref_den()
    test=red(A.extract(I,J).det(method='domain-ge'))
    if test!=0:return k,test
    # The unconstrained rank still gives an upper bound. Specialization
    # can lower it. Exhaustively certify all larger minors on this branch.
    for d in range(k,0,-1):
        for ii in combinations(range(A.rows),d):
            for jj in combinations(range(A.cols),d):
                det=red(A.extract(ii,jj).det(method='domain-ge'))
                if det!=0:return d,det
    return 0,s.Integer(1)

def variety(blocks,X,trace=False):
    visited=set();out=set()
    def visit(q):
        g=gb(q,X)
        key=polys(g)
        if key in visited or 1 in key:return
        visited.add(key)
        # Removing powers and splitting reducible equations preserves
        # the set of complex points, and avoids thickened branches.
        for pol in g.polys:
            if pol.total_degree()<=1:continue
            factors=pol.factor_list()[1]
            if len(factors)>1 or factors[0][1]>1:
                for part,_ in factors:
                    visit(key+(part.as_expr(),))
                return
        def red(x):
            if not x or not x.free_symbols:return x
            return g.reduce(x)[1]
        variables=tuple(x for x in X if x==red(x))
        nonlinear=len(key)>len(X)-len(variables)
        R=[0,0,0];fs=set()
        for A,e in blocks:
            B=A.applyfunc(red)
            k,d=bound(B,red)
            for i,j in enumerate(e):R[i]+=k*j
            if k:
                assert d!=0
                fs.update(normalized(d,X))
        order=sorted(fs,key=lambda f:(s.Poly(f,*X).total_degree(),str(f)))
        exists=True
        if nonlinear:
            qq=key
            for f in order:
                qq=sat(qq,X,f)
                if 1 in qq:
                    exists=False
                    break
        if exists:out.add(tuple(R))
        if trace:print(len(visited),key,exists,R,len(fs),flush=True)
        for f in order:
            assert red(f)!=0
            visit(key+(f,))
    visit(())
    return out,len(visited)


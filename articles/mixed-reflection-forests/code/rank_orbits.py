"""Exact ranks by GL(Q) Jordan representatives, for the scalar + adjoint sectors.
"""
from collections import defaultdict,Counter
import sympy as s
from check_gt import gt,add,bracket,sparse_null,lift

def mat(obj):
    return {(i,j):w for i,j,w in obj['entries']}

def partitions(m,cap=None):
    if m==0:yield ()
    else:
        for d in range(min(m,cap or m),0,-1):
            for w in partitions(m-d,d):yield (d,)+w

def slices(z,items):
    n=z['N'];r=z['r'];m=n-2*r
    E,wt=gt(n,z['shape'])
    assert [list(a) for a in wt]==z['weights']
    assert len(items)==m*m
    D=[];U={}
    for rec in items:
        M=mat(rec)
        diffs={tuple(x-y for x,y in zip(wt[a][r:n-r],wt[b][r:n-r])) for a,b in M}
        assert len(diffs)==1
        d=next(iter(diffs))
        if not any(d):D.append(M)
        elif d.index(-1)==1+d.index(1):
            U[d.index(1)]=M
    assert len(D)==m and len(U)==m-1
    for p in partitions(m):
        stops={sum(p[:i])-1 for i in range(1,len(p)+1)}
        links=[k for k in range(m-1) if k not in stops]
        eq=defaultdict(dict)
        for k in links:
            for j,M in enumerate(D):
                for pos,t in bracket(M,E[r+k,r+k+1]).items():eq[k,pos][j]=t
        zz=sparse_null(eq.values(),m)
        assert len(zz)==len(p)
        yield p,[lift(D,[v.get(i,0) for i in range(m)]) for v in zz],add(*[(1,U[i]) for i in links])

def symbolic(ms,base):
    X=s.symbols('x:'+str(len(ms)))
    mats=add((s.Integer(1),base),*zip(X,ms))
    return X,mats

def pieces(M):
    cols=defaultdict(set);rows=defaultdict(set)
    for i,j in M:
        rows[i].add(j);cols[j].add(i)
    visited=set()
    for i in rows:
        if i in visited:continue
        I=set();J=set();stack=[i]
        while stack:
            a=stack.pop()
            if a in I:continue
            I.add(a)
            for b in rows[a]:
                if b not in J:
                    J.add(b);stack.extend(cols[b])
        visited|=I
        yield sorted(I),sorted(J)

def blocks(M,bot,top):
    for I,J in pieces(M):
        # Homogeneous maps have disjoint source and target occupation pairs
        u=len(bot.intersection(J));v=len(top.intersection(I))
        assert u in (0,len(J)) and v in (0,len(I))
        A=s.Matrix(len(I),len(J),lambda a,b:M.get((I[a],J[b]),0))
        yield A,(1,int(bool(u)),int(bool(v)))

def certificate(A,X):
    # A nonzero minor of maximum size certifies the generic rank.
    if not X:return A.rank(),s.Integer(1)
    # Keep a sparse square pivot submatrix.
    B=s.polys.matrices.DomainMatrix.from_Matrix(A)
    _,_,jj=B.rref_den()
    k=len(jj)
    if not k:return 0,s.Integer(1)
    _,_,ii=B.extract(range(A.rows),jj).transpose().rref_den()
    assert len(ii)==k
    det=A.extract(ii,jj).det(method='domain-ge')
    assert det!=0
    return k,det

def normalized(expr,X):
    if not X:return []
    poly=s.Poly(expr,*X,domain=s.QQ)
    out=[]
    for fac,_ in poly.factor_list()[1]:
        out.append(fac.monic().as_expr())
    return out

def tree(B,X,level=0,trace=False):
    # Generic point and full affine exceptional sets. Repeated strata
    # are harmless. Zero is included and removed after the test.
    R=[0,0,0];factors=set()
    for A,e in B:
        k,d=certificate(A,X)
        for i in range(3):R[i]+=k*e[i]
        if k:factors.update(normalized(d,X))
    out={tuple(R)}
    if trace:print('  '*level,X,R,sorted(factors,key=str),flush=True)
    for fac in sorted(factors,key=str):
        if s.Poly(fac,*X).total_degree()!=1:
            raise ArithmeticError((X,R,fac,'nonlinear divisor'))
        y=next(x for x in X if fac.has(x))
        val=-fac.subs(y,0)/fac.coeff(y)
        Y=tuple(x for x in X if x!=y)
        nxt=[(A.subs(y,val),e) for A,e in B]
        out.update(tree(nxt,Y,level+1,trace))
    return out

def orbit_ranks(z,items,trace=False):
    bot=set(z['bottom']);top=set(z['top'])
    out={}
    for p,T,L in slices(z,items):
        X,M=symbolic(T,L)
        bs=list(blocks(M,bot,top))
        if trace: print('slice',p,Counter(q.shape for q,e in bs),flush=True)
        if len(X)>=3:
            from rank_variety import variety
            R,nodes=variety(bs,X,trace=trace)
        else:
            R=tree(bs,X,trace=trace)
        R.discard((0,0,0))
        out['+'.join(map(str,p))]=[list(k) for k in sorted(R)]
    return out


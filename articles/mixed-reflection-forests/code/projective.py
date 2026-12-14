"""Ranks for two neighbouring low degrees, of dimensions one and two.
The bottom is a single irreducible colour and every nonzero direction injects
on it. Dilation fixes the scale between nonzero degrees. The remaining ratio
ranges over P1 and is handled by exact univariate Smith factors.
"""
from collections import Counter
import sympy as s
from sympy.matrices.normalforms import smith_normal_form
from check_gt import add,rank
from rank_orbits import mat,pieces

def line(A,B):
    x=s.Symbol('x')
    M=add((s.Integer(1),A),(x,B))
    generic=0
    factors=Counter();loss=Counter()
    for I,J in pieces(M):
        Z=s.Matrix(len(I),len(J),lambda a,b:M.get((I[a],J[b]),0))
        U=smith_normal_form(Z,domain=s.QQ.poly_ring(x))
        for i in range(min(U.shape)):
            if U[i,i]==0:continue
            generic+=1
            pol=s.Poly(U[i,i],x,domain=s.QQ).monic()
            if pol.degree():
                factors[str(s.factor(pol.as_expr()))]+=1
                for f,_ in pol.factor_list()[1]:loss[str(f.monic().as_expr())]+=1
    special={f:generic-k for f,k in sorted(loss.items())}
    return dict(generic=generic,finite_ranks=special,cyclic_factors=dict(factors),
                attainable=sorted(set(special.values())|{generic}))

def classify(z):
    assert z['N']==5 and z['r']==2 and z['shape']==[3,3,2,1]
    sol=z['solutions']['-1/2']
    U,=map(mat,sol['3']);V,W=map(mat,sol['4'])
    # The parameter x is the ratio of the last two coefficients.
    out={}
    for key,A in [('degree4',{}),('degree3_and_4',U)]:
        b=line(add((1,A),(1,V)),W)
        b['infinity']=rank(add((1,A),(1,W)))
        b['attainable']=sorted(set(b['attainable'])|{b['infinity']})
        out[key]=b
    out['degree3']=rank(U)
    out['all_ranks']=sorted(set(out['degree4']['attainable']+out['degree3_and_4']['attainable']+[0,2,rank(U)]))
    return out


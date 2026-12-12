#!/usr/bin/env python3
"""Independent raw unbraided checks of inverse-affinization proof inputs."""
from itertools import product
import json
import sympy as s

u,v,q,alpha=s.symbols('u v q alpha')
omega=q-1/q

def Rq(n,par):
    E={}
    for i,j in product(range(n),repeat=2):
        a=s.zeros(n); a[i,j]=1; E[i,j]=a
    R=s.zeros(n*n)
    for i,j in product(range(n),repeat=2):
        R += par**int(i==j)*s.kronecker_product(E[i,i],E[j,j])
        if i<j:
            R += (par-1/par)*s.kronecker_product(E[i,j],E[j,i])
    return R

def raw_unbraided(Ku,Kv):
    n=Ku.rows
    P=s.zeros(n*n)
    for i,j in product(range(n),repeat=2):P[j*n+i,i*n+j]=1
    rq=Rq(n,q); ri=Rq(n,1/q)
    R=lambda z:rq-z*P*ri*P
    R21=lambda z:P*R(z)*P
    U=s.kronecker_product(Ku,s.eye(n))
    V=s.kronecker_product(s.eye(n),Kv)
    return R21(u/v)*U*R(u*v)*V-V*R21(u*v)*U*R(u/v)

def zero(M):return all(s.cancel(x)==0 for x in M)

def obstruction_checks():
    h=lambda z:z-1/z
    a=lambda z:(alpha-1/z)/(alpha-z)
    O=alpha*omega*(u*u-1)*(v*v-1)*(u-v)*(u*v-1)/(u*v*v*(u-alpha)*(v-alpha))
    cases=[]
    for cut,edge,entry,sgn in [(1,(1,2),(1,6),1),(1,(2,1),(2,3),1),
                                (2,(0,1),(2,7),-1),(2,(1,0),(5,6),-1)]:
        Ku=s.diag(*(1 if i<cut else a(u) for i in range(3)))
        Kv=Ku.subs(u,v)
        Ku[edge]=(h(u) if cut==2 else a(u)*h(u))
        Kv[edge]=(h(v) if cut==2 else a(v)*h(v))
        D=raw_unbraided(Ku,Kv)
        assert s.cancel(D[entry]-sgn*O)==0
        for av in (1,-1):
            assert s.cancel(D[entry].subs(alpha,av))!=0
        assert zero(D.subs(alpha,0))
        cases.append({'cut':cut,'arrow_zero_based':edge,'tested_entry':entry,'sign':sgn})
    return cases

def compression_check():
    a0,a1,a2,a3,b0,b1,b2,b3,f,g,F,G=s.symbols('a0:4 b0:4 f g F G')
    Ku=s.diag(a0,a1,a2,a3); Kv=s.diag(b0,b1,b2,b3)
    Ku[0,1]=f;Kv[0,1]=F
    Ku[3,2]=g;Kv[3,2]=G # exits S={0,1,2}, with no return arrow.
    D=raw_unbraided(Ku,Kv)
    index=[4*i+j for i,j in product(range(3),repeat=2)]
    compressed=D.extract(index,index)
    direct=raw_unbraided(Ku[:3,:3],Kv[:3,:3])
    assert zero(compressed-direct)
    # Negative control: bidirectional external edge permits leave-and-return.
    Ku[2,3]=1;Kv[2,3]=1
    D=raw_unbraided(Ku,Kv)
    diff=(D.extract(index,index)-direct).applyfunc(s.factor)
    bad=[(i,j,str(x)) for i,row in enumerate(diff.tolist()) for j,x in enumerate(row) if x!=0]
    assert bad
    return {'oneway_compression_entries':81,'bidirectional_negative_nonzero':len(bad),'negative_first':bad[0]}

def mixed_support_check():
    au,bu,cu,du,av,bv,cv,dv=s.symbols('au bu cu du av bv cv dv')
    Ku=s.Matrix([[au,u,0,0],[0,bu,0,0],[0,0,cu,1],[0,0,1,du]])
    Kv=s.Matrix([[av,v,0,0],[0,bv,0,0],[0,0,cv,1],[0,0,1,dv]])
    D=raw_unbraided(Ku,Kv)
    def e(i,j,k,l):return D[4*(i-1)+j-1,4*(k-1)+l-1]
    # Extract the five polynomials directly from original-R residual entries.
    F1=-v/omega*e(1,1,2,1)
    F2=-v/omega*e(1,2,2,2)
    F3=-v/omega*e(1,3,3,2)
    F4=-v/omega*e(1,3,4,1)
    F5=v/omega*e(3,3,4,3)
    lhs=(u*v-1)*F1+v*(u-v)*F2+u*(v*v-1)*(v*F3-F4-u*v*F5)
    rhs=v*(u-v)*(u*v-1)*(v*v-1)*(au-u*u*du)
    assert s.cancel(lhs-rhs)==0
    obstruction=s.cancel(e(1,4,4,1).subs({au:u*u*du,av:v*v*dv}))
    assert s.cancel(obstruction-omega*u*(u-v))==0
    return {'five_entry_combination':True,'final_obstruction':str(s.factor(obstruction)),
            'arbitrary_diagonal_symbols':8}

if __name__=='__main__':
    print(json.dumps({'sympy':s.__version__,'three_index_obstructions':obstruction_checks(),
                      'principal_compression':compression_check(),
                      'mixed_support':mixed_support_check()},indent=2))

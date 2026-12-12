#!/usr/bin/env python3
"""Independent original-R verification of the bidirectional local proof.

The raw unbraided R is built from matrix units in independent_theorem_audit.py.
No braided-matrix code or residual function from the necessity agent is used.
"""
import json
import sympy as s
from independent_theorem_audit import raw_unbraided,u,v,q,omega,zero

beta,gamma,B,C,t,r,eu,ev=s.symbols('beta gamma B C t r eu ev')
L=lambda z,b=beta,c=gamma:(b*z*z+c*z)/(z*z-1)
R=lambda z,b=beta,c=gamma:(b+c*z)/(z*z-1)

def e(M,ix,n):
    i,j,k,l=ix
    return M[n*(i-1)+j-1,n*(k-1)+l-1]

def pair_certificate():
    au,du,av,dv=s.symbols('au du av dv')
    D=raw_unbraided(s.Matrix([[au,1],[1,du]]),s.Matrix([[av,1],[1,dv]]))
    F=s.cancel(v/omega*e(D,(1,1,2,1),2))
    G=s.cancel(-v/omega*e(D,(1,2,2,2),2))
    assert s.cancel(F-G-u*(v*v-1)*(au-du-av+dv))==0
    K=s.Matrix([[L(u),1],[1,R(u)]])
    assert zero(raw_unbraided(K,K.subs(u,v)))
    return {'arbitrary_diagonal_values':4,'difference_certificate':True,'full_entries':16}

def nested_certificate():
    K=s.Matrix([[L(u),0,0,1],[0,L(u,B,C),t,0],[0,t,R(u,B,C),0],[1,0,0,R(u)]])
    D=raw_unbraided(K,K.subs(u,v))
    target=omega*u*(u-v)*(u*v-1)/(v*(u*u-1)*(v*v-1))*((B-beta)*(u+v)+(C-gamma)*(u*v+1))
    assert s.cancel(e(D,(1,2,2,4),4)-target)==0
    Dc=D.subs({B:beta,C:gamma}).applyfunc(s.factor)
    nz=[x for x in Dc if x!=0]
    assert len(nz)==8
    assert zero(Dc.subs(t,1))
    assert zero(Dc.subs(t,-1))
    assert s.cancel(e(Dc,(1,2,2,1),4)-omega*u*(u-v)*(t*t-1))==0
    return {'parameter_rigidity':True,'full_entries':256,'nonzero_before_t_constraint':8,'t_plus_minus_one':True}

def spectator_certificates():
    records=[]
    specs=[('prefix',(1,2),0,L(u)+r*u,r*r-gamma*r-1,(1,2,3,1),
            omega*(u*v-1)*(eu-L(u)-u/v*(ev-L(v)))),
           ('middle',(0,2),1,R(u)+r,r*r-beta*r-1,(1,2,2,3),
            -omega*u*(u*v-1)/v*(eu-R(u)-ev+R(v))),
           ('suffix',(0,1),2,R(u)+r/u,r*r+gamma*r-1,(1,3,3,2),
            -omega*u*(u*v-1)/v*(eu-R(u)-v/u*(ev-R(v))))]
    for name,edge,k,fun,constraint,ix,linear in specs:
        Ku=s.zeros(3);Kv=s.zeros(3);i,j=edge
        Ku[i,i]=L(u);Ku[j,j]=R(u);Ku[k,k]=eu
        Ku[i,j]=Ku[j,i]=1
        Kv=Ku.subs({u:v,eu:ev})
        D=raw_unbraided(Ku,Kv)
        assert s.cancel(e(D,ix,3)-linear)==0
        E=D.subs({eu:fun,ev:fun.subs(u,v)})
        for entry in E:
            numerator=s.fraction(s.cancel(entry))[0]
            assert s.rem(numerator,constraint,r)==0
        records.append({'position':name,'linear_identity':True,'polynomial_constraint':str(constraint),'all_entries_checked':81})
    return records

if __name__=='__main__':
    print(json.dumps({'sympy':s.__version__,'R_construction':'original matrix-unit unbraided RV R',
                      'pair':pair_certificate(),'nested_pairs':nested_certificate(),
                      'spectators':spectator_certificates()},indent=2))

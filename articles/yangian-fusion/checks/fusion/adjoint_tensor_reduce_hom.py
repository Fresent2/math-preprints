#!/usr/bin/env python3
"""Reduce the full adjoint Hom coefficient system to seven readable equations."""
from pathlib import Path
import json,sympy as sp


def main():
 p=Path(__file__).with_name('adjoint_tensor_hom_certificate.json');data=json.loads(p.read_text());s=sp.symbols('s')
 M=sp.Matrix([[sp.sympify(x) for x in row] for row in data['system_rows']])
 ids=[i for i in range(M.rows) if all(not x.has(s) for x in M[i,:])]
 const=M[ids,:];pivrows=const.T.rref()[1];chosen=[ids[i] for i in pivrows];C=M[chosen,:]
 red,pivcols=C.rref();assert len(pivcols)==4
 change=C[:,pivcols].inv();assert change*C==red
 J=sp.Matrix.hstack(*C.nullspace());Q=M*J
 # Free coordinates are (d,e,g,h), where (a,b,c,d,e,f,g,h)
 # = (rho_1,rho_27,rho_10,rho_10bar,Mff,Mfd,Mdf,Mdd).
 assert J==sp.Matrix([[-1,1,-sp.Rational(18,5),1],[sp.Rational(5,3),-sp.Rational(5,3),-2,1],[1,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,sp.Rational(9,5),0],[0,0,1,0],[0,0,0,1]])
 B=sp.Matrix([[5,-5,6*s+9,0],[0,-5*s,12,5*s],[0,5,4*s*s-22,5]])
 assert Q[4,:]==-8*B[0,:]
 assert Q[248,:]==3*B[1,:]
 assert (Q[0,:]+8*(s-2)*B[0,:]-12*B[2,:]).applyfunc(sp.expand)==sp.zeros(1,4)
 # Prove every original remaining row is a polynomial combination of B rows.
 combinations=[]
 for i in range(Q.rows):
  D,E,G,H=list(Q[i,:]);alpha=sp.cancel(D/5);ep=sp.expand(E+D);gp=sp.expand(G-alpha*(6*s+9))
  beta=sp.cancel((H-ep)/(10*s));gamma=sp.cancel((H+ep)/10)
  assert beta.is_polynomial(s) and gamma.is_polynomial(s)
  assert sp.expand(gp-12*beta-(4*s*s-22)*gamma)==0
  assert (sp.Matrix([[alpha,beta,gamma]])*B-Q[i,:]).applyfunc(sp.expand)==sp.zeros(1,4)
  combinations.append([str(alpha),str(beta),str(gamma)])
 # Universal polynomial solution with scalar parameter t=(h-e)/6.
 v=sp.Matrix([(s-3)*(s-1)*(s+1),(s+1)**2*(s+3),(s-1)*(s+1)*(s+3),(s-1)*(s+1)*(s+3),s**3-sp.Rational(11,2)*s-3,-sp.Rational(9,2)*s,-sp.Rational(5,2)*s,s**3-sp.Rational(11,2)*s+3])
 assert (M*v).applyfunc(sp.expand)==sp.zeros(M.rows,1)
 assert sp.expand(v[7]-v[4])==6
 minors=[sp.factor(B[:,cols].det()) for cols in [(0,1,3),(0,1,2)]]
 assert sp.gcd(*[sp.Poly(x,s) for x in minors]).degree()==0
 result={'variables':['a=rho1','b=rho27','c=rho10','d=rho10bar','e=Mff','f=Mfd','g=Mdf','h=Mdd'],'constant_relations':['a+d-e+18g/5-h=0','b-5d/3+5e/3+2g-h=0','c-d=0','f-9g/5=0'],'spectral_relations':['5(d-e)+3(2s+3)g=0','5s(h-e)+12g=0','5(e+h)+(4s²-22)g=0'],'constant_source_rows':chosen,'constant_row_change':[[str(x) for x in change.row(i)] for i in range(change.rows)],'free_coordinate_embedding':[[str(x) for x in J.row(i)] for i in range(J.rows)],'spectral_basis_matrix':[[str(x) for x in B.row(i)] for i in range(B.rows)],'all_row_polynomial_combinations':combinations,'solution_generator':[str(sp.factor(x)) for x in v],'normalization':'t=(h-e)/6','rank3_minors':[str(x) for x in minors]}
 Path(__file__).with_name('adjoint_tensor_reduced_hom.json').write_text(json.dumps(result,indent=2))
 print('PASS four constant coefficient relations and three spectral relations are exactly equivalent to all450 original equations')
 print('CONSTANT SOURCE ROWS',chosen)
 print('RANK-3 MINORS',minors)
 print('UNIVERSAL PARAMETER t=(h-e)/6; dimension1 for every s, no division by s')
 print('ALL REDUCED HOM CERTIFICATES PASSED')

if __name__=='__main__':main()

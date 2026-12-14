"""Four exact evaluations certify the polynomial (degree <= 3) of the grade-18 cluster.
A fifth evaluation is a separate check.  The gamma=1/2 certificate alone suffices
for generic splitting and does not need the degree bound.
"""
from shifted_second_order import *
import sympy as S
ws=[((1,0),(5,2),(5,2),(7,0)),((1,2),(5,0),(5,0),(7,2))]
g=S.Symbol('g');samples=[]
for a in [F(0),F(1,2),F(-1,2),F(1,3),F(1,5)]:
    calc=Laurent(a);M=matrix(calc,ws);samples.append((a,M));calc.clear()
    print('gamma',a,'matrix',M,flush=True)
assert set(groups(18,0,F(1,2))[F(594)])==set(ws)
poly=S.Matrix(2,2,lambda i,j:S.factor(S.interpolate([(a,M[i,j]) for a,M in samples[:4]],g)))
assert poly.subs(g,samples[4][0])==samples[4][1]
expected=S.diag(-S.Rational(16,3)*(148*g*g-511*g+2631),-S.Rational(16,3)*(148*g*g+511*g+2631))
assert poly==expected.applyfunc(S.factor)
print('polynomial',poly,flush=True)
print('difference',S.expand(poly[0,0]-poly[1,1]),flush=True)
print('exact discriminant at gamma=1/2',samples[1][1].trace()**2-4*samples[1][1].det(),flush=True)

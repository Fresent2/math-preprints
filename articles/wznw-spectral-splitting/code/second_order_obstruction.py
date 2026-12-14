"""Exact finite certificate that the charged second-order test cannot be universal.
The two distinct patterns have equal (C,S) and equal second-order polynomials.
Uses the two-body reduction theorem, no giant grade-78 matrix.
"""
from charged_pairwise import *
import sympy as S
A=(2,3,11,13,21,22);B=(1,6,7,17,18,23)
assert A!=B and all(sum(r**j for r in A)==sum(r**j for r in B) for j in range(1,6))
# Six F_{-1} spectators make the two patterns central.
ws=[tuple(sorted([(r,0) for r in I]+[(1,2)]*6)) for I in (A,B)]
assert moments(ws[0])==moments(ws[1]);assert all(sum(r for r,t in w)==78 and sum(1-t for r,t in w)==0 for w in ws)
print('grade 78 central patterns',ws,'moments',moments(ws[0]),flush=True)
xs=[]
for g in ([F(v) for v in __import__("sys").argv[1:]] or [F(0),F(1,2),F(-1,2),F(1,3),F(1,5)]):
 c=Pairwise(g);es=[c.value(w) for w in ws];assert es[0]==es[1],(g,es);xs.append((g,es[0]));print('gamma',g,'both E2',es[0],flush=True)
if len(xs)<4:raise SystemExit(0)
x=S.Symbol('g');p=S.factor(S.interpolate(xs[:4],x));assert all(p.subs(x,a)==v for a,v in xs[4:])
print('common polynomial',p,flush=True)

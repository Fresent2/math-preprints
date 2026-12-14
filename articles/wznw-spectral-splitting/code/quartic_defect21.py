"""Resolve the Stage VIII identically-vanishing odd comparison."""
from quartic_edge import coeff,F
import sympy as s
A=((3,0),(3,0),(3,2),(3,2));B=((6,0),(6,2));p=(5,1,1,1,1);q=(3,3,3)
g=s.symbols('g');d=s.symbols('d');target=9*(48*g*g-7837)/2
# Two-body degree bound: at fixed patterns the difference is affine in d
# and of degree <=3 in gamma. Four samples at two d determine it exactly.
for sg in (1,-1):
    polys=[]
    for n in (12,13):
        pts=[]
        for a in (F(0),F(1,3),F(1,2),F(2,3)):
            v=coeff(A,p,n,sg,a)-coeff(B,q,n,sg,a);pts.append((s.Rational(a),s.Rational(v)))
        pol=s.interpolate(pts,g)
        assert pol.subs(g,s.Rational(1,7))==coeff(A,p,n,sg,F(1,7))-coeff(B,q,n,sg,F(1,7))
        polys.append(pol)
    out=s.factor(polys[0]+(d-12)*(polys[1]-polys[0]));assert s.expand(out-target)==0
    print('sign',sg,'difference',out,'PASS all integral d>=12, |gamma|<1')

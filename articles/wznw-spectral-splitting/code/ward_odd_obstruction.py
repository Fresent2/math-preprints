"""Odd test obstruction, not a counterexample to full splitting at order u^2.
By the proved degree bounds the odd difference is linear+cubic in gamma,
with each coefficient affine in charged grade. The four evaluations suffice.
"""
from ward_edge_certificate import *
from neutral_schur import content
A=((3,0),(3,0),(3,2),(3,2));B=((6,0),(6,2))
pa=(5,1,1,1,1);pb=(3,3,3)
ca,sa=normalized_moments(A);cb,sb=normalized_moments(B)
ka,ta,ma=label(pa);kb,tb,mb=label(pb)
assert (ka,sa,4*ca+27*ta,ma)==(kb,sb,4*cb+27*tb,mb)
for sign in [1,-1]:
    for g in [F(1,2),F(1,3)]:
        p,m=Pairwise(g),Pairwise(-g)
        for d in [12,13]:
            a,b=word(A,d,sign),word(B,d,sign)
            v=p.value(a)-p.value(b)-m.value(a)+m.value(b)
            assert v==0
            print('sign',sign,'gamma',g,'d',d,'odd difference',v)
print('PASS: odd test identically zero on this mixed family; even coefficient not decided.')

"""Force nonzero (3,2) exchange and nonzero lowest scalar in the sigma channel."""
from fractions import Fraction as Q
from collections import defaultdict
from math import comb
from verify_quintic import (readpoly,bernstein,region,prove,FILE,S,ZERO,R,rt,check)
FUN=[23,-70,-33,32,32,32]
SOURCE=FILE.with_name('stress_3d.json')

def grouped(poly):
    # D=6/5+r, r=x/(1-x). Multiply by 6(D-1/2)(D+1).
    out=defaultdict(lambda:ZERO)
    specs=[(0,0,[S(Q(-3)),S(Q(3)),S(Q(6))]),
           (2,0,[ZERO,R,R]),(2,2,[ZERO,-4*R,8*R])]
    for h,j,c in specs:
        for (i,l,k),z in poly.items():
            for u in range(i+1):
                for p,y in enumerate(c):
                    for v in range(u+p+1):
                        f=comb(i,u)*comb(u+p,v)*h**(i-u)*j**l*Q(6,5)**(u+p-v)
                        out[v,0,k]+=z*y*f
    return out

def verify(file=SOURCE,verbose=True):
    D=readpoly(file,FUN)
    cases=[
        ("identity-2/5",region(D,Q(0),Q(0),-Q(2,5)),(0,0,5)),
        ("stress ground+36",region(D,Q(3),Q(2),36),(0,0,5)),
        ("all scalar ground pairs",grouped(D),(7,0,5)),
        ("j=0 E>=5",region(D,Q(5),Q(0),0,True),(5,0,5)),
        ("j=2 E>=19/4",region(D,Q(19,4),Q(2),0,True),(5,0,5)),
        ("j>=4 E>=j+1",region(D,Q(5),Q(4),0,True,True),(5,4,5))]
    stats={}
    for name,raw,degs in cases:
        result=prove(bernstein(raw,degs,Q(1,2),Q(1,20)),degs)
        stats[name]=result
        if verbose:print(name,"leaves,entries,zeros,depth:",result,flush=True)
    # Diagonal d_s^3-8 d_s on the identity and all radial states.
    # A=sqrt(2)E-q, B=(q-A)/2, C=7A/4-q/4.
    # P=A^3-3A^2/2+(3q/2-25/4)A-q/4.
    # For E>=3, q in [1,11/10], A>31/10, increasing in A and q.
    def P(A,q):return A**3-Q(3,2)*A**2+(Q(3,2)*q-Q(25,4))*A-q/4
    check(2*3**2>(Q(31,10)+Q(11,10))**2 and P(Q(31,10),1)>0,"large energies")
    check(8-Q(21,10)*Q(31,10)>Q(7,5),"identity")
    check(2*Q(6,5)**2>Q(11,10)**2 and 2*Q(8,5)**2<Q(23,10)**2,"A in (0,13/10)")
    check(Q(3,2)*Q(13,10)**2 + Q(19,4)*Q(13,10)+Q(11,40)<9,"scalar bound")
    if verbose:print("EXACT sigma nonvanishing certificates PASS")
    return stats
if __name__=="__main__":verify()


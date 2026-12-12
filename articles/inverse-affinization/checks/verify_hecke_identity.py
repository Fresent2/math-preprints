#!/usr/bin/env python3
"""Free-algebra certificate for the universal affinization residual.

The only rewrite used is T*T = 1 + omega*T.  No reflection relation,
quadratic relation for M, dimension, or representation is assumed while
checking the main expansion.  Scalar specializations are checked afterwards.
"""
from functools import lru_cache
import json
import sympy as s

x,y,omega,su,sv,u,v,alpha,beta=s.symbols('x y omega su sv u v alpha beta')

def clean(poly):
    return {word:s.expand(c) for word,c in poly.items() if s.expand(c)!=0}

def add(*polys):
    result={}
    for poly in polys:
        for word,c in poly.items(): result[word]=result.get(word,0)+c
    return clean(result)

def scale(c,poly):
    return clean({word:c*a for word,a in poly.items()})

@lru_cache(None)
def reduce_word(word):
    for i in range(len(word)-1):
        if word[i:i+2]==('T','T'):
            return add(reduce_word(word[:i]+word[i+2:]),
                       scale(omega,reduce_word(word[:i]+('T',)+word[i+2:])))
    return {word:s.Integer(1)}

def mul(a,b):
    result={}
    for wa,ca in a.items():
        for wb,cb in b.items():
            result=add(result,scale(ca*cb,reduce_word(wa+wb)))
    return clean(result)

def product(*polys):
    out={():s.Integer(1)}
    for poly in polys: out=mul(out,poly)
    return out

def main():
    tt={('T',):1}; mm={('M',):1}; ii={():1}
    bx=add(scale(1-x,tt),scale(omega*x,ii))
    by=add(scale(1-y,tt),scale(omega*y,ii))
    lu=add(mm,scale(su,ii));lv=add(mm,scale(sv,ii))
    actual=add(product(bx,lu,by,lv),scale(-1,product(lv,by,lu,bx)))
    cre=add(product(tt,mm,tt,mm),scale(-1,product(mm,tt,mm,tt)))
    comm2=add(product(tt,mm,mm),scale(-1,product(mm,mm,tt)))
    comm1=add(product(tt,mm),scale(-1,product(mm,tt)))
    target=add(scale((1-x)*(1-y),cre),scale(omega*y*(1-x),comm2),
               scale(omega*((y-x)*sv+(1-x*y)*su),comm1))
    difference=add(actual,scale(-1,target))
    assert not difference, difference
    hu=u-1/u;hv=v-1/v
    scalar=beta*y*(1-x)+(y-x)*sv+(1-x*y)*su
    subs={x:u/v,y:u*v,su:(alpha-beta*u)/hu,sv:(alpha-beta*v)/hv}
    assert s.cancel(scalar.subs(subs))==0
    nil=(y-x)*sv+(1-x*y)*su
    assert s.cancel(nil.subs({x:u/v,y:u*v,su:1/hu,sv:1/hv}))==0
    for a in [0,1,-1,s.I,-s.I]:
        assert s.cancel(scalar.subs(subs).subs({alpha:a,beta:1}))==0
    print(json.dumps({'sympy':s.__version__,
       'algebra':'free associative algebra in T,M modulo T^2=1+omega*T',
       'universal_residual_identity':True,'surviving_words':len(actual),
       'quadratic_scalar_cancellation':True,'idempotent_including_0_pm1_pmi':True,
       'square_zero_unipotent_cancellation':True,
       'matrix_representation_used':False},indent=2))

if __name__=='__main__': main()

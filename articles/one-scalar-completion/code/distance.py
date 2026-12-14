"""Exact polynomial verification of all fourth traces in the two-field theorem."""
from itertools import product
from math import prod
import sympy as S


def run():
    t,b=S.symbols('t b', real=True)
    z=S.Matrix([t/S.sqrt(2),t/S.sqrt(2),b])
    V=S.diag(1,-1,0)/S.sqrt(2)
    W=t*z*z.T
    elementary=[V,W]
    def reduce(a):
        # t=x^(1/4), b^2=1-t^2. Reduction is exact over Q(sqrt(2)).
        f=S.Poly(a.expand(),b,domain='EX')
        return S.expand(f.rem(S.Poly(b*b-1+t*t,b,domain='EX')).as_expr())
    def trace(word):
        return reduce(S.trace(prod((elementary[j] for j in word),start=S.eye(3))))
    assert reduce(z.dot(z))==1
    assert [trace(w) for w in product(range(2), repeat=2)]==[1,0,0,t*t]
    def center(i,j,k,l):
        return t**4*S.Rational(int(i==j and k==l)+int(i==l and j==k),2)
    actual={}
    distances={}
    for w in product(range(2), repeat=4):
        corrected=center(*w)-(t**4-S.Rational(1,2))*int(not any(w))
        value=trace(w)
        assert S.expand(corrected-value)==0
        actual[''.join('VW'[j] for j in w)]=str(value)
    x=S.Rational(3,4)
    for name,v in [('axis',(1,0)),('plus',(S.sqrt(2)/2,S.sqrt(2)/2)),
                   ('minus',(S.sqrt(2)/2,-S.sqrt(2)/2))]:
        diff=[S.expand((x-S.Rational(1,2))*prod(v[j]for j in w))for w in product(range(2),repeat=4)]
        d=[sum(map(abs,diff)),S.sqrt(sum(a*a for a in diff)),max(map(abs,diff))]
        assert d[1]==S.Rational(1,4)
        assert d[2]==(S.Rational(1,4)if name=='axis' else S.Rational(1,16))
        distances[name]=dict(difference=[str(a)for a in diff],norms_1_2_inf=list(map(str,d)))
    return dict(variables='t=x^(1/4), b^2=1-t^2',fourth_traces=actual,
                covariance=['1','t**2'],x_three_quarters=distances)


if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2))

"""An arithmetic and braid certificate for the whole orientation family.

This checks the short word equalities and all classical polynomials for r=1.
The extension to arbitrary admissible powers is a proof in the two papers.
"""
from .witness427 import WORD as w
from .database import DB, ROOT, read_lines, evaluate, save
from .polynomials import serial
from .links import coordinates, bell_trace
from sympy import Matrix,eye,Symbol,Poly
import json


def check():
    j=next(x for x in read_lines(DB/'classical.jsonl') if x['name']=='12a_427')
    assert tuple(j['word'])==w and j['n']==5 and j['components']==1
    assert sum(1 if a>0 else -1 for a in w)==0
    assert len(coordinates(5,w)[1])==1
    steps=[w]
    a=w
    for n in (0,0,0,0,0,1,0,6):
        if n:
            assert abs(abs(a[n])-abs(a[n-1]))>1
            a=a[:n-1]+(a[n],a[n-1])+a[n+1:]
        else:
            a=a[1:]+a[:1]
        steps.append(a)
    mirrored=tuple(-x for x in w)
    assert a==tuple((5-abs(x))*(1 if x>0 else -1)for x in mirrored)
    inv=mirrored[::-1]
    for word in (w,mirrored,w[::-1],inv):
        p=evaluate(5,word)
        assert all(j[k]==serial(v) for k,v in p.items())
        assert bell_trace(5,word)==bell_trace(5,w)
    M=eye(5)
    for x in w:
        k=abs(x)-1
        m=eye(5)
        m[k:k+2,k:k+2]=Matrix([[2,-1],[1,0]])
        M=M*(m if x>0 else m.inv())
    L=Matrix([[1,-1,1,-1,1]])
    s=Matrix([1]*5)
    assert L*M==L and M*s==s and L.dot(s)==1
    p=Symbol('X')
    q=p**4-115*p**3+453*p**2-115*p+1
    assert M.charpoly(p).as_expr().expand()==((p-1)*q).expand()
    assert q.subs(p,1)==225
    assert ((p+1/p)**2-115*(p+1/p)+451-q/p**2).expand()==0
    h=p*p-115*p+451
    assert h.subs(p,2)>0 and h.subs(p,5)<0 and h.subs(p,115)>0
    z=json.loads((ROOT/'exact_certificates'/'M11_12a427.json').read_text('utf8'))
    assert z['word']==list(w)
    delta=[x-y for x,y in zip(z['exponents'],z['inverse_exponents'])]
    assert delta==[0,0,-7920,0,0,0,0,0,0,7920,0]
    for a in range(1,11):
        f=Poly(7920*(p**((9*a)%11)-p**((2*a)%11)),p)
        assert not f.rem(Poly(sum(p**i for i in range(11)),p)).is_zero
    return dict(word=w,operations=['rotate']*5+['commute1','rotate','commute6'],
                words=steps,half_twist_target=mirrored,inv=inv,
                classical={k:j[k]for k in 'AJHK'},dihedral_matrix=[[int(x)for x in v]for v in M.tolist()],
                fixed_complement_polynomial=str(q),base_determinant=225,
                max_cycle_length=720**5,delta=delta,all_nonzero_exponents_mod_11=True)


def main():
    result=check()
    save(ROOT/'exact_certificates'/'powers.json',result)
    print('Word conjugate to mirror. Four classical calculations agree. Determinant',result['base_determinant'])


if __name__=='__main__':
    main()


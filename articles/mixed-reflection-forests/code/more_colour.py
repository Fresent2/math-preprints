"""Independent tests of colour Smith reduction, including orders >1."""
from fractions import Fraction as Q
import sympy as s
from collections import Counter
from check_gt import gt,compress,bracket,add,rank,lift,compose
from sanity import eye,kron
from colours import solve
from smith_colour import compute
from catalog import DATA,load,dump,canonical
from cup_weights import dimension

def casimir(t):
    return sum(x*(x+len(t)-1-2*i) for i,x in enumerate(t))

def independent4():
    # The tensor product is multiplicity free. Powers of the cross Casimir
    # give a basis; one auxiliary diagonal equality tests its whole GL orbit.
    a=(4,4,2,2);b=(2,2,0,0)
    types=[(6,6,2,2),(6,5,3,2),(6,4,4,2),(5,5,3,3),(5,4,4,3),(4,4,4,4)]
    ev=[(casimir(t)-casimir(a)-casimir(b))//2 for t in types]
    assert len(set(ev))==len(ev)
    E,z=gt(4,a);F,y=gt(4,b)
    p=len(z);q=len(y);d=p*q
    A={(i,j):kron(M,eye(q),q) for (j,i),M in E.items()}
    B={(i,j):kron(eye(p),M,q) for (j,i),M in F.items()}
    O=add(*[(1,kron(E[i,j],F[j,i],q)) for i,j in E])
    U=[eye(d)]
    for i in range(6):U.append(compose(U[-1],O))
    # Distinct roots, annihilation and power traces certify the multiplicities.
    w=s.Symbol('w')
    poly=s.Poly(s.prod(w-b for b in ev),w)
    assert not add(*[(int(k),z) for k,z in zip(poly.all_coeffs()[::-1],U)])
    for i,T in enumerate(U[:-1]):
        assert sum(t for (a0,b0),t in T.items() if a0==b0)==sum(dimension(t)*c**i for t,c in zip(types,ev))
    def pair(T):
        lin=bracket(add((1,B[0,0]),(-1,A[0,0])),T)
        con=add(*[(e,compose(compose(X[0,k],T),Y[k,0])) for k in range(4)
                      for X,Y,e in [(B,A,1),(A,B,-1)]])
        return con,lin
    P,L=compress([pair(T) for T in U[:-1]])
    x=s.Symbol('x')
    v,=(2*P+x*L).nullspace()
    vals=[s.cancel(sum(t*c**j for j,t in enumerate(v))) for c in ev]
    den=s.lcm([t.as_numer_denom()[1] for t in vals])
    polys=[s.cancel(t*den) for t in vals]
    g=s.gcd_list(polys)
    reduced=[str(s.factor(s.Poly(s.cancel(t/g),x).monic().as_expr())) for t in polys]
    return dict(eigenvalues=ev,types=types,monic=reduced,A=P.tolist(),B=L.tolist())

def run(full=True):
    examples={}
    seen=set()
    for z in load(DATA/'jump_table.json')['cases']:
        n=z['N'];r=z['r'];L=tuple(z['shape'])+(0,)*(n-len(z['shape']))
        a,b=L[:r],L[-r:]
        if (a,b) in seen:continue
        seen.add((a,b))
        s0=compute(a,b)
        assert s0['dimension']==z['colour_full_rank'] and s0['degree']==z['colour_degree']
        assert {str(-Q(u,2)):j['rank'] for u,j in s0['drops'].items()}==z['colour_rank_drops']
    examples['distinct_primary_pairs']=len(seen)
    a=(4,3,2);b=(2,1,0)
    g=compute(a,b)
    direct=solve(a,b)
    assert {str(-Q(u,2)):j['rank'] for u,j in g['drops'].items()}==direct['rank_drops']
    examples['overlap3']=g
    if full:
        a=(4,4,2,2);b=(2,2,0,0)
        q=compute(a,b)
        p=independent4()
        assert [z['highest'] for z in q['components']]==p['types']
        assert [z['monic'][0] for z in q['components']]==p['monic']
        examples['rectangle4']=q
        examples['casimir4']=p
        examples['triple3']=compute((8,6,4),(4,2,0))
    return canonical(examples)

if __name__=='__main__':
    row=run()
    assert load(DATA/'smith_colour.json')==row
    print('Colour Smith recursion and independent order-two case MATCH')

"""Small exact witnesses, including a second proof of the tangent ranks."""
from __future__ import annotations
from functools import lru_cache
from itertools import product
import numpy as np
import sympy as s
from . import yb as y
from . import deformations as d
from .database import ROOT,save

DEST=ROOT/'exact_certificates'
P=17


@lru_cache(None)
def red(x):
    """Ring map Z[1/2, sqrt(2), i] -> F17 with sqrt(2)=6, i=4."""
    a=s.expand(x).subs({s.sqrt(2):s.Integer(6),s.I:s.Integer(4)},simultaneous=True)
    if not a.is_Rational:
        raise ValueError((x,a))
    return int(a.p)*pow(int(a.q),-1,P)%P


def matrix17(X):
    return np.array([red(x) for x in X],dtype=np.int64).reshape(X.rows,X.cols)


def minor(A):
    """Find and then recompute a nonzero minor. 0-based rows and columns."""
    M=A.copy()%P
    rp=list(range(len(M)))
    cp=[]
    for j in range(M.shape[1]):
        k=len(cp)
        avail=np.flatnonzero(M[k:,j])
        if not len(avail):continue
        l=k+int(avail[0])
        rp[k],rp[l]=rp[l],rp[k]
        M[[k,l]]=M[[l,k]]
        M[k]*=pow(int(M[k,j]),-1,P)
        M[k]%=P
        M[k+1:]-=M[k+1:,j:j+1]*M[k]
        M[k+1:]%=P
        cp.append(j)
    rows=rp[:len(cp)]
    m=A[np.ix_(rows,cp)]
    # Exact integer determinant, independent of modular elimination.
    value=int(s.Matrix(m.tolist()).det(method='domain-ge'))%P
    assert value
    return dict(rows=rows,columns=cp,det=value,size=len(cp))


def witness(R,extra):
    J=d.jacobian(R)
    O=d.tangent_orbit(R)
    H=O.row_join(y.columns(extra)) if extra else O
    assert y.exact_zero(J*H)
    lower=minor(matrix17(J))
    kernel=minor(matrix17(H))
    orbit=minor(matrix17(O))
    assert lower['size']+kernel['size']==J.cols
    return dict(linear=lower,parameters=kernel,orbit=orbit)


def mat(A):
    return [[str(s.simplify(x)) for x in row]for row in A.tolist()]


def small():
    entries={}
    for name,M in [('R3',y.example()),('symmetric',y.example(y.I,y.I)),
                   ('R3_twist',y.example(1,1,twist=True)),
                   ('Bell',y.bell()),
                   ('R4',y.glue(y.bell(),y.phased_flip([[1,1],[1,y.I]]),1,-1)),
                   ('R4_enhanced',y.glue(y.bell(),y.phased_flip([[1,1],[1,-1]]),1,-1))]:
        print(name,flush=True)
        assert y.verify(M)
        sig=y.signature(M)
        T=sig.pop('left')
        assert y.exact_zero(T-sig.pop('right'))
        assert y.exact_zero(y.comm(M,y.tensor(T,T)))
        t=y.transport_algebra(M)
        enh=y.enhancement_equations(M)
        if enh is not None:
            assert y.enhancement_check(M,enh['canonical'],enh['alpha'])
        projects=y.spectral_projectors(M)
        assert y.exact_zero(sum(projects.values(),s.zeros(M.rows))-s.eye(M.rows))
        assert all(y.exact_zero(M*p-a*p) and y.exact_zero(p*p-p) for a,p in projects.items())
        data=dict(matrix=mat(M),trace=str(s.simplify(s.trace(M))),
                partial_trace=mat(T),joint_dimension=len(t),
                spectrum={str(a):p.rank() for a,p in projects.items()},
                characteristic=str(s.prod((s.Symbol('x')-a)**p.rank()for a,p in projects.items())),
                signature={k:str(v)for k,v in sig.items()},
                crosses=y.markov_checks(M,2,[1,-1,1],enh['canonical'],enh['alpha']) if enh else None,
                enhancement=None if enh is None else dict(alpha=str(enh['alpha']),mu=mat(enh['canonical']),
                 equation_count=len(enh['equations']),free_before_commutator=len(enh['parameters'])))
        assert data['crosses'] is not False
        if y.dim(M)<=3:
            data['projectors']={str(k):mat(v)for k,v in projects.items()}
        entries[name]=data
    assert entries['R3']['spectrum']==entries['symmetric']['spectrum']
    assert entries['R4']['enhancement'] is None
    assert entries['R4_enhanced']['enhancement'] is not None
    assert y.exact_zero(y.example()**8-s.eye(9))
    save(DEST/'small.json',entries)


def tangents():
    checks=d.examples()
    assert [checks[k]['tangent'] for k in ('bell','qutrit','ordinary_sum','flip')]==[4,11,11,16]
    assert checks['flip_obstructed']['first_nonzero']==(0,6,'2')
    for k,M in [('bell',y.bell(real=True)),('qutrit',y.example(real=True)),
                ('ordinary_sum',y.example(1,1,real=True))]:
        print('rank',k,flush=True)
        extra=[] if k=='bell' else d.sector_tangents(M)
        v=witness(M,extra)
        assert v['linear']['size']==checks[k]['skew_real_rank']
        checks[k]['F17']=v
        checks[k]['real_model']=mat(M)
    save(DEST/'tangent.json',checks)


def gram_example(R,l=3):
    """Trace over one site of each pair of transport words."""
    b=y.dim(R)
    q=b**l
    t=y.ptr(R)[0,0]
    assert y.exact_zero(y.ptr(R)-t*s.eye(b))
    js=[]
    X=s.eye(q*b)
    for i in range(l,0,-1):
        X=y.clean(X*y.local(R,l+1,i))
        mats=[X[a::b,c::b] for a,c in product(range(b),repeat=2)]
        js.append(s.Matrix.vstack(*[x.H for x in mats])/s.sqrt(b))
    for i,J in enumerate(js):
        for j,H in enumerate(js):
            G=y.clean(J.H*H)
            c=1 if i==j else t*s.conjugate(t)/(b*b)
            assert y.exact_zero(G*G.H-c*s.eye(q))
    S=y.realign(R)
    lhs=s.trace((S*S.H)**2)/b**2
    assert s.simplify(lhs-abs(t)**2)<=0
    return dict(d=b,l=l,trace=str(t),lhs=str(s.simplify(lhs)),rank=S.rank())


def local_tests():
    gram=[gram_example(M)for M in [y.bell(),y.flip(2),s.eye(4),y.phased_flip([[1,y.I],[-1,1]])]]
    # Demonstrate both honest Jordan families and an incompatible resonance.
    J=s.Matrix([[s.Rational(1,2),1],[0,s.Rational(1,2)]])
    assert y.enhancement_check(s.eye(4),J)
    h=y.glue(s.eye(4),s.eye(1))
    mu=s.diag(J,1)
    assert y.enhancement_check(h,mu)
    core=y.enhancement_equations(h)
    assert core is not None
    for b in [(),(1,),(-1,),(1,2,-1,2),(1,-2,1,-2),(-1,2,-1,2,-1,2)]:
        assert y.invariant(h,3,b,mu)==y.invariant(h,3,b,core['canonical'])
    assert y.enhancement_equations(y.phased_flip([[1,1],[1,y.I]])) is None
    save(DEST/'gram.json',dict(tests=gram,Jordan=mat(mu),Jordan_base=mat(core['canonical'])))


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    small()
    tangents()
    local_tests()
    print('symbolic witnesses checked')

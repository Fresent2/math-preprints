"""Exact local orbit diagnostics for small algebraic matrices.

These functions are designed for explicit radicals, not generic symbolic
parameters or numerical input. They do not decide membership in an
unbounded union of twisted towers. The finite-orbit theorem in section 11
uses real quantifier elimination, which is not required here.
"""
from itertools import product, permutations
import sympy as s
from . import yb as y


def spectral_phases(A,B):
    """All z with spec(B)=z spec(A), including multiplicities.

    For unitary A,B these are necessarily phases. Only a shared rotation,
    not an arbitrary collection of pairwise ratios, is allowed.
    """
    if A.shape!=B.shape:
        return ()
    E,F=A.eigenvals(),B.eigenvals()
    if sum(E.values())!=A.rows or sum(F.values())!=B.rows or 0 in E:
        raise ValueError("complete nonzero unitary spectra required")
    a=next(iter(E))
    out=[]
    for b in F:
        if E[a]!=F[b]:
            continue
        z=s.simplify(b/a)
        unseen=F.copy()
        for v,k in E.items():
            w=next((u for u,t in unseen.items() if k==t and s.simplify(z*v-u)==0),None)
            if w is None:
                break
            del unseen[w]
        else:
            out.append(z)
    return tuple(out)


def contraction(R,pi):
    """Balanced scalar for a permutation of 4m legs, with the first m
    vertices R and the last m R*. Input j is joined to output pi[j].
    """
    d=y.dim(R)
    h=len(pi)
    if h==0 or h%4 or sorted(pi)!=list(range(h)):
        raise ValueError('expected a permutation of 4m legs with m positive')
    mats=(R,)*(h//4)+(R.H,)*(h//4)
    total=s.S.Zero
    for t in product(range(d),repeat=h):
        a=s.S.One
        for j,M in enumerate(mats):
            i=2*j
            a*=M[t[i]*d+t[i+1],t[pi[i]]*d+t[pi[i+1]]]
            if a==0: break
        total+=a
    return s.simplify(total)


def degree_two(R):
    return {p:contraction(R,p) for p in permutations(range(4))}


def local_lie(R):
    """Bases of the complexification, centre and derived algebra.

    For unitary R their complex dimensions are the real dimensions of
    the corresponding compact algebras. Returned vectors are not required
    to be skew-Hermitian.
    """
    d=y.dim(R)
    g=y.infinitesimal(R)
    brackets=[[y.comm(X,Y) for X in g] for Y in g]
    centre=[]
    constraints=s.Matrix.vstack(*(y.columns(row) for row in brackets))
    for coeff in constraints.nullspace():
        centre.append(y.clean(sum((z*X for z,X in zip(coeff,g)),s.zeros(d))))
    derived=[x.reshape(d,d) for x in
             y.columns([z for row in brackets for z in row]).columnspace()]
    if len(centre)+len(derived)!=len(g):
        raise ValueError('expected a reductive local Lie algebra for a unitary matrix')
    return g,centre,derived


def _trace_slice(A,E):
    d=E.rows
    return y.clean(y.ptr(y.tensor(E,s.eye(d))*A,1)/s.trace(E))


def grading(R):
    """Recover paired orthogonal degree projections and acting matrices
    for group type. Return None when the left coefficient algebra fails
    the commutativity test. Assumes an exact unitary braid solution.
    """
    d=y.dim(R)
    A=y.flip(d)*R
    if not y.leg_abelian(A):
        return None
    projections=[s.eye(d)]
    for C in y.schmidt_legs(A)[0]:
        parts=list(y.spectral_projectors(C).values())
        if len(parts)==1: continue
        refined=[]
        for P in projections:
            for Q in parts:
                E=y.clean(P*Q)
                if not y.exact_zero(E):
                    refined.append(E)
        projections=refined
        if len(projections)==d: break
    result=[(E,_trace_slice(A,E))for E in projections]
    assert y.exact_zero(sum((y.tensor(P,g)for P,g in result),s.zeros(d*d))-A)
    for P,g in result:
        assert y.exact_zero(P-P.H) and y.exact_zero(P*P-P)
        assert y.exact_zero(g.H*g-s.eye(d))
        for Q,h in result:
            assert any(y.exact_zero(g*h-k*g) and y.exact_zero(g*Q-W*g)
                       for W,k in result)
    return result


def tower_trace_obstruction(R,z=1):
    """Compare adjacent normalized traces of spectral projections.

    A nonzero discrepancy excludes a pure, locally realized twisted
    tower. A finite-order input is additionally subject to the algebraic
    integrality condition for zR. The caller must justify finite order.
    """
    d=y.dim(R)
    tests=[]
    for t,E in y.spectral_projectors(R).items():
        a=s.simplify(s.trace(y.ptr(E,1)*y.ptr(E,2))/d**3)
        b=s.simplify(s.trace(E)**2/d**4)
        tests.append((t,s.simplify(a-b)))
    S=s.simplify(z*s.trace(R))
    T=s.Symbol('T')
    f=s.Poly(s.minimal_polynomial(S/d,T),T,domain=s.QQ).monic()
    return dict(adjacent=tests,trace_polynomial=f.as_expr(),
                arithmetic_pass=all(c.q==1 for c in f.all_coeffs()))


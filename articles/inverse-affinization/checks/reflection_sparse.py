"""Independent exact Laurent-polynomial tensor engine.

Coefficients are integer Laurent polynomials in (q,u,v,alpha).
No reduced reflection identities are used to decide vanishing.
The spectral matrix is the polynomial scalar multiple
u(alpha-u) I + (u^2-1) A of I+F_alpha A.
"""
from itertools import product

ONE={(0,0,0,0):1}

def mon(q=0,u=0,v=0,a=0,c=1):
    return {(q,u,v,a):c} if c else {}

def add(p,r,c=1):
    out=p.copy()
    for ex,k in r.items():
        out[ex]=out.get(ex,0)+c*k
        if not out[ex]:del out[ex]
    return out

def mul(p,r):
    out={}
    for e,c in p.items():
        for f,d in r.items():
            x=tuple(e[k]+f[k] for k in range(4))
            out[x]=out.get(x,0)+c*d
    return {e:c for e,c in out.items() if c}

def push(out,ij,p):
    if p:
        value=add(out.get(ij,{}),p)
        if value:out[ij]=value
        elif ij in out:del out[ij]

def B(state,sign):
    out={}
    sw=add(ONE,mon(u=1,v=sign),-1)
    diag=add(mon(q=1),mon(q=-1,u=1,v=sign),-1)
    omega=add(mon(q=1),mon(q=-1),-1)
    stay_low=mul(omega,mon(u=1,v=sign))
    for (i,j),p in state.items():
        if i==j:
            push(out,(i,j),mul(diag,p))
        else:
            push(out,(j,i),mul(sw,p))
            push(out,(i,j),mul(stay_low if i<j else omega,p))
    return out

def K(state,n,cut,arrows,var):
    """cut and arrow endpoints are zero based; suffix indices >= cut."""
    out={}
    diagonal0=add(mon(**{var:1,'a':1}),mon(**{var:2}),-1)
    diagonal1=add(mon(**{var:1,'a':1}),ONE,-1)
    arrow=add(mon(**{var:2}),ONE,-1)
    for (i,j),p in state.items():
        push(out,(i,j),mul(p,diagonal0 if j<cut else diagonal1))
        if j in arrows:
            push(out,(i,arrows[j]),mul(p,arrow))
    return out

def residual_column(n,cut,arrows,i,j):
    start={(i,j):ONE}
    lhs=B(K(B(K(start,n,cut,arrows,'v'),1),n,cut,arrows,'u'),-1)
    rhs=K(B(K(B(start,-1),n,cut,arrows,'u'),1),n,cut,arrows,'v')
    for ij,p in rhs.items():push(lhs,ij,{e:-c for e,c in p.items()})
    return lhs

def full_residual(n,cut,arrows):
    return {(i,j):r for i,j in product(range(n),repeat=2)
            if (r:=residual_column(n,cut,arrows,i,j))}

def to_sympy(p,q,u,v,a):
    return sum(c*q**e[0]*u**e[1]*v**e[2]*a**e[3] for e,c in p.items())

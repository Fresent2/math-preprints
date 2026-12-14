"""Exact checks for the Lie-ball norm and the coherent-state reduction."""
import sympy as s

def jacobian_norm(d=3):
    z=s.Matrix(s.symbols('z:'+str(d)))
    b=s.Matrix(s.symbols('b:'+str(d)))
    o=s.zeros(d)
    I=s.eye(d)
    Q=(z.T*z)[0]
    q=(b.T*b)[0]
    N=1-2*(z.T*b)[0]+Q*q
    # R is the orthogonal part of the special conformal derivative.
    Rnum=N*(I-2*z*b.T)+2*(b-z*q)*(z-b*Q).T
    def zero(x):
        return all(s.expand(a)==0 for a in x)
    assert zero(Rnum*Rnum.T-N**2*I)
    assert zero(Rnum.xreplace({**{z[i]:b[i] for i in range(d)},**{b[i]:z[i] for i in range(d)}})-Rnum.T)
    assert zero((b-z*q).jacobian(b)*N-(b-z*q)*s.Matrix([N]).jacobian(b)-Rnum)
    for i in range(d):
        # L_i=2 z_i z.d_z-z^2 d_{z_i}-d_{b_i}.
        def L(f):
            return sum((2*z[i]*z[j]-Q*int(i==j))*s.diff(f,z[j]) for j in range(d))-s.diff(f,b[i])
        assert s.expand(L(N)-2*z[i]*N)==0
        M=I[:,i]*z.T-z*I[:,i].T
        assert zero(Rnum.applyfunc(L)-2*z[i]*Rnum+2*M*Rnum)
    return {'dimension':d,'orthogonal':True,'Hermitian':True,'jacobian':True,'parts':d}

def gauss_check():
    # Homogeneous coordinates (1,x,x^2) with quadratic form q(x)-a b.
    d=3
    z=s.Matrix(s.symbols('z:3'))
    b=s.Matrix(s.symbols('b:3'))
    Q=z.dot(z); q=b.dot(b)
    N=1-2*z.dot(b)+Q*q
    Rnum=N*(s.eye(d)-2*z*b.T)+2*(b-z*q)*(z-b*Q).T
    def translation(x):
        M=s.eye(d+2); M[1:-1,0]=x;M[-1,0]=x.dot(x);M[-1,1:-1]=2*x.T
        return M
    def special(x):
        M=s.eye(d+2); M[1:-1,-1]=-x;M[0,-1]=x.dot(x);M[0,1:-1]=-2*x.T
        return M
    w=(b-z*q)/N
    c=(z-b*Q)/N
    U=translation(-w); U[-1,0]=q/N
    V=special(-c); V[0,-1]=Q/N
    assert s.expand((b-z*q).dot(b-z*q)-q*N)==0
    assert s.expand((z-b*Q).dot(z-b*Q)-Q*N)==0
    out=((U*N)*special(z)*translation(b)*(V*N))
    mid=s.diag(N**3,Rnum*N,N)
    assert all(s.expand(x)==0 for x in out-mid)
    return {'Gauss_decomposition_d3':True}

def plane():
    a,b=s.symbols('a b',real=True)
    z=s.Matrix([a,s.I*b])
    w=z.conjugate()
    Q=z.dot(z)
    N=1-2*z.dot(w)+Q**2
    R=s.eye(2)-2*z*w.T+2*(w-z*Q)*(z-w*Q).T/N
    s1,s2=1-(a+b)**2,1-(a-b)**2
    assert s.expand(N-s1*s2)==0
    assert s.cancel(s.trace(R)-s2/s1-s1/s2)==0
    return {'plane_eigenvalues':True}

def radii():
    a,b,c=s.symbols('a b c',positive=True)
    R=[2*a*b/(a+b),2*(1-a)*c/(1-a+c),2/(1+b+c)]
    residual=s.factor(2-sum(R))
    H1,H2,H3=s.symbols('H1 H2 H3',positive=True)
    h=[H1,H2,H3]
    p={a:H1/(H1+H2),b:H1/H3,c:H2/H3}
    assert all(s.simplify(x.subs(p)-2*y/sum(h))==0 for x,y in zip(R,h))
    return {'twominussum':str(residual),'saturation':True}

def run():
    return [plane(),radii(),jacobian_norm(3),gauss_check()]

if __name__=='__main__': print(run())


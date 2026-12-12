"""Complete 2x2 coefficient conditions, uniform tensor formula, and examples."""
import sympy as s
from bcd_common import form, supported, reflection_residual, is_zero, first_witness


def coefficient(C,D,i,j,k,l,a,b,kappa):
    return ((b-kappa)*(C[i,l]*D[j,k]-D[i,l]*C[j,k])
            +a*(C[i,j]*D[k,l]-D[j,i]*C[l,k])
            -C[j,i]*D[k,l]+D[j,i]*C[k,l])


def arbitrary_reduction():
    a,b=s.symbols('a b')
    C=s.Matrix(2,2,s.symbols('x:4'));D=s.Matrix(2,2,s.symbols('y:4'))
    for eps in (1,-1):
        n=4;kappa=s.Rational(n,2)-eps
        X=supported(n,eps,C);Y=supported(n,eps,D)
        # u=(a+b)/2,v=(b-a)/2 makes a,b independent.
        res=reflection_residual(X,Y,(a+b)/2,(b-a)/2,eps)
        target=s.zeros(n*n)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    for l in range(2):
                        target[i*n+j,(k+2)*n+(l+2)]=b*(a-kappa)*coefficient(C,D,i,j,k,l,a,b,kappa)
        assert is_zero(res-target)
        print(f'PASS arbitrary 2x2 C,D: full matrix residual equals uniform quotient formula, eps={eps}')


def complete_conditions():
    u,v,kappa=s.symbols('u v kappa');a=u-v;b=u+v;d=(kappa-1)/2
    p,q,r,t,P,Q,R,T=s.symbols('p q r t P Q R T')
    variables=(p,q,r,t,P,Q,R,T)
    C=s.Matrix([[p,q+t],[q-t,r]]);D=s.Matrix([[P,Q+T],[Q-T,R]])
    F=lambda i,j,k,l:s.expand(coefficient(C,D,i,j,k,l,a,b,kappa))
    conditions=[p*R-r*P,p*Q-q*P,r*Q-q*R,
                (u-d)*t*P-(v-d)*T*p,
                (u-d)*t*Q-(v-d)*T*q,
                (u-d)*t*R-(v-d)*T*r]
    extracted=[F(0,1,1,0)/(b-kappa),
       (F(0,1,0,0)-F(0,0,0,1))/(4*(v-d)),
       (F(1,0,1,1)-F(1,1,1,0))/(4*(v-d)),
       (F(0,1,0,0)+F(0,0,0,1))/4,
       F(0,1,0,1)/4,
       -(F(1,0,1,1)+F(1,1,1,0))/4]
    assert all(s.cancel(x-y)==0 for x,y in zip(extracted,conditions))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    value=F(i,j,k,l);poly=s.Poly(value,*variables)
                    weights=[poly.coeff_monomial(p*R),poly.coeff_monomial(p*Q),
                             poly.coeff_monomial(r*Q),poly.coeff_monomial(t*P)/(u-d),
                             poly.coeff_monomial(t*Q)/(u-d),poly.coeff_monomial(t*R)/(u-d)]
                    assert s.cancel(value-sum(w*c for w,c in zip(weights,conditions)))==0
    print('PASS complete 2x2 classification certificate: six necessary conditions and all 16 entries in their linear span')


def uniform_pencil_identity():
    u,v,kappa=s.symbols('u v kappa');a=u-v;b=u+v;d=(kappa-1)/2
    for r in (2,3):
        S=s.zeros(r);A=s.zeros(r)
        for i in range(r):
            for j in range(i,r):S[i,j]=S[j,i]=s.Symbol(f's{i}{j}')
            for j in range(i+1,r):A[i,j]=s.Symbol(f'a{i}{j}');A[j,i]=-A[i,j]
        C=(u-d)*S+A;D=(v-d)*S+A
        all_H=[]
        for i in range(r):
            for j in range(r):
                for k in range(r):
                    for l in range(r):
                        H=S[i,l]*A[j,k]-A[i,l]*S[j,k]+S[i,j]*A[k,l]+A[i,j]*S[k,l]
                        assert s.expand(coefficient(C,D,i,j,k,l,a,b,kappa)-a*(b-kappa)*H)==0
                        all_H.append(s.expand(H))
        if r==2:assert all(z==0 for z in all_H)
        else:assert any(z!=0 for z in all_H)
        print(f'PASS uniform mixed-pencil identity for arbitrary symmetric S,skew A in support dimension {r}: {r**4} coefficients')


def candidates():
    u,v=s.symbols('u v');J=s.Matrix([[0,1],[-1,0]])
    cases=[(4,1,2),(5,1,2),(6,1,2),(4,-1,2),(6,-1,2),(8,-1,2),(5,1,1),(4,-1,1)]
    for n,eps,srank in cases:
        k=s.Rational(n,2)-eps;d=(k-1)/2
        S=s.diag(1,2 if srank==2 else 0)
        X=supported(n,eps,(u-d)*S+J);Y=supported(n,eps,(v-d)*S+J)
        assert X*Y==s.zeros(n) and X*X==s.zeros(n)
        assert is_zero(reflection_residual(X,Y,u,v,eps))
        assert X.subs(u,d).rank()==2
        print(f'PASS full cleared two-variable pencil residual N={n} eps={eps} leading rank={srank} center={d}')
    rho=s.symbols('rho');d=s.symbols('d')
    block=s.Matrix([[u-d,1],[-1,rho*(u-d)]])
    assert s.expand(block.det()-(1+rho*(u-d)**2))==0
    print('PASS pencil orbit-normal-form determinant 1+rho*(u-d)^2')


if __name__=='__main__':
    arbitrary_reduction();complete_conditions();uniform_pencil_identity();candidates()

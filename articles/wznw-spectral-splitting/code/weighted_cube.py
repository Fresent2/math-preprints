"""Analytic reductions for the weighted second-order sum W, exact symbolic checks."""
import sympy as S
from fractions import Fraction as F
from itertools import combinations
from neutral_schur import partitions,content,kappa,J

a,b,c,L,h,B,x,y,p,q,r=S.symbols('a b c L h B x y p q r',integer=True)
g=lambda a,b,c: -(a-b)**2*(2*c-a-b)**2/(2*(c-a)*(c-b))
T=lambda a,b,c:S.Rational(3,2)*(a*a+b*b+c*c-a*b-a*c-b*c)
Tw=lambda a,b,c: 2*(a**3+b**3+c**3)-S.Rational(3,2)*(a*a*b+a*a*c+a*b*b+a*c*c+b*b*c+b*c*c)+3*a*b*c
assert S.cancel((a+b)*g(a,b,c)+(a+c)*g(a,c,b)+(b+c)*g(b,c,a)+Tw(a,b,c))==0
# all coordinates a,b,c in half-integer convention for Tw
s0=2*B+h-2*L+1
Q=-s0*h*h*(2*B+h-S.Rational(1,2))+S.summation(Tw(B+h-L+S.Rational(1,2),B-L+S.Rational(1,2),c-L+S.Rational(1,2)),(c,0,L-1))-s0*S.summation((x**3-2*h*h*x)/(2*h),(x,B+1,B+h))+S.summation((x*x-h*h)**2/(2*h),(x,B+1,B+h))
P=S.factor(Q.subs({B:L+q-S.Rational(1,2),h:p-q}))
print('P',S.expand(P))
assert L not in P.free_symbols
# row sum: 1/2 sum_{x,y>=1,x+y>a} (2a+1-x-y)(x^3/y - x*y)
F3=lambda z:z*z*(z+1)**2/4
F4=lambda z:z*(z+1)*(2*z+1)*(3*z*z+3*z-1)/30
F1=lambda z:z*(z+1)/2
F2=lambda z:z*(z+1)*(2*z+1)/6
A=S.summation(S.cancel(((2*a+1-y)*(F3(a)-F3(a-y))-(F4(a)-F4(a-y)))/y),(y,1,a))
B1=S.summation(S.expand(y*((2*a+1-y)*(F1(a)-F1(a-y))-(F2(a)-F2(a-y)))),(y,1,a))
Rw=S.factor((A-B1)/2)
print('R',Rw)
Rp=S.expand(Rw.subs(a,p-S.Rational(1,2)))
Rm=-Rp.subs(p,-p)
print('Rplus',Rp,'Rminus',Rm)
print('Tw self',S.expand(Tw(p,q,p)))
# Evaluate charge-zero reduction with symbolic moments. For epsilon=+/-1,
# epsilon^2=sign(p)*epsilon, epsilon^3=epsilon. Let sign(p)=s_p.
# cubic sum over distinct = 1/6 sum_all Tw - 1/2 sum_{a,b} eps_a^2 eps_b Tw(a,a,b) + 1/3 sum_a eps_a^3 Tw(a,a,a).
# Tw(a,a,a)=0; term with M0=0 gives 1/2 M1^3 (since triple product coefficient 3/6)
# pair sum subtract sea spectators; combine cubic diagonal subtraction with exclusions using eps_a^2=(1-2 n_a^0)*eps_a.
# Actual pair effective kernel: P(p,q)-1/2*(Tw(p,p,q)+Tw(p,q,q)), due to cancellation of signs.
# explanation: ordered sum/2 of P - Tw(p,q,p)n_p^0-Tw(p,q,q)n_q^0; cubic correction -1/2 sum eps_p^2 eps_q Tw(p,p,q), symmetrize.
Pe=S.expand(P-(Tw(p,p,q)+Tw(p,q,q))/2)
print('Pair effective',Pe)
# linear correction from exclusion of p=q in pair sum: -1/2 eps_p^2 Pe(p,p); cubic Tw(p,p,p)=0.
print('Pair self/2',S.expand(Pe.subs(q,p)/2))
print('linear plus',S.expand(Rp-Pe.subs(q,p)/2))
print('linear minus',S.expand(Rm+Pe.subs(q,p)/2))
assert S.expand(Pe-(-S.Rational(43,120)*(p**4+q**4)-S.Rational(109,60)*(p**3*q+p*q**3)+S.Rational(77,20)*p*p*q*q+(p*p+q*q)/16-p*q/8+S.Rational(7,480)))==0
linear=S.Rational(161,1200)*p**5+S.Rational(109,1440)*p**3-S.Rational(613,57600)*p
assert S.expand(Rp-Pe.subs(q,p)/2-linear)==0
assert S.expand(Rm+Pe.subs(q,p)/2-linear)==0
assert S.expand(Rw-a*(a-1)*(966*a**3+1581*a*a+941*a+266)/7200)==0
j,p1,p2,p3,p4=S.symbols('j p1 p2 p3 p4')
M1=j;M2=2*p1;M3=3*p2+j/4;M5=5*p4+S.Rational(5,2)*p2+j/16
W=S.Rational(161,1200)*M5+S.Rational(109,1440)*M3-S.Rational(613,57600)*M1-S.Rational(109,60)*M1*M3+S.Rational(77,40)*M2**2-M1**2/16+M1**3/2
H4=M5/5-M3/6+S.Rational(7,240)*M1+4*M1*M3-3*M2**2
assert S.expand(H4-(j*j+12*j*p2-12*p1*p1+p4))==0
Z=-S.Rational(2,15)*(H4-j)-W/2
assert S.expand(Z-(-S.Rational(15,32)*p4-S.Rational(9,4)*p1**2+(S.Rational(9,8)*j-S.Rational(9,32))*p2-j**3/4+(j*j+j)/8))==0
print('PASS shifted-moment reductions W, H4, Z')
from quartic_certificate import coeff,mom
count=0
for n in range(11):
    for part in partitions(n):
        actual=coeff(part)[2];expected=W.subs({j:n,p1:mom(part,1),p2:mom(part,2),p4:mom(part,4)})
        assert actual==expected,(part,actual,expected)
        count+=1
print('PASS exact weighted W crosscheck through 10:',count,'partitions')

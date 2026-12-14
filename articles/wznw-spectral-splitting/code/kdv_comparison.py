"""Exact normalization and polynomial comparisons (not a proof of the fitted fourth jet)."""
import sympy as S
from fifth_fit import features
from fractions import Fraction as F
from fifth_moments import Neutral
q2,q3,q4,q5,q6,q7=S.symbols('Q2:8')
z=S.Symbol('z');beta=S.series(z/(2*S.sinh(z/2)),z,0,8).removeO().expand()
M=[None]+[S.factorial(s)*(q-beta.coeff(z,s+1)) for s,q in enumerate((q2,q3,q4,q5,q6,q7),1)]
n,k,t,v,w,y=S.symbols('j p1 p2 p3 p4 p5')
mu=5*M[4]/32+(24*M[1]-1)*M[2]/64
W=161*M[5]/1200-109*M[1]*M[3]/60+77*M[2]**2/40+M[1]**3/2-M[1]**2/16+109*M[3]/1440-613*M[1]/57600
assert S.expand(mu/72-(q2*q3+5*q5)/96)==0
assert S.expand(W/1296-(5*q2**3-109*q2*q4+77*q3**2+161*q6)/12960)==0
print('E1[2] =',S.expand(mu/72)); print('E1[3] =',S.expand(W/1296))
# M6 = 6p5 + 5p3 + 3p1/8, from differences of sixth powers at half-integers.
p=(n,k,t,v,w,y); ms=[n,2*k,3*t+n/4,4*v+k,5*w+S.Rational(5,2)*t+n/16,6*y+5*v+S.Rational(3,8)*k]
sub=S.solve([a-b for a,b in zip(ms,M[1:])],p,dict=True)[0]
coef=(S.Rational(-1169,23040),S.Rational(-967,384),S.Rational(433,6912),S.Rational(1247,384),S.Rational(5,16),S.Rational(-887,2304),S.Rational(2177,69120))
feat=[y,n*v,v,k*t,n*n*k,n*k,k];E4=S.expand(sum(a*b for a,b in zip(coef,feat)).subs(sub)/2592)
print('Candidate E1[4] =', E4)
assert S.expand(E4-(5*q2**2*q3/S.Integer(41472)-967*q2*q5/S.Integer(165888)+1247*q3*q4/S.Integer(497664)-1169*q7/S.Integer(497664)))==0
wc=[F(833,24576),F(-935,6144),F(425,12288),F(533,2048),F(5,256),F(-221,12288),F(3599,73728)]
D4=sum(a*b for a,b in zip(wc,feat)); T3=S.expand(6*D4+(5*v/S.Integer(8)+(6*n+1)*k/8)/8-k/24)
print('Candidate theta3/sqrt(2) =',T3)
for part,val in [((12,8,8,2,2,2,2,2,2,2),F(5298083,1536)),((11,11,4,3,3,3,3,1,1,1,1),F(50183,1536))]:
 assert sum(a*b for a,b in zip(wc,features(part)))==val
print('Both grade-42 coefficients agree with the low-grade candidate; not an all-grade identity.')

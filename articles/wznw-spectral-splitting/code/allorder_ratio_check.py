"""Third-order relative splitting coefficient at the inherited grade-three special point."""
import sympy as S
z=S.symbols('z'); f=S.Poly(9*z*z-60*z-80,z,domain=S.QQ)
H=9*z*z+156*z+496; G=3*(3*z+8)*(9*z*z+48*z+496)
N=S.Matrix([[0,-H/4],[-H/(4*G),0]])
M3=S.Matrix([[0,-(6180*z+8920)/31],[-125*z/S.Integer(276768)-S.Rational(355,34596),0]])
eta=35*z/S.Integer(124)+S.Rational(295,279)
def red(x):
    n,d=S.fraction(S.cancel(x));return ((S.Poly(n,z,domain=S.QQ)*S.invert(S.Poly(d,z,domain=S.QQ),f)).rem(f)).as_expr()
assert (M3-eta*N).applyfunc(red)==S.zeros(2)
print('exact Q[z]/(9z^2-60z-80) verification: M3 = (35z/124+295/279) N')

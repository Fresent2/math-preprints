"""Each deliberately incorrect convention/ansatz must produce a nonzero residual."""
import sympy as s
from bcd_common import form,tensors,supported,reflection_residual,first_witness


def detect(label,res):
    witness=first_witness(res)
    assert witness is not None, f'Negative control unexpectedly passed: {label}'
    print('NEGATIVE',label,': detected nonzero polynomial entry',witness)


def main():
    u,v=s.symbols('u v');n=5;eps=1;k=s.Rational(n,2)-eps;d=(k-1)/2
    S=s.diag(1,2);A=s.Matrix([[0,1],[-1,0]])
    X=supported(n,eps,(u-d)*S+A);Y=supported(n,eps,(v-d)*S+A)
    detect('wrong Q sign',reflection_residual(X,Y,u,v,eps,qsign=-1))
    detect('wrong kappa',reflection_residual(X,Y,u,v,eps,kappa=k+1))
    bad=d+s.Rational(1,3)
    detect('wrong pencil center',reflection_residual(supported(n,eps,(u-bad)*S+A),supported(n,eps,(v-bad)*S+A),u,v,eps))
    detect('unequal relative RHS normalization',reflection_residual(X,Y,u,v,eps,right_scalar=2))
    # A square-zero matrix whose image/covector do not have either adjoint parity.
    M=s.zeros(n);M[0,1]=1
    assert M*M==s.zeros(n)
    detect('square-zero without adjoint parity',reflection_residual(M,M,u,v,eps))
    # A left-image solution can have nonzero square and therefore does not establish full RE rigidity.
    n=6;eps=1;k=s.Rational(n,2)-eps;d=(k-1)/2
    S=s.eye(3);A=s.zeros(3);A[0,1]=1;A[1,0]=-1
    detect('mixed pencil with support dimension three',reflection_residual(supported(n,eps,(u-d)*S+A),supported(n,eps,(v-d)*S+A),u,v,eps))
    print('PASS all six strict polynomial negative controls detected')


if __name__=='__main__':main()

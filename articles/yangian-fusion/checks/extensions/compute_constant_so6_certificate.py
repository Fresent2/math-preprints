#!/usr/bin/env python3
"""Universal constant SO(6)-type exterior-square reflection certificate.

Verifies every x,y coefficient with all 36 entries of K independent symbols,
before imposing K^2 scalar. Also checks singular representatives and negative
controls. The classification proof itself is in the accompanying algebra note.
"""
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import sympy as S
from sympy.polys.matrices import DomainMatrix
from compute_diagonal_coefficients import bulk_coefficients,normalize


def zero(M):
    return all(S.expand(x)==0 for x in M.todok().values())


def first_entry(M):
    for (i,j),value in sorted(M.todok().items()):
        value=S.factor(value)
        if value!=0:return [int(i),int(j),str(value)]
    return None


def operators(K,C,P):
    d=K.rows;A=S.SparseMatrix(S.kronecker_product(K,S.eye(d)))
    B=S.SparseMatrix(S.kronecker_product(S.eye(d),K))
    squareA=S.SparseMatrix(S.kronecker_product(K*K,S.eye(d)))
    squareB=S.SparseMatrix(S.kronecker_product(S.eye(d),K*K))
    products=S.SparseMatrix(S.kronecker_product(K,K))
    skew=A*C*B-B*C*A
    commute=C*products-products*C
    contraction=C*B-B*C
    square_defect=(squareA-squareB)*P
    second_defect=C*squareA*P-squareB*C
    return A,B,skew,commute,contraction,square_defect,second_defect


def scalar_intertwiner_check(R,d):
    """Entire linear system R(A tensor I)=(I tensor B)R at one exact s."""
    equations={}
    for (i,ell),value in R.todok().items():
        for a in range(d):
            j=a*d+ell%d
            row=equations.setdefault((i,j),{})
            var=(ell//d)*d+a
            row[var]=row.get(var,0)+int(value)
    for (ell,j),value in R.todok().items():
        for a in range(d):
            i=(ell//d)*d+a
            row=equations.setdefault((i,j),{})
            var=d*d+a*d+ell%d
            row[var]=row.get(var,0)-int(value)
    rows=sorted(set(filter(None,(normalize(row) for row in equations.values()))))
    matrix=S.SparseMatrix(len(rows),2*d*d,{(i,j):q for i,row in enumerate(rows) for j,q in row})
    null=DomainMatrix.from_Matrix(matrix).convert_to(S.QQ).nullspace().to_Matrix()
    assert null.rows==1
    expected=list(S.eye(d))+list(S.eye(d))
    a=null[0,0]
    assert a!=0 and all(null[0,j]==a*expected[j] for j in range(2*d*d))
    return {'spectral_value':5,'matrix_rank':int(R.rank()),'unknown_entries':2*d*d,
            'distinct_linear_rows':len(rows),'nullity':1,
            'entire_kernel':'A=B=c I_6','interpretation':'finite normalization check; generic theorem follows separately from the monic limit'}


def main():
    start=perf_counter();edges,coeff,Cdata=bulk_coefficients(4);d=len(edges);dim=d*d
    R=[S.SparseMatrix(dim,dim,q) for q in coeff]
    P=R[0]/2;C=S.SparseMatrix(dim,dim,Cdata)
    H=S.zeros(d)
    for i,e in enumerate(edges):
        for j,f in enumerate(edges):
            if set(e).isdisjoint(f):
                w=e+f;H[i,j]=(-1)**sum(w[a]>w[b] for a in range(4) for b in range(a+1,4))
    assert H.T==H and H*H==S.eye(d)
    omega=S.Matrix(list(H));assert C==omega*omega.T
    # Witt order p=(12,13,14), q=(34,-24,23), then an explicit complex
    # orthonormal basis.  All formulas use bilinear transpose, not adjoint.
    Witt=S.zeros(d)
    for col,(row,sign) in enumerate([(0,1),(1,1),(2,1),(5,1),(4,-1),(3,1)]):
        Witt[row,col]=sign
    Jw=S.zeros(d);Jw[:3,3:]=S.eye(3);Jw[3:,:3]=S.eye(3)
    assert Witt.T*H*Witt==Jw
    mix=S.zeros(d);mix[:3,:3]=S.eye(3);mix[3:,:3]=S.eye(3)
    mix[:3,3:]=S.I*S.eye(3);mix[3:,3:]=-S.I*S.eye(3)
    orthonormal=Witt*mix/S.sqrt(2)
    assert orthonormal.T*H*orthonormal==S.eye(d)

    symbols=S.symbols('k0:36');K=S.SparseMatrix(d,d,symbols)
    A,B,Z1,Z2,Z3,Z4,Z5=operators(K,C,P)
    tau=S.trace(K)
    assert zero(C*A*C-tau*C)
    expected={(2,1):Z4-Z1,(2,0):2*Z4,(1,2):-Z2,
              (1,1):2*Z4-2*Z1-2*Z2-Z5+tau*Z3,
              (1,0):4*Z4-2*Z5}
    checked=[]
    for p,q in product(range(3),repeat=2):
        actual=R[p]*A*R[q]*B-B*R[q]*A*R[p]
        assert zero(actual-expected.get((p,q),S.zeros(dim)))
        checked.append([p,q])
        print('PASS universal 36-symbol coefficient',p,q,flush=True)
    # The x^2 y^0 coefficient is 2(K1^2-K2^2)P.  Its partial trace forces
    # K^2=(tr K^2/6)I, with no invertibility or diagonalizability assumption.
    defect=Z4*P
    trace_second=S.zeros(d)
    for a,b in product(range(d),repeat=2):
        trace_second[a,b]=sum(defect[a*d+i,b*d+i] for i in range(d))
    assert zero(trace_second-(d*K*K-S.trace(K*K)*S.eye(d)))
    scalar_check=scalar_intertwiner_check(S.SparseMatrix(R[0]+5*R[1]+25*R[2]),d)
    print('PASS exact s=5 two-factor scalar-intertwiner kernel',flush=True)

    x,y=S.symbols('x y')
    def E(i,j):
        out=S.zeros(d);out[i,j]=1;return out
    U=S.eye(d)[:,:3]
    examples={
        'scalar_identity':S.eye(d),
        'selfadjoint_trace_zero_involution':H,
        'skewadjoint_involution':S.diag(1,1,1,-1,-1,-1),
        'selfadjoint_square_zero_rank1':U[:,:1]*U[:,:1].T*H,
        'selfadjoint_square_zero_rank2':U[:,:2]*U[:,:2].T*H,
        'selfadjoint_square_zero_rank3':U*U.T*H,
        'skewadjoint_square_zero_rank2':U[:,:2]*S.Matrix([[0,1],[-1,0]])*U[:,:2].T*H,
        'bad_square_zero_rank1':E(0,1),
        'bad_square_zero_rank3':E(0,3)+E(1,4)+E(2,5)+E(0,4),
        'bad_diagonal_involution':S.diag(-1,-1,1,1,1,1),
    }
    records=[]
    for name,T in examples.items():
        AA,BB,Bb,Dd,Ee,Sq,Ff=operators(T,C,P)
        residual=x*(x+2)*(y+2)*Sq-x*y*(x+2)*Bb-x*y*(y+2)*Dd-x*(y+2)*Ff+x*y*S.trace(T)*Ee
        entry=first_entry(residual)
        sharp=H*T.T*H
        expected_pass=not name.startswith('bad_')
        assert (entry is None)==expected_pass
        scalar_square=zero(T*T-(T*T)[0,0]*S.eye(d))
        assert scalar_square
        adjoint_type='self' if T==sharp else 'skew' if T==-sharp else 'neither'
        records.append({'name':name,'rank':int(T.rank()),'trace':str(S.trace(T)),
                        'square_scalar':str((T*T)[0,0]),'orthogonal_adjoint_type':adjoint_type,
                        'all_x_y_residual_zero':entry is None,'first_nonzero_residual':entry,
                        'matrix_entries':[[int(i),int(j),str(z)] for (i,j),z in T.todok().items()]})
        print('PASS representative',name,'rank',T.rank(),'solution',entry is None,flush=True)
    data={'N':4,'W_dimension':6,'tensor_dimension':36,
          'basis_edges':[[i+1,j+1] for i,j in edges],
          'orthogonal_Gram_matrix':H.tolist(),
          'Witt_basis_columns_in_wedge_basis':[[int(z) for z in row] for row in Witt.tolist()],
          'Witt_Gram_matrix':[[int(z) for z in row] for row in Jw.tolist()],
          'orthonormal_basis_columns_in_wedge_basis':[[str(z) for z in row] for row in orthonormal.tolist()],
          'generic_independent_K_entries':36,'all_nine_coefficients_checked':checked,
          'unconditional_residual_identity':'x(x+2)(y+2) Z - xy(x+2) B - xy(y+2) D - x(y+2) F + xy tr(K) E',
          'definitions':{'Z':'(K1^2-K2^2)P','B':'K1 C K2-K2 C K1',
                         'D':'[C,K1 K2]','F':'C K1^2 P-K2^2 C','E':'[C,K2]'},
          'conditional_residual_K_squared_scalar':'xy[-(x+2)B-(y+2)D+tr(K)E]',
          'K_squared_scalar_necessary_from_full_coefficient_and_partial_trace':True,
          'scalar_intertwiner_normalization_check':scalar_check,
          'representatives':records,'runtime_seconds':round(perf_counter()-start,6),
          'all_checks_passed':True}
    # Convert only the finite numeric Gram entries to JSON-native integers.
    data['orthogonal_Gram_matrix']=[[int(z) for z in row] for row in data['orthogonal_Gram_matrix']]
    Path(__file__).with_name('compute_constant_so6_certificate_results.json').write_text(json.dumps(data,indent=2)+'\n')
    print('ALL UNIVERSAL SO6 CONSTANT-REFLECTION CERTIFICATES PASSED',flush=True)


if __name__=='__main__':main()

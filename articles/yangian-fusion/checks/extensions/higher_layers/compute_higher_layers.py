#!/usr/bin/env python3
"""Exact lifted higher-layer maps and central-RTT extension counterexamples.

Python 3 + SymPy only. Every flag is independently recovered from a complete
Toeplitz divisibility system, and every admissible finite jet is checked by
its exact kernel basis. No sampled spectral values or tolerances are used.
"""
from pathlib import Path
from itertools import combinations,product
from time import perf_counter
import hashlib,json,platform
import sympy as S

t,z,w=S.symbols('t z w')


def E(n,i,j):
    return S.SparseMatrix(n,n,{(i,j):1})


def zero(M):
    return all(S.expand(q)==0 for q in M)


def encoded(M):
    return [[str(S.factor(q)) for q in row] for row in M.tolist()]


def coefficient(M,j):
    return M.applyfunc(lambda q:S.Poly(S.expand(q),t).nth(j))


def valuation(q):
    q=S.expand(q)
    if q==0:return S.oo
    return min(mon[0] for mon,_ in S.Poly(q,t).terms())


def smith_exponents(M):
    cumulative=[0];n=M.rows
    for k in range(1,n+1):
        vals=[valuation(M.extract(rows,cols).det())
              for rows in combinations(range(n),k) for cols in combinations(range(n),k)]
        cumulative.append(min(vals))
    assert all(v is not S.oo for v in cumulative)
    exponents=[int(cumulative[i+1]-cumulative[i]) for i in range(n)]
    assert exponents==sorted(exponents)
    return exponents,[int(q) for q in cumulative]


def toeplitz(M,order,jet_count):
    n=M.rows;T=S.zeros(n*order,n*jet_count)
    for out,in_ in product(range(order),range(jet_count)):
        if out>=in_:T[out*n:(out+1)*n,in_*n:(in_+1)*n]=coefficient(M,out-in_)
    return T


def kernel_matrix(M):
    basis=M.nullspace()
    return S.Matrix.hstack(*basis) if basis else S.zeros(M.cols,0)


def flag(M,j):
    n=M.rows
    if j==0:return S.eye(n),{'order':0,'constraint_rank':0,'jet_kernel_dimension':n}
    T=toeplitz(M,j,j);N=kernel_matrix(T);vectors=N[:n,:].columnspace()
    space=S.Matrix.hstack(*vectors) if vectors else S.zeros(n,0)
    # Canonical row-reduction of the transposed basis removes irrelevant
    # nullspace-generator signs from the displayed quotient coordinates.
    space=space.T.rref()[0].T
    return space,{'order':j,'constraint_rank':int(T.rank()),'jet_kernel_dimension':N.cols,
                  'reduced_flag_dimension':space.cols,'basis':encoded(space)}


def equal_spans(A,B):
    return A.cols==B.cols and A.row_join(B).rank()==A.cols


def quotient_basis(space,next_space):
    current=next_space;chosen=[]
    for vector in space.columnspace():
        candidate=current.row_join(vector)
        if candidate.rank()>current.cols:
            chosen.append(vector);current=candidate
    return S.Matrix.hstack(*chosen) if chosen else S.zeros(space.rows,0)


def coordinates(V,basis):
    if V.cols==0:
        return S.zeros(basis.cols,0)
    if basis.cols==0:
        assert zero(V)
        return S.zeros(0,V.cols)
    sol,free=basis.gauss_jordan_solve(V)
    assert free.rows==0
    return sol


def graded_action(A0,Q,next_space):
    full=Q.row_join(next_space)
    return coordinates(A0*Q,full)[:Q.cols,:]


def lifted_maps(F,G,m,liftV,liftU,AV0,AU0,expectedF,expectedG):
    n=F.rows;JF=[];JG=[];flag_records=[]
    for j in range(m+2):
        f,fr=flag(F,j);g,gr=flag(G,j)
        assert equal_spans(f,expectedF[j]) and equal_spans(g,expectedG[j])
        assert f.row_join(AV0*f).rank()==f.cols
        assert g.row_join(AU0*g).rank()==g.cols
        JF.append(f);JG.append(g);flag_records.append({'level':j,'F_flag':fr,'G_flag':gr,
                                                      'both_specialized_actions_preserve_flags':True})
    qF=[quotient_basis(JF[j],JF[j+1]) for j in range(m+1)]
    qG=[quotient_basis(JG[j],JG[j+1]) for j in range(m+1)]
    actionF=[graded_action(AV0,qF[j],JF[j+1]) for j in range(m+1)]
    actionG=[graded_action(AU0,qG[j],JG[j+1]) for j in range(m+1)]
    assert all(zero(A) for A in actionF+actionG)

    def one_direction(M,source_flags,target_flags,source_q,target_q,lifts):
        maps=[];jet_checks=[]
        for j in range(m+1):
            v=lifts*source_q[j]
            product_=M*v
            assert all(zero(coefficient(product_,r)) for r in range(j))
            leading=coefficient(product_,j)
            target_basis=target_q[m-j].row_join(target_flags[m-j+1])
            delta=coordinates(leading,target_basis)[:target_q[m-j].cols,:]
            maps.append(delta)
            # Every admissible j-jet, including its free degree-j coefficient,
            # lies in the following exact kernel. Verifying its whole basis
            # proves choice-independence on all admissible lifts in this example.
            T=toeplitz(M,j,j+1);N=kernel_matrix(T)
            out=S.zeros(n,N.cols)
            for r in range(j+1):out+=coefficient(M,j-r)*N[r*n:(r+1)*n,:]
            source_basis=source_q[j].row_join(source_flags[j+1])
            source_coordinates=coordinates(N[:n,:],source_basis)[:source_q[j].cols,:]
            target_coordinates=coordinates(out,target_basis)[:target_q[m-j].cols,:]
            assert zero(target_coordinates-delta*source_coordinates)
            jet_checks.append({'source_level':j,'target_level':m-j,
                               'all_admissible_jet_kernel_dimension':N.cols,
                               'quotient_map':encoded(delta),'quotient_map_shape':[delta.rows,delta.cols],
                               'all_admissible_jets_verified':True})
        return maps,jet_checks

    deltaF,jetsF=one_direction(F,JF,JG,qF,qG,liftV)
    deltaG,jetsG=one_direction(G,JG,JF,qG,qF,liftU)
    for j in range(m+1):
        assert deltaG[m-j]*deltaF[j]==S.eye(qF[j].cols)
        assert deltaF[j]*deltaG[m-j]==S.eye(qG[m-j].cols)
        assert zero(actionG[m-j]*deltaF[j]-deltaF[j]*actionF[j])
    return {'flags':flag_records,'F_graded_bases':[encoded(Q) for Q in qF],
            'G_graded_bases':[encoded(Q) for Q in qG],
            'F_graded_actions':[encoded(A) for A in actionF],
            'G_graded_actions':[encoded(A) for A in actionG],
            'F_lifted_layer_maps':jetsF,'G_lifted_layer_maps':jetsG,
            'all_complementary_layer_compositions_identity':True,
            'all_graded_intertwining_identities_verified':True}


def central_rtt(A):
    n=A.rows;P=S.SparseMatrix(4,4,{(2*j+i,2*i+j):1 for i,j in product(range(2),repeat=2)})
    R=S.kronecker_product((z-w)*S.eye(4)+P,S.eye(n))
    Lz=S.kronecker_product(S.eye(4),z*S.eye(n)+A)
    Lw=S.kronecker_product(S.eye(4),w*S.eye(n)+A)
    assert zero(R*Lz*Lw-Lw*Lz*R)
    return {'auxiliary_dimension':2,'full_RTT_matrix_dimension':4*n,
            'denominators_cleared':'z*w','all_z_w_t_polynomial_RTT_residual_zero':True}


def full_intertwining(F,G,AV,AU):
    n=F.rows;FB=S.kronecker_product(S.eye(2),F);GB=S.kronecker_product(S.eye(2),G)
    LV=S.kronecker_product(S.eye(2),z*S.eye(n)+AV)
    LU=S.kronecker_product(S.eye(2),z*S.eye(n)+AU)
    assert zero(FB*LV-LU*FB) and zero(GB*LU-LV*GB)
    return {'full_intertwiner_matrix_dimension':2*n,'denominator_cleared':'z',
            'both_all_z_t_intertwining_residuals_zero':True}


def main():
    start=perf_counter();n=3;m=3;I=S.eye(n)
    D=S.diag(1,t**2,t**3);Dreverse=S.diag(t**3,t,1)
    Q=I+t*E(n,0,1);P=I+t*E(n,2,0)
    F=S.expand(P*D*Q.inv());G=S.expand(Q*Dreverse*P.inv())
    assert F*G==t**m*I and G*F==t**m*I
    assert P.det()==1 and Q.det()==1
    alpha,cumulativeF=smith_exponents(F);beta,cumulativeG=smith_exponents(G)
    assert alpha==[0,2,3] and beta==[0,1,3]
    NV=t*E(n,1,2);NU=E(n,1,2)
    AV=S.expand(Q*NV*Q.inv());AU=S.expand(P*NU*P.inv())
    assert zero(AV*AV) and zero(AU*AU)
    assert zero(F*AV-AU*F) and zero(G*AU-AV*G)
    e=[I[:,i] for i in range(n)]
    expectedF=[I,S.Matrix.hstack(e[1],e[2]),S.Matrix.hstack(e[1],e[2]),e[2],S.zeros(n,0)]
    expectedG=[I,S.Matrix.hstack(e[0],e[1]),e[0],e[0],S.zeros(n,0)]
    layers=lifted_maps(F,G,m,Q,P,AV.subs(t,0),AU.subs(t,0),expectedF,expectedG)
    raw=coefficient(F,2)*e[1]
    assert raw==e[1]-e[2]
    assert expectedG[1].row_join(raw).rank()==3
    constant_image=S.expand(F*e[1]);lift=Q*e[1]
    assert constant_image==-t*e[0]+t**2*e[1]-t**2*e[2]
    assert F*lift==t**2*e[1]
    assert coefficient(F,1)*e[0]+coefficient(F,2)*e[1]==e[1]
    a,b=S.symbols('a b');candidate=e[2]+a*e[0]+b*e[1]
    assert AU.subs(t,0)*candidate==e[1]
    assert AV.subs(t,0)==S.zeros(n) and AU.subs(t,0)==E(n,1,2)
    assert AU.subs(t,0).rank()==1
    rttV=central_rtt(AV);rttU=central_rtt(AU)
    intertwiners=full_intertwining(F,G,AV,AU)
    # The same F,G and all the same layer maps also work with trivial actions.
    trivial_rtt=central_rtt(S.zeros(n));trivial_intertwining=full_intertwining(F,G,S.zeros(n),S.zeros(n))
    # Stronger optional comparison: the same generic RTT diagram, but a
    # different integral extension at t=0. These conjugating matrices are
    # invertible over C((t)), not over C[[t]].
    Hscale=S.diag(1,t,1)
    SV=S.expand(Q*Hscale*Q.inv());SU=S.expand(P*Hscale*P.inv())
    assert zero(SV*AV-t*AV*SV) and zero(SU*AU-t*AU*SU)
    assert zero(F*SV-SU*F) and zero(G*SU-SV*G)
    assert SV.det()==t and SU.det()==t
    assert (t*AV).subs(t,0)==S.zeros(n) and (t*AU).subs(t,0)==S.zeros(n)
    scaled_rtt=[central_rtt(t*AV),central_rtt(t*AU)]
    scaled_intertwining=full_intertwining(F,G,t*AV,t*AU)
    print('PASS 3x3 flags, all admissible jets, full RTT and extension comparison',flush=True)

    # Compact second example: its raw t^2 coefficient vanishes altogether.
    I2=S.eye(2);P2=I2-t*E(2,1,0);Q2=I2+t*E(2,0,1)
    F2=S.expand(P2*S.diag(1,t**2)*Q2)
    G2=S.Matrix([[0,-t**2],[t**2,t]])
    assert F2==S.Matrix([[1,t],[-t,0]])
    assert F2*G2==t**3*I2 and G2*F2==t**3*I2
    e02=I2[:,0];e12=I2[:,1]
    expF2=[I2,e12,e12,S.zeros(2,0),S.zeros(2,0)]
    expG2=[I2,I2,e02,e02,S.zeros(2,0)]
    layers2=lifted_maps(F2,G2,3,Q2.inv(),P2,S.zeros(2),S.zeros(2),expF2,expG2)
    assert coefficient(F2,2)==S.zeros(2)
    assert F2*(e12-t*e02)==t**2*e12
    compact_rtt=central_rtt(S.zeros(2))
    compact_intertwining=full_intertwining(F2,G2,S.zeros(2),S.zeros(2))
    print('PASS 2x2 zero-raw-coefficient counterexample and all lifted layers',flush=True)

    # The already staged 2x2 same-Smith/same-graded extension obstruction.
    F3=S.diag(1,t**2);G3=S.diag(t**3,t)
    AV3=E(2,1,0);AU3=t**2*E(2,1,0)
    assert F3*G3==t**3*I2 and G3*F3==t**3*I2
    assert zero(F3*AV3-AU3*F3) and zero(G3*AU3-AV3*G3)
    layers3=lifted_maps(F3,G3,3,I2,I2,AV3,AU3.subs(t,0),expF2,expG2)
    parameter=S.symbols('c')
    assert AV3*(e02+parameter*e12)==e12
    rtt3=[central_rtt(AV3),central_rtt(AU3)]
    intertwining3=full_intertwining(F3,G3,AV3,AU3)
    trivial3=full_intertwining(F3,G3,S.zeros(2),S.zeros(2))
    print('PASS staged 2x2 identical-Smith/graded split-versus-nonsplit example',flush=True)

    root=Path(__file__).resolve().parent
    sources=[Path(__file__),root/'HIGHER_LAYERS_EN.md',root/'HIGHER_LAYERS_ZH.md']
    assert all(p.exists() for p in sources)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    result={'coefficient_convention':'F(t)=sum_j t^j F_j; F_j is a coefficient, not an unnormalized derivative',
            'primary_example':{'m':m,'F':encoded(F),'G':encoded(G),'P':encoded(P),'Q':encoded(Q),
                               'Smith_diagonal_F':encoded(D),'reverse_diagonal_G':encoded(Dreverse),
                               'canonical_sorted_Smith_exponents_F':alpha,
                               'canonical_sorted_Smith_exponents_G':beta,
                               'minimum_minor_valuations_F':cumulativeF,
                               'minimum_minor_valuations_G':cumulativeG,
                               'FG_GF_exactly_t_cubed_identity':True,
                               'A_V':encoded(AV),'A_U':encoded(AU),'A_V_at_zero':encoded(AV.subs(t,0)),
                               'A_U_at_zero':encoded(AU.subs(t,0)),
                               'raw_F2_on_e1':encoded(raw),'raw_value_outside_required_target_flag':True,
                               'constant_lift_image':encoded(constant_image),'corrected_lift':encoded(lift),
                               'corrected_image':encoded(F*lift),'layer_data':layers,
                               'source_RTT':rttV,'target_RTT':rttU,'full_intertwining':intertwiners,
                               'nonsplit_extension_certificate':'A_U(0)(e2+a e0+b e1)=e1 for all a,b',
                               'source_specialized_action_rank':0,'target_specialized_action_rank':1,
                               'trivial_action_comparison':{'same_F_G_flags_and_layer_maps':True,
                                                            'all_associated_graded_actions_identically_zero_in_both_families':True,
                                                            'target_specialized_action_rank':0,
                                                            'RTT':trivial_rtt,'intertwining':trivial_intertwining},
                               'same_generic_diagram_comparison':{
                                   'new_actions':['t*A_V','t*A_U'],'source_similarity':encoded(SV),
                                   'target_similarity':encoded(SU),'similarity_determinants':'t',
                                   'same_generic_RTT_module_and_intertwiner_diagram':True,
                                   'both_new_specialized_actions_zero':True,
                                   'same_Smith_flags_and_graded_actions':True,
                                   'RTT':scaled_rtt,'intertwining':scaled_intertwining}},
            'compact_example':{'F':encoded(F2),'G':encoded(G2),
                               'Smith_exponents_F':smith_exponents(F2)[0],
                               'Smith_exponents_G':smith_exponents(G2)[0],
                               'raw_F2_identically_zero':True,
                               'corrected_lift':encoded(e12-t*e02),'corrected_image':encoded(t**2*e12),
                               'layer_data':layers2,'RTT_with_trivial_actions':compact_rtt,
                               'full_intertwining_with_trivial_actions':compact_intertwining},
            'staged_two_dimensional_extension_example':{
                'F':encoded(F3),'G':encoded(G3),'A_V':encoded(AV3),'A_U':encoded(AU3),
                'layer_data':layers3,'source_specialized_action_rank':1,
                'target_specialized_action_rank':0,
                'nonsplit_certificate':'A_V(0)(e0+c e1)=e1 for every c',
                'all_graded_actions_zero':True,'RTT':rtt3,'full_intertwining':intertwining3,
                'trivial_comparison_same_Smith_flags_and_graded_actions':True,
                'trivial_comparison_full_intertwining':trivial3},
            'source_sha256':hashes,'python_version':platform.python_version(),'sympy_version':S.__version__,
            'runtime_seconds':round(perf_counter()-start,6),'all_checks_passed':True}
    (root/'compute_higher_layers_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ALL HIGHER-LAYER AND GENUINE CENTRAL-RTT CERTIFICATES PASSED',flush=True)


if __name__=='__main__':main()

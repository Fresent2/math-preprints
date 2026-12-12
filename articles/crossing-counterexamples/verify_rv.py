#!/usr/bin/env python3
"""Exact checks for the revised note, with no classification assumed.

Original unbraided RV (1.2), (2.1), (2.2) built directly from matrix units.
All cancellations are rational over symbolic q,u,v,c,alpha; no sampling.
"""
import itertools
import json
import sympy as s


def cancel_matrix(m):
    return m.applyfunc(s.cancel)


def zeros(m):
    return all(x == 0 for x in cancel_matrix(m))


def original_rq(n, q):
    out = s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            out[i*n+j, i*n+j] = q if i == j else 1
            if i < j:
                out[i*n+j, j*n+i] = q - 1/q
    return out


def main():
    n = 4
    q, u, v, c = s.symbols('q u v c', nonzero=True)
    alpha, z, A, B, p, t = s.symbols('alpha z A B p t')
    I = s.eye(n)
    I2 = s.eye(n*n)
    flip = s.zeros(n*n)
    for i in range(n):
        for j in range(n):
            flip[j*n+i, i*n+j] = 1
    rq = original_rq(n, q)
    rminus = original_rq(n, 1/q)
    raw = lambda w: rq - w*flip*rminus*flip
    raw21 = lambda w: flip*raw(w)*flip
    T = flip*rq
    h = q-1/q
    assert zeros(T*T-h*T-I2)
    assert zeros(T*rminus*flip-I2)
    assert zeros(flip*raw(z)-((1-z)*T+h*z*I2))
    Q = s.zeros(n)
    Q[2,0] = Q[1,3] = 1
    H = s.diag(0,0,1,1)+Q
    assert zeros(Q*Q)
    assert zeros(H*H-H)
    assert Q.rank() == H.rank() == 2
    for a in (Q,H):
        M = s.kronecker_product(I,a)
        assert zeros(T*M*T*M-M*T*M*T)

    # Verify every entry in the stated eigenbasis certificate, including zero inputs.
    def vij(i,j):
        e = s.zeros(n*n,1)
        e[(i-1)*n+(j-1),0] = 1
        return e
    sij = lambda i,j: vij(i,j)+q*vij(j,i)
    aij = lambda i,j: vij(i,j)-vij(j,i)/q
    basis = {f'v{i}{i}':vij(i,i) for i in range(1,5)}
    basis.update({f's{i}{j}':sij(i,j) for i,j in itertools.combinations(range(1,5),2)})
    basis.update({f'a{i}{j}':aij(i,j) for i,j in itertools.combinations(range(1,5),2)})
    images = {'v11':vij(3,3),'v33':q*vij(3,3),
              'v44':vij(2,2)+sij(2,4)+q*vij(4,4),
              's13':(1+q*q)*vij(3,3),
              's14':sij(2,3)+q*sij(3,4),'s34':sij(2,3)+q*sij(3,4),
              'a14':aij(2,3)-aij(3,4)/q,'a34':aij(2,3)-aij(3,4)/q}
    H2 = s.kronecker_product(I,H)
    C = H2*T*H2
    for name,w in basis.items():
        eig = -1/q if name.startswith('a') else q
        assert zeros(T*w-eig*w)
        assert zeros(C*w-images.get(name,s.zeros(n*n,1)))
        assert zeros(T*C*w-eig*C*w)
    # Step 2: the nonconstant finite parameter factorization, plus r=1.
    D = lambda r,t: (u-v)*(r*t-u*v)+(1-u*v)*(v*r-u*t)
    assert s.cancel(D(1,1)) == 0
    diagfactor = -u*v*(u*u-1)*(v*v-1)*(A-B)/((u*A-1)*(v*B-1))
    assert s.cancel(D((A-u)/(A-1/u),(B-v)/(B-1/v))-diagfactor) == 0
    # Step 5: all 24 four-distinct-index equations for arbitrary values F(u), F(v).
    ku = {(3,1):p,(2,4):p}
    kv = {(3,1):t,(2,4):t}
    active = []
    for i,j,k,l in itertools.permutations(range(1,5)):
        lhs = (v if i>j else u)*kv.get((i,l),0)*ku.get((j,k),0)
        rhs = (v if k>l else u)*ku.get((i,l),0)*kv.get((j,k),0)
        assert s.expand(lhs-rhs) == 0
        if lhs != 0:
            active.append([i,j,k,l])
    assert active == [[2,3,1,4],[3,2,4,1]]

    # Full unbraided reflection equation, including a nonzero negative control.
    def residual(K):
        K1u = s.kronecker_product(K(u),I)
        K2v = s.kronecker_product(I,K(v))
        return raw21(u/v)*K1u*raw(u*v)*K2v-K2v*raw21(u*v)*K1u*raw(u/v)
    families = {
        'U_c':lambda w:I+c*(w-1/w)*Q,
        'V_alpha':lambda w:I+(w-1/w)/(alpha-w)*H,
    }
    result = {'sympy_version':s.__version__, 'equation':'RV v2 unbraided (1.2), scalar denominators cleared',
              'hecke_and_normalization':True,'constant_identities':True,
              'idempotent_eigenbasis_vectors_verified':len(basis),
              'diagonal_ratio_factorization':True,'equal_diagonal_ratio':True,
              'four_distinct_index_equations_checked':24,'active_ordered_quadruples':active,
              'families':{}}
    for name,K in families.items():
        r = cancel_matrix(residual(K))
        count = sum(entry == 0 for entry in r)
        assert count == n**4
        det = s.factor(K(u).det())
        assert det != 0
        assert zeros(K(u)*K(1/u)-I)
        # V_alpha is regular at u=1 for alpha=2; no claim for alpha=1.
        at_one = K(u).subs(alpha,2).subs(u,1)
        assert zeros(at_one-I)
        support = [(i+1,j+1) for i in range(n) for j in range(n) if i != j and s.cancel(K(u)[i,j]) != 0]
        assert support == [(2,4),(3,1)]
        result['families'][name] = {'zero_residual_components':count,'total_components':n**4,
            'determinant':str(det),'algebraic_unitarity':True,
            'regular_at_u_1_for_stated_witness':True,'off_diagonal_support':support}
    Qbad = Q.copy()
    Qbad[0,2] = 1
    bad = cancel_matrix(residual(lambda w:I+c*(w-1/w)*Qbad))
    nonzero = [(i+1,j+1,str(s.factor(bad[i,j]))) for i in range(n*n) for j in range(n*n) if bad[i,j]!=0]
    assert nonzero
    result['negative_control']={'added_entry':'E_13 in Q','nonzero_components':len(nonzero),'first_nonzero_component':nonzero[0]}
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()

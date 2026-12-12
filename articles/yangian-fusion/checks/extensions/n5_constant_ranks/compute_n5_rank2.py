#!/usr/bin/env python3
"""Complete constant reflection system with rank-two image normal form.

Every one of the sixteen entries in the two allowed output rows is unknown.
All two-variable reflection coefficients are extracted, and all 28 maximal
minors of that 2x8 matrix are tested against the exact quadratic coefficient
span. No restricted coefficient pattern is imposed.
"""
from pathlib import Path
from itertools import combinations,product
from time import perf_counter
import hashlib,json,math
import sympy as S
from sympy.polys.matrices import DomainMatrix


def bulk():
    edges=list(combinations(range(5),2));index={e:i for i,e in enumerate(edges)};d=len(edges)
    P=S.SparseMatrix(d*d,d*d,{(j*d+i,i*d+j):1 for i,j in product(range(d),repeat=2)})
    C=S.zeros(d*d)
    for four in combinations(range(5),4):
        states=[]
        for e in combinations(four,2):
            f=tuple(a for a in four if a not in e);word=e+f
            sign=(-1)**sum(word[i]>word[j] for i in range(4) for j in range(i+1,4))
            states.append((index[e]*d+index[f],sign))
        for (i,a),(j,b) in product(states,repeat=2):C[i,j]=a*b
    C=S.SparseMatrix(C);I=S.eye(d*d)
    assert P*C==C and C*P==C and C*C==6*C
    return edges,[2*P,2*I+P-C,I],P,C


def normalize(row):
    row={i:int(v) for i,v in row.items() if v}
    if not row:return ()
    divisor=0
    for value in row.values():divisor=math.gcd(divisor,abs(value))
    if row[min(row)]<0:divisor=-divisor
    return tuple((i,v//divisor) for i,v in sorted(row.items()))


def polynomial_row(polynomial,variables,monomial_index):
    row=[S.Integer(0)]*len(monomial_index)
    for powers,value in S.Poly(S.expand(polynomial),*variables).terms():
        if not value:continue
        inds=[i for i,power in enumerate(powers) for _ in range(power)]
        assert len(inds)==2
        row[monomial_index[tuple(inds)]]=value
    return row


def membership(target,reduced,pivots):
    remainder=list(target);coefficients=[]
    for row,pivot in enumerate(pivots):
        c=remainder[pivot];coefficients.append(c)
        if c:
            for col in range(len(target)):remainder[col]-=c*reduced[row,col]
    return not any(remainder),coefficients,remainder


def reduced_rows(rows,columns):
    matrix=S.SparseMatrix(len(rows),columns,{(i,j):v for i,row in enumerate(rows) for j,v in row})
    reduced,pivots=DomainMatrix.from_Matrix(matrix).convert_to(S.QQ).rref()
    return reduced.to_Matrix()[:len(pivots),:],list(pivots)


def exterior_action(A,edges):
    index={e:i for i,e in enumerate(edges)};out=S.zeros(len(edges))
    for col,(a,b) in enumerate(edges):
        for row in range(A.rows):
            if row!=b:
                pair=tuple(sorted((row,b)));sign=1 if row<b else -1
                out[index[pair],col]+=sign*A[row,a]
            if row!=a:
                pair=tuple(sorted((a,row)));sign=1 if a<row else -1
                out[index[pair],col]+=sign*A[row,b]
    return out


def contraction_certificate(edges,C):
    d=len(edges);n=5;checked=0
    skew=[]
    for a,b in edges:
        X=S.zeros(n);X[a,b]=1;X[b,a]=-1;skew.append(X)
    for xi,ai in product(range(d),repeat=2):
        # alpha^flat(v)=alpha(v,-) is the negative of its usual skew matrix.
        A=-skew[xi]*skew[ai]
        rho=exterior_action(A,edges)
        Z=S.Matrix(d,d,lambda row,col:C[ai*d+row,col*d+xi])
        expected=(S.eye(d) if xi==ai else S.zeros(d))-rho
        expected[xi,ai]+=1
        assert Z==expected
        assert S.trace(A)==(2 if xi==ai else 0)
        checked+=d
    arrow=S.zeros(n);arrow[0,1]=1
    assert exterior_action(arrow,edges).rank()==3
    two_arrows=arrow.copy();two_arrows[2,3]=1
    assert two_arrows**2==S.zeros(n) and two_arrows.rank()==2
    assert exterior_action(two_arrows,edges).rank()==4
    return {'all_basis_bivector_bivector_dual_triples':checked,
            'identity':'(alpha tensor id) C(w tensor x)=alpha(x)w+alpha(w)x-rho(xsharp alphaflat)w',
            'xsharp_convention':'eta -> eta(b)a-eta(a)b for x=a wedge b',
            'alphaflat_convention':'v -> alpha(v,-)',
            'trace_identity':'tr(xsharp alphaflat)=2 alpha(x)',
            'all_exact_residuals_zero':True,'minimal_nilpotent_example_exterior_rank':3,
            'rank2_squarezero_example_exterior_rank':4,
            'proof_scope':'Complete basis check; trilinearity proves the displayed identity for all x,w,alpha.'}


def schmidt_certificate(edges):
    quartets=list(combinations(range(5),4));parameters=S.symbols('c0:5')
    qi={q:i for i,q in enumerate(quartets)};d=len(edges);M=S.zeros(d)
    for i,e in enumerate(edges):
        for j,f in enumerate(edges):
            if set(e).isdisjoint(f):
                word=e+f;sign=(-1)**sum(word[a]>word[b] for a in range(4) for b in range(a+1,4))
                M[i,j]=sign*parameters[qi[tuple(sorted(word))]]
    minors=[]
    for q,c in zip(quartets,parameters):
        positions=[i for i,e in enumerate(edges) if set(e).issubset(q)]
        determinant=S.factor(M.extract(positions,positions).det())
        assert determinant==-c**6
        minors.append({'four_indices':[a+1 for a in q],'schmidt_minor_positions':positions,
                       'determinant':str(determinant)})
    return {'generic_four_vector_coefficients':[str(c) for c in parameters],
            'all_five_exact_schmidt_minors':minors,
            'every_nonzero_vector_in_image_C_has_schmidt_rank_at_least_six':True,
            'reason':'Some four-vector coefficient is nonzero, and its recorded six-by-six minor is minus that coefficient to the sixth power.'}


def constant_representatives(edges,R):
    d=len(edges);index={e:i for i,e in enumerate(edges)}
    rank1=S.zeros(d);rank1[index[0,1],index[2,3]]=1
    arrow=S.zeros(5);arrow[0,1]=1
    examples=[('zero',S.zeros(d),0),('Lambda2_of_rank2_squarezero_seed',rank1,1),
              ('rho_of_rank1_squarezero_seed',exterior_action(arrow,edges),3),('identity',S.eye(d),10)]
    result=[]
    for name,K,rank in examples:
        A=S.SparseMatrix(S.kronecker_product(K,S.eye(d)))
        B=S.SparseMatrix(S.kronecker_product(S.eye(d),K))
        for p,q in product(range(3),repeat=2):
            residual=R[p]*A*R[q]*B-B*R[q]*A*R[p]
            assert all(S.expand(v)==0 for v in residual)
        assert K.rank()==rank
        result.append({'name':name,'rank':rank,'all_nine_spectral_coefficients_zero':True,
                       'entries':[[int(i),int(j),str(v)] for (i,j),v in K.todok().items()]})
    return result


def main():
    start=perf_counter();edges,R,P,C=bulk();d=len(edges)
    variables=S.symbols('a0:8 b0:8');K=S.zeros(d)
    for j in range(8):K[0,j+2]=variables[j];K[1,j+2]=variables[8+j]
    assert K*K==S.zeros(d)
    A=S.SparseMatrix(S.kronecker_product(K,S.eye(d)))
    B=S.SparseMatrix(S.kronecker_product(S.eye(d),K))
    monomials=list(combinations(range(16),2))+[(i,i) for i in range(16)]
    monomials=sorted(monomials);mi={p:i for i,p in enumerate(monomials)}
    rows=set();witnesses={};counts={}
    for p,q in product(range(3),repeat=2):
        residual=S.SparseMatrix(R[p]*A*R[q]*B-B*R[q]*A*R[p])
        nonzero=0
        for (i,j),value in residual.todok().items():
            polynomial=S.Poly(S.expand(value),*variables)
            if polynomial.is_zero:continue
            row={}
            for powers,coefficient in polynomial.terms():
                inds=[k for k,power in enumerate(powers) for _ in range(power)]
                assert len(inds)==2
                row[mi[tuple(inds)]]=int(coefficient)
            normalized=normalize(row);assert normalized
            rows.add(normalized);nonzero+=1
            witnesses.setdefault(normalized,{'x_degree':p,'y_degree':q,'row':i,'column':j})
        counts[f'{p},{q}']=nonzero
        print('EXTRACTED exact coefficient',p,q,'nonzero entries',nonzero,flush=True)
    rows=sorted(rows)
    reduced,pivots=reduced_rows(rows,len(monomials))
    certificates=[];unresolved=[]
    for j,k in combinations(range(8),2):
        target=[S.Integer(0)]*len(monomials)
        target[mi[tuple(sorted((j,8+k)))]]=1
        target[mi[tuple(sorted((k,8+j)))]]=-1
        belongs,coefficients,remainder=membership(target,reduced,pivots)
        record={'columns':[j,k],'minor':str(variables[j]*variables[8+k]-variables[k]*variables[8+j]),
                'in_quadratic_coefficient_span':belongs,
                'reduced_generator_coefficients':[[i,str(c)] for i,c in enumerate(coefficients) if c],
                'nonzero_remainder':[[i,str(c)] for i,c in enumerate(remainder) if c]}
        certificates.append(record)
        if not belongs:unresolved.append(record)
    print('FULL coefficient ideal: distinct quadrics',len(rows),'rank',len(pivots),flush=True)
    print('MAXIMAL MINORS in quadratic span',28-len(unresolved),'of28',flush=True)

    # Eight linear forms lie in the radical, with exact square/cube witnesses.
    a=variables[:8];b=variables[8:]
    forced=list(a[:3])+list(b[:3])+[a[3]+b[5],a[4]+b[6]]
    radical_witnesses=[]
    for ell in forced[:6]:
        belongs,coeffs,_=membership(polynomial_row(ell**2,variables,mi),reduced,pivots)
        assert belongs
        radical_witnesses.append({'linear_form':str(ell),'power_in_original_ideal':2,
                                  'quadratic_generator_coefficients':[[i,str(c)] for i,c in enumerate(coeffs) if c]})
    for aa,bb,xx,yy in [(a[3],b[5],a[5],b[3]),(a[4],b[6],a[6],b[4])]:
        ell=aa+bb;f=aa**2-bb**2;g=xx*yy+bb**2;h=xx*ell
        assert S.expand(ell**3-((aa+3*bb)*f+4*ell*g-4*yy*h))==0
        components=[]
        for quadratic in (f,g,h):
            belongs,coeffs,_=membership(polynomial_row(quadratic,variables,mi),reduced,pivots)
            assert belongs
            components.append({'quadratic':str(quadratic),
                               'original_reduced_generator_coefficients':[[i,str(c)] for i,c in enumerate(coeffs) if c]})
        radical_witnesses.append({'linear_form':str(ell),'power_in_original_ideal':3,
                                  'identity':'L^3=(a+3b)(a^2-b^2)+4L(xy+b^2)-4y[xL]',
                                  'substitution':{'a':str(aa),'b':str(bb),'x':str(xx),'y':str(yy)},
                                  'quadratic_components':components})

    # The enlarged degree-two span is still inside radical(I), since every
    # added row is a variable times one of the eight proven radical forms.
    extended=set(rows)
    added=[]
    for ell in forced:
        for var in variables:
            coeffs=polynomial_row(ell*var,variables,mi)
            row=normalize({i:c for i,c in enumerate(coeffs) if c})
            if row:extended.add(row);added.append({'linear_form':str(ell),'variable':str(var),'row':row})
    extended=sorted(extended);extended_reduced,extended_pivots=reduced_rows(extended,len(monomials))
    radical_minor_certificates=[]
    for j,k in combinations(range(8),2):
        minor=a[j]*b[k]-a[k]*b[j]
        belongs,coeffs,remainder=membership(polynomial_row(minor,variables,mi),extended_reduced,extended_pivots)
        assert belongs
        radical_minor_certificates.append({'columns':[j,k],'minor':str(minor),
                                           'in_certified_radical_quadratic_span':True,
                                           'extended_reduced_generator_coefficients':[[i,str(c)] for i,c in enumerate(coeffs) if c]})
    assert len(rows)==242 and len(pivots)==103 and len(unresolved)==8
    assert len(radical_minor_certificates)==28
    print('ALL28 maximal minors certified in radical(I), hence every numerical solution has rank at most1',flush=True)
    contraction=contraction_certificate(edges,C)
    schmidt=schmidt_certificate(edges)
    examples=constant_representatives(edges,R)
    print('PASS all1000 contraction triples, five symbolic Schmidt minors, and actual constant ranks0,1,3,10',flush=True)
    polynomials=[]
    for i in range(reduced.rows):
        polynomials.append(str(S.factor(sum(reduced[i,j]*variables[a]*variables[b]
                                          for j,(a,b) in enumerate(monomials)))))
    result={'N':5,'basis_edges':[[a+1,b+1] for a,b in edges],
            'image_normal_form':['e12','e13'],'all_16_entries_unrestricted':True,
            'domain_columns':[[a+1,b+1] for a,b in edges[2:]],
            'variables':[str(v) for v in variables],'K_entries':[[i,j,str(v)] for (i,j),v in K.todok().items()],
            'K_squared_zero_identically':True,'full_coefficient_nonzero_entry_counts':counts,
            'distinct_normalized_quadratic_generators':len(rows),'quadratic_span_rank':len(pivots),
            'quadratic_monomials':[[a,b] for a,b in monomials],
            'raw_rows':[[[j,v] for j,v in row] for row in rows],
            'raw_row_witnesses':[witnesses[row] for row in rows],
            'reduced_generators':polynomials,'maximal_minor_certificates':certificates,
            'all_maximal_minors_in_quadratic_span':not unresolved,
            'minors_not_in_raw_quadratic_span':len(unresolved),
            'radical_linear_forms':[str(ell) for ell in forced],
            'exact_square_and_cube_radical_witnesses':radical_witnesses,
            'extended_quadratic_span_rank':len(extended_pivots),
            'extended_quadratic_rows':[[[j,int(v)] for j,v in row] for row in extended],
            'extended_rows_additions':[{'linear_form':item['linear_form'],'variable':item['variable'],
                                       'row':[[j,int(v)] for j,v in item['row']]} for item in added],
            'all_28_maximal_minors_in_certified_radical_span':True,
            'radical_minor_certificates':radical_minor_certificates,
            'rank_at_most_one_for_every_complex_numerical_solution':True,
            'global_rank2_exclusion_scope':'Uses the separately proved exhaustive GL5 image normalization for a rank2 constant solution.',
            'complete_contraction_identity_certificate':contraction,
            'uniform_schmidt_rank_certificate':schmidt,
            'constant_rank_representatives':examples,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'README_sha256':hashlib.sha256(Path(__file__).with_name('README.md').read_bytes()).hexdigest(),
            'runtime_seconds':round(perf_counter()-start,6)}
    Path(__file__).with_name('compute_n5_rank2_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('EXACT UNRESTRICTED RANK2 NORMAL FORM EXCLUDED',flush=True)


if __name__=='__main__':main()

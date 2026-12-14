"""Build the tables and certify ranks. Only the coloured cases used in
the archive are dispatched below. The general dimension formulas are in arcs.py and cup_weights.py.
"""
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
from collections import Counter
import json
import sympy as s
import columns,duality
from check_gt import rank,add
from rank_orbits import mat,orbit_ranks

DATA=Path(__file__).resolve().parents[1]/'data'

def canonical(x):
    return json.loads(json.dumps(x,default=int))

def dump(p,o):
    p.write_text(json.dumps(o,ensure_ascii=False,sort_keys=True,indent=2,default=int)+'\n',encoding='utf8')

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def name(z):
    return str(z["N"])+"_"+str(z["r"])+"_"+''.join(map(str,z["shape"]))

def contents(x):
    return {a-i for i,a in enumerate(x) if i==0 or x[i-1]>a}

def sigma(x,d):
    n=len(x)
    return set().union(*(contents(b) for b in product(*(range(x[i+n-d],x[i]+1) for i in range(d)))
                         if all(i>=j for i,j in zip(b,b[1:]))))

def colour(x,r):
    n=len(x)
    w=x[0]-x[-1]
    A=x[:r];B=x[-r:];q=duality.dim(x[r:n-r]);ab=duality.dim(A)*duality.dim(B)
    channels={}
    if A[0]==A[-1] or B[0]==B[-1]:
        channels[tuple(i+j for i,j in zip(A,B))]=[]
    elif r==2:
        k=A[0]-A[1];l=B[0]-B[1];u=A[1]+B[1];e=min(k,l)
        for i in range(e+1):
            channels[(k+l-i+u,i+u)]=[Q(2-f-u,2) if f<=i else Q(f-k-l-u,2)
                                      for f in range(1,e+1)]
    else:
        assert w==2
        k=sum(y==x[-1]+2 for y in A)
        l=sum(y==x[-1]+1 for y in B)
        assert 0<k<r and 0<l<r
        e=min(k,l);d=max(0,k+l-r)
        for i in range(d,e+1):
            ch=(2,)*i+(1,)*(k+l-2*i)+(0,)*(r+i-k-l)
            channels[tuple(y+2*x[-1]+1 for y in ch)]=[
                Q(f-3,2)-x[-1] if f<=i else Q(k+l-1-f,2)-x[-1] for f in range(d+1,e+1)]
    assert sum(duality.dim(ch) for ch in channels)==ab
    z2={-Q(y,2) for ch in channels for y in contents(ch)}
    drop={str(t):sum(duality.dim(w) for w,v in channels.items() if t not in v)
          for t in sorted(set().union(*map(set,channels.values())))}
    assert set(map(Q,drop))<=z2 and all(0<u<ab for u in drop.values())
    return ab,q,z2,drop,channels

def certify_ranks(z,reuse=None):
    ll=z['shape']+[0]*(z['N']-len(z['shape']))
    r=z['r']; h=len(z['first'])-1
    ab,q,z2,drop,channels=colour(ll,r)
    assert q*q==z['generic_dimension'] and len(z['bottom'])==ab*q
    D=ab*q
    certificate={}
    for t in z['roots']:
        allops=z['solutions'][t]
        top=allops[str(h)]
        cr=drop.get(t,ab)
        ranks=set(range(0,q*cr+1,cr))
        assert len(top)==q*q
        if q==1: assert top[0]['ranks']==[cr]*3
        parts={int(j):a for j,a in allops.items() if int(j)<h}
        record={}
        for j,a in parts.items():
            if len(a)==1:
                groups={'line':[a[0]['ranks']]}
            else:
                # The full non-scalar space in these cases is C + sl_m.
                f=columns.closed(z['N'],r,z['shape'])
                rows=[x for x in f['records'] if x['v']==t and x['j']==j]
                assert len(rows)==1 and rows[0]['p']==1
                groups=orbit_ranks(z,a) if reuse is None else reuse[t]['directions'][str(j)]
            record[str(j)]=groups
            for orbits in groups.values():
                for u,b,c in orbits:
                    if j==0:assert u==z['dimension']
                    ranks.add(u)
                    if b<D and c<D:
                        # D_alpha tensor D_beta is irreducible in all such examples.
                        assert cr==ab and len(channels)==1 and b%ab==c%ab==0
                        ranks.update(u+i for i in range(0,min(D-b,D-c)+1,ab))
        multiple=None
        if len(parts)>1:
            assert len(parts)==2
            if 0 in parts:
                multiple=dict(reason='identity plus positive degrees',rank=z['dimension'])
            else:
                assert all(len(a)==1 and a[0]['ranks'][1]==D for a in parts.values())
                W=add(*[(1,mat(a[0])) for a in parts.values()])
                multiple=dict(reason='two nonzero lines scaled to coefficients one',rank=rank(W))
                ranks.add(multiple['rank'])
        certificate[t]=dict(directions=record,combined=multiple,ranks=sorted(ranks))
    return certificate

def small_checks(z):
    v=s.Symbol('v')
    from sympy.matrices.normalforms import smith_normal_form
    roots={};dims=Counter()
    def key(j,r):
        dims[j]+=r
    for entry in z['sectors'] if 'sectors' in z else z['pencils']:
        j=entry['j'];d=entry.get('degree',1)
        c=entry.get('copies',entry.get('dim'))
        A=s.Matrix(entry['A']) if entry['A'] else s.zeros(0,c)
        B=s.Matrix(entry['B']) if entry['B'] else s.zeros(0,c)
        assert A.cols==B.cols==c
        W=smith_normal_form(A+v*B,domain=s.QQ.poly_ring(v))
        P=[s.Poly(W[i,i],v) for i in range(min(W.shape)) if W[i,i]]
        key(j,(c-len(P))*d)
        R=Counter()
        for pol in P:
            rr=s.roots(pol.as_expr(),v)
            assert sum(rr.values())==pol.degree() and all(k==1 for k in rr.values())
            for t,k in rr.items():R[str(t)]+=int(k)
        if 'sectors' in z:assert R==entry['roots']
        for t,k in R.items():roots.setdefault(t,Counter())[str(j)]+=k*d
    assert sum(dims.values())==z['generic_dimension'] and roots==z['roots'],(name(z),dims,roots)

def table(z,other,rankdata):
    n=z['N'];r=z['r'];ll=z['shape']+[0]*(n-len(z['shape']))
    ab,q,z2,drop,channels=colour(ll,r)
    z1={-Q(a+b,2) for a,b in product(sigma(ll,r),sigma(ll,n-r))}
    h=sum(ll[:r])-sum(ll[-r:])
    assert len(z['first'])==h+1
    grade=[0]*h+[q*q]
    rates=z['roots']
    assert set(map(Q,rates))<=z1
    evidence=['independent rational GT, full auxiliary residual and Smith']
    if ll[0]-ll[-1]<=2:
        f=columns.check(n,r,z['shape'],z)
        evidence.append('closed list with binomial multiplicities')
    else:f=None
    if other:
        for key in ('first','generic_dimension','dimension','roots'):
            assert other[key]==z[key],(name(z),key)
        evidence.append(other.get('method','exterior species, all multiplicity copies'))
        if f:columns.check(n,r,z['shape'],other)
    assert len(evidence)>=2,(name(z),evidence)
    import arcs,sumrule
    a=arcs.study(n,r,z['shape'])
    assert canonical(a['roots'])==rates
    orders=sumrule.check(a)
    evidence.extend(['two noncrossing matching formulas','order of the highest scalar factor'])
    vals={}
    for t in sorted(rates,key=Q):
        delta=sum(rates[t].values())
        jj=[k+rates[t].get(str(i),0) for i,k in enumerate(grade)]
        assert sum(jj)==delta+q*q
        vals[t]=dict(delta=delta,scalar_order=orders[t],total=sum(jj),graded_kernel=jj,extra_by_degree=rates[t],
                     top_colour_rank=drop.get(t,ab),ranks=rankdata[t]['ranks'])
    allvals=z1|z2
    return dict(id=name(z),N=n,r=r,shape=z['shape'],dimension=z['dimension'],h=h,q=q,
                convention='evaluation v in L+(z;-v), primitive crossings; entries use v, not 2v',
                first_by_degree=z['first'],generic_graded_kernel=grade,generic_dimension=q*q,
                generic_ranks=list(range(0,q*ab+1,ab)),colour_degree=len(next(iter(channels.values()))),
                colour_full_rank=ab,colour_rank_drops=drop,
                colour_only={t:dict(ranks=list(range(0,q*u+1,u)),graded_kernel=grade) for t,u in drop.items() if t not in rates},
                Z1=list(map(str,sorted(z1))),Z2=list(map(str,sorted(z2))),
                excluded_dimension_candidates=list(map(str,sorted(allvals-set(map(Q,rates))))),
                exclusion='Paper I, Theorems 2, 12 and 14, scalar product formula and independent Smith factors',
                exceptional=vals,closed_records=f['records'] if f else None,
                rank_status='complete over C, including zero; see rank_certificates.json',
                checks=evidence,independent_match=True)

def legacy(cases,old):
    data={a['id']:a for a in cases}
    for z in old['snapshot']['known_models']:
        t=data[name(z)]
        assert z['dimension']==t['dimension'] and t['generic_dimension']==z['generic_dimension']
        assert t['first_by_degree']==[j['first_dimension'] for j in z['graded']]
        assert {k:e['total'] for k,e in t['exceptional'].items()}==z['special_dimensions']
        assert t['generic_ranks'][1:]==z['nonzero_generic_ranks']
        for j,x in enumerate(z['graded']):
            assert x['extra_directions']=={k:e['extra_by_degree'][str(j)] for k,e in t['exceptional'].items() if str(j) in e['extra_by_degree']}

def grid_summary(grid):
    cnt=Counter()
    for z in grid.values():
        n,r,lam=z['N'],z['r'],z['shape']
        if max(lam)-min(lam+[0]*(n-len(lam)))<=2:
            columns.check(n,r,lam,z)
            cnt['closed']+=1
        small_checks(z)
        cnt['flag_basis' if 'method' in z else 'species']+=1
    return dict(cnt)

def assemble(models,grid,legacy_input,reuse=None):
    info=grid_summary(grid)
    cases=[];certs={}
    for k,z in sorted(models.items()):
        small_checks(z)
        rd=certify_ranks(z,None if reuse is None else reuse[k])
        certs[k]=rd
        cases.append(table(z,grid.get(k),rd))
    legacy(cases,legacy_input)
    info.update(models=len(cases),legacy=10,exceptional_fibres=sum(len(a['exceptional']) for a in cases),
                colour_only=sum(len(a['colour_only']) for a in cases),
                simultaneous=sum(len(t['extra_by_degree'])>1 for a in cases for t in a['exceptional'].values()))
    return canonical(dict(schema=2,summary=info,cases=cases)),canonical(certs)


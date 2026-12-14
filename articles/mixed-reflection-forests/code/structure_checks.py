"""Checks of the dimension, character and rank results in Papers I-III.
Default builds no snapshot. --audit-bottom regenerates the optional
larger bank of lowest-vector restrictions.  The normal release verifier
rechecks every stored pencil in that bank and rebuilds selected matrices.
"""
from collections import Counter
from fractions import Fraction as Q
from catalog import canonical,load,dump,DATA,name,small_checks
from check_gt import rank
import arcs,sumrule,cup_weights,spectral,middle,pierione,overlays

def get(k):return load(DATA/(k+'.json'))

def cases():
    seen={}
    for source in ('gt','species','rectangles','bottom_audit','flags'):
        for z in get(source).values():
            k=name(z)
            if k in seen:
                for field in ('N','r','shape','roots','generic_dimension','dimension','first'):
                    assert z[field]==seen[k][field],(k,field)
            seen[k]=z
    return seen

def system(include_paths):
    bank=cases();counts=Counter();rows={}
    chain=get('chain')
    chain['5_2_3321']=get('collision')['polynomials']
    for k,z in sorted(bank.items()):
        inp=z['N'],z['r'],z['shape']
        s=arcs.study(*inp,details=True)
        assert canonical(s['roots'])==z['roots'] and s['generic_dimension']==z['generic_dimension'],k
        orders=sumrule.check(s)
        if k in chain:assert orders==chain[k][-1]['orders']
        recs={(j['v'],tuple(b['nu'])):b for j in s['jumps'] for b in j['records']}
        counts['models']+=1;counts['jumps']+=len(s['jumps'])
        counts['extra_labels']+=len(recs);counts['scalar_orders']+=sum(orders.values())
        for j in s['jumps']:
            for q in j['records']:
                if 'cup_table' in q:
                    counts['middle_cuts']+=1
                    counts['diagrams']+=len(q['cup_table']['terms'])
        rows[k]=dict(N=z['N'],r=z['r'],shape=z['shape'],generic_dimension=s['generic_dimension'],
                     u_intervals=s['u_intervals'],roots=s['roots'],orders=orders,
                     colour=s['colour'],extra_labels=len(recs))
        if include_paths:
            p=spectral.solve(*inp)
            assert canonical(p['roots'])==z['roots']
            for a in p['records']:
                counts['path_labels']+=1
                if 'colour_cut' in a:
                    c=a['colour_cut']
                    counts['colour_tests']+=1
                    L=tuple(z['shape'])+(0,)*(z['N']-len(z['shape']))
                    alpha=L[:z['r']];u=int(-2*Q(a['v']));b=c['row']-1
                    assert spectral.pattern_minima(alpha,a['gamma'],u,b,c['length'])==(c['minimum'],c['restricted'])
                    minimum=sum(h>=u for h in arcs.threshold(alpha,a['gamma']))-sum(u+i<d for i,d in enumerate(a['gamma']))
                    assert minimum==c['minimum']
                if not a['survives']:counts['rejected']+=1;continue
                row=recs.pop((a['v'],a['nu']))
                for v in ['dimension','j','rho','gamma']:assert a[v]==row[v]
            assert not recs
    for case in get('jump_table')['cases']:
        c=rows[case['id']]['colour']
        assert c['degree']==case['colour_degree']
        loss={str(-Q(u,2)) for e in c['drops'] for u in range(e['first_u'],e['last_u']+1)}
        assert loss==set(case['colour_rank_drops'])
    if not include_paths:return canonical(rows)
    return canonical(dict(summary=counts,models=rows))

def examples():
    out={}
    out['exact_coloured_paths']=[overlays.check(*a) for a in
       [((2,1,0),0,1),((3,2,1,0),0,1),((3,1,0),0,2),((3,1,1,0),0,2)]]
    out['projector_ranks']=[next(middle.summary(r)) for r in [(2,1,0),(3,2,1,0)]]
    assert out['projector_ranks'][0]['one_side']==19
    out['first_layer']={}
    for g in [(5,1,[2,1,1]),(4,2,[2,1,1]),(5,2,[3,2,2,1])]:
        a,b=pierione.one(*g,socle_limit=0)
        z=arcs.study(*g)
        assert b=={t:d[z['h']-1] for t,d in z['roots'].items() if z['h']-1 in d}
        out['first_layer'][str(g)]=a
    # Direct ordinary exchange by solving the two-action intertwining
    # relation below. This value is independent of the two Pieri tests.
    out['ordinary_reverse_image']=ordinary()
    assert out['ordinary_reverse_image']==8
    out['wide']=sumrule.profile(7,2,[10**10,10**10-42,10**9,30042,524,55,1])
    out['labels']={k:arcs.study(*g,details=True) for k,g in [
        ('critical',(6,1,[3,2,2,1])),('collision',(5,2,[3,3,2,1])),
        ('coupled',(6,2,[3,3,2,1,1])),('drop',(6,3,[3,3,2,1,1]))]}
    return canonical(out)

def ordinary():
    # Target W(-t) tensor W^*(t). Check an explicit full-rank-on-its-image
    # matrix against both RTT coefficients, in the original unbraided order.
    from sanity import kron,eye
    from check_gt import gt,add,compose
    rho=(2,1,0);n=len(rho);t=Q(-1,2);E,w=gt(n,rho);d=len(w)
    Z=pierione.exchange_image(rho,t)
    U={(i,j):kron(add((1,E[j,i]),(t if i==j else 0,eye(d))),eye(d),d) for i,j in E}
    V={(i,j):kron(eye(d),add((-1,{(l,k):x for (k,l),x in E[j,i].items()}),(-t if i==j else 0,eye(d))),d) for i,j in E}
    def mat(a,b,i,j):return add(*[(1,compose(a[i,k],b[k,j])) for k in range(n)])
    for i,j in E:
        G=add((1,U[i,j]),(1,V[i,j]))
        assert compose(G,Z)==compose(Z,G)
        assert compose(mat(U,V,i,j),Z)==compose(Z,mat(V,U,i,j))
    return rank(Z)

def partial(z,ground):
    from duality import spectra,dim
    import sympy as sp
    for a in z['sectors']:
        assert dim(a['eta'])==a['degree']
        A,B=sp.Matrix(a['A']),sp.Matrix(a['B'])
        f,roots=spectra(A,B,False)
        assert not f and {str(t):int(v) for t,v in roots.items()}==a['roots']
    for j in z.get('tested_degrees',[z.get('j')]):
        expect={t:d[str(j)] for t,d in ground['roots'].items() if str(j) in d}
        actual=Counter()
        weight=0
        for a in z['sectors']:
            if a.get('j',j)!=j:continue
            weight+=a['copies']*a['degree']
            for t,k in a['roots'].items():actual[t]+=k*a['degree']
        assert weight==ground['first'][j] and dict(actual)==expect
        if 'j' in z:assert expect==z['roots']
        else:assert expect=={t:d[str(j)] for t,d in z['roots'].items() if str(j) in d}

def check(mode,log):
    bank=get('bottom_audit')
    if mode=='quick':
        assert system(False)==get('structure')['models']
    else:
        assert system(True)==get('structure')
    log('Two arc tests, scalar orders and multiplicities MATCH',get('structure')['summary'])
    if mode!='quick':
        assert examples()==get('examples')
        log('Positive path weights and characters, projection and exchange MATCH')
    for z in bank.values():small_checks(z)
    import rectangles
    for z in get('rectangles').values():
        small_checks(z)
        rectangles.compare(z['N'],z['r'],len(z['shape']),z['shape'][0],z)
    for z in list(get('highest').values())+[get('critical')]:partial(z,bank[name(z)])
    log('Stored bottom, rectangle and highest-vector Smith forms MATCH')
    import attainable,projective
    coll=get('collision')
    assert canonical(projective.classify(coll['gt']))==coll['ranks']
    for k,z in get('rank_progressions').items():
        if mode=='full' or k in ('4_2_22@0','4_2_431@-1') or (mode=='core' and k=='5_2_3321@-1/2'):
            name0,v=k.split('@');n,r,sh=name0.split('_')
            y=attainable.solve(int(n),int(r),list(map(int,sh)),v)
            assert canonical(y)==z,k
    log('Joint rank strata and univariate Smith pencil MATCH')
    if mode=='quick':return
    import highest,critical,bottom,scalar_rank,rectcheck
    sel=list(get('scalar_ranks'))+['5_1_211'] if mode=='full' else ['5_1_211','6_3_33211']
    for k in sel:
        z=bank[k]
        assert canonical(bottom.compute(z['N'],z['r'],z['shape']))==z,k
    log('Rebuilt bottom GT matrices',len(sel))
    for k,z in get('scalar_ranks').items():
        if mode=='full' or k in ('5_2_3321','4_2_431','6_3_33211'):
            assert canonical(scalar_rank.scalar(z['N'],z['r'],z['shape']))==z,k
            log('Full scalar directions and all their rank supports MATCH',k)
    assert canonical(critical.critical())==get('critical')
    log('Independent exterior calculation of 505 MATCH')
    for k,z in get('highest').items():
        if mode=='full' or k=='5_2_3321':
            assert canonical(highest.check(z['N'],z['shape'],z['tested_degrees']))==z,k
            log('Independent full highest vectors MATCH',k)
    for k,z in get('rectangles').items():
        if mode=='full' or k in ['N4r2D2w4','N5r2D3w3']:
            assert rectcheck.check(z['N'],z['r'],len(z['shape']),z['shape'][0])==z,k
            log('Raising minors MATCH',k)
    if mode=='full':
        import check_gt,chain
        assert canonical(check_gt.analyse(5,2,[3,3,2,1]))==coll['gt']
        assert canonical(chain.chain_record(5,2,[3,3,2,1]))==coll['polynomials']
        log('Independent GT and scalar polynomial sequence for 3321 MATCH')

if __name__=='__main__':
    import sys
    if not __debug__:raise RuntimeError('assertions required')
    if sys.argv[1:]==['--audit-bottom']:
        import bottom
        for k,z in get('bottom_audit').items():
            assert canonical(bottom.compute(z['N'],z['r'],z['shape']))==z,k
            print(k,'MATCH',flush=True)
    elif not sys.argv[1:]:
        check('full',lambda *a:print(*a,flush=True))
    else:raise ValueError(__doc__)


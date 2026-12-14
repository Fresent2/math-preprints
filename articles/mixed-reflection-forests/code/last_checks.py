"""Additional end-to-end check of the lattice, projected pole and torus formulas."""
from fractions import Fraction as Q
from itertools import accumulate
from catalog import canonical,load,dump,DATA
import lattice,residues,rank_torus

def run(full,log=print):
    # Lattice versus the two-stage enumeration, plus the polynomial orders.
    bank=load(DATA/'structure.json')['models']
    chains=load(DATA/'chain.json')
    chains['5_2_3321']=load(DATA/'collision.json')['polynomials']
    tallies={}
    for k,z in bank.items():
        n,r,shape=z['N'],z['r'],z['shape']
        h=sum(shape[:r])-sum(shape[n-r:])
        for v in z['roots']:
            a=lattice.evaluate(n,r,shape,int(-2*Q(v)),True)
            assert a['order']==z['orders'][v]
            for node in a['nodes']:
                assert all(a['nodes'][i]['weight']<node['weight'] for i in node['requires'])
            D=list(accumulate(sorted(g['weight'] for g in a['nodes'])))
            ords=[sum(x>h-j for x in D) for j in range(h+1)]
            if k in chains:assert ords==[d['orders'].get(v,0) for d in chains[k]]
            if len(a['labels'])>a['order']+1:
                tallies[k+'@'+v]=dict(order=a['order'],prefixes=D,nodes=a['nodes'],labels=a['labels'])
    log('All ideal lattices, weights and scalar orders MATCH')
    ref=load(DATA/'residues.json')
    compare=load(DATA/'scalar_ranks.json')
    out={}
    for k,z in ref.items():
        if not full and k not in ('4_2_22','5_2_3321'):continue
        args=z['N'],z['r'],z['shape']
        y=canonical(residues.check(*args,entries=True))
        out[k]=rank_torus.compute(*args,True,y)
        if k!='5_2_3321':
            for rec in y['points'].values():
                for line in rec['lines']:del line['matrix']
        assert y==z,k
        if k in compare:
            for v,rec in out[k].items():
                stored=compare[k]['parameters'][v]
                for field in ('scope','ranks','colour_rank'):
                    assert rec[field]==stored[field],(k,v,field,rec,stored[field])
        log('Endpoint coefficients, full equations, Casimir weights, ranks MATCH',k)
    return canonical(dict(collision_lattices=tallies,rank_supports=out))

def verify(mode,log):
    ref=load(DATA/'lattice_ranks.json')
    if mode=='quick':return
    ans=run(mode=='full',log)
    assert ref['collision_lattices']==ans['collision_lattices']
    for k,a in ans['rank_supports'].items():assert a==ref['rank_supports'][k],k
    if mode=='full':assert ans==ref

if __name__=='__main__':
    verify('full',lambda *a:print(*a,flush=True))


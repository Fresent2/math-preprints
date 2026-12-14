"""Universal realization of the scalar grading. A tree is [weight, children].
Children precede their parent. All integer intervals use distinct endpoints.
"""
from collections import Counter
from lattice import evaluate,poset
from arcs import prepare,diagnostics,study,labels
from math import comb

def check_nodes(nodes):
    # Transitive closure and direct predecessor calculation.
    U=[]
    for i,z in enumerate(nodes):
        p=set(z['requires']);a=set()
        for j in p:
            assert j<i
            a|=U[j]
        U.append(p|a)
        children=p-a
        assert z['weight']>=1+sum(1+nodes[k]['weight'] for k in children)
    for i in range(len(nodes)):
        ancestors=[j for j,p in enumerate(U) if i in p]
        assert all(x in U[y] for x,y in zip(ancestors,ancestors[1:]))
    def tree(i):
        kids=U[i]-set().union(*(U[k] for k in U[i]))
        return [nodes[i]['weight'],sorted(tree(j) for j in kids)]
    return sorted(tree(i) for i in set(range(len(nodes)))-set().union(*U))

def realize(forest,r=None):
    ends=[]
    def draw(T,start):
        w,children=T
        assert isinstance(w,int) and w>=1+sum(c[0]+1 for c in children)
        ends.append((start,start+w))
        x=start+1
        for child in children:x=draw(child,x)
        return start+w+1
    x=0
    for tree in forest:x=draw(tree,x)
    a=len(ends);r=r if r is not None else a or 1
    assert r>=max(1,a)
    if not ends:return dict(N=2*r,r=r,shape=[0]*(2*r),u=0)
    M=sorted((x+i for i,j in ends),reverse=True)
    Y=sorted(x+j for i,j in ends)
    u=Y[-1]+1-a
    alpha=[Y[-1]+1]*r
    mu=[t+i+1 for i,t in enumerate(M)]
    beta=[u+i-y for i,y in enumerate(Y)]+[0]*(r-a)
    shape=alpha+mu+beta
    assert all(t>=v for t,v in zip(shape,shape[1:])) and beta[-1]==0 and u-min(M)<=min(mu)
    output=dict(N=2*r+a,r=r,shape=shape,u=u)
    g=poset(output['N'],r,shape,u)
    def can(f):return sorted([t,can(children)] for t,children in f)
    assert check_nodes(g)==can(forest)
    return output

def verify():
    from catalog import load,DATA
    from fractions import Fraction as Q
    count=Counter()
    for k,z in load(DATA/'structure.json')['models'].items():
        for v in z['roots']:
            args=z['N'],z['r'],z['shape'],int(-2*Q(v))
            model=poset(*args)
            f=check_nodes(model)
            a=realize(f,z['r'])
            L,_,h,*_=prepare(a['N'],a['r'],a['shape'])
            b=evaluate(a['N'],a['r'],a['shape'],a['u'],True)
            L2,_,h2,*_=prepare(*args[:3])
            d=evaluate(*args,True)
            assert Counter(h-q['j'] for q in b['labels'])==Counter(h2-q['j'] for q in d['labels'])
            assert all(not l['rho'] or l['gamma'][0]<=l['rho'][-1] for l in
                       labels(a['N'],a['r'],a['shape'],a['u'],True))
            count[len(model)]+=1
    for r in range(1,9):
        a=realize([[1,[]] for _ in range(r)])
        graph=evaluate(a['N'],r,a['shape'],a['u'])
        assert sorted(graph['polynomial_by_degree'].values())==sorted(comb(r,i) for i in range(r+1))
        a=realize([[2**i,[]] for i in range(r)])
        g=evaluate(a['N'],r,a['shape'],a['u'])
        assert len(g['polynomial_by_degree'])==2**r
    return dict(count)

if __name__=='__main__':
    import json,sys
    if len(sys.argv)==1:print('forest realization checks',verify())
    else:print(json.dumps(realize(json.loads(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else None),indent=2))


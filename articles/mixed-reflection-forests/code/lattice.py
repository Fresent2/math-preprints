"""The poset of all scalar labels. The order is inner arc before outer arc.
Each node contains either a middle arc, or one or two outer arcs whose
opening positions form one reflection orbit in the auxiliary diagram.
"""
from arcs import prepare,match,diagnostics,flip,recover,move,labels
from sumrule import order
from collections import Counter

def poset(n,r,shape,u):
    L,m,h,A,M,B=prepare(n,r,shape);c=u-1-m
    z=diagnostics(n,r,L,u)
    p=z['p'];q=z['q'];Y=flip(B,c)
    outer,_=match(M+B,Y[:p])
    base={x:y for x,y in z['base_arcs']}
    assert sorted((x,y) for x,y in outer if x in M)==sorted(z['middle_arcs'])
    assert {x for x,y in outer if x in B[:q]}==set(base)
    groups={}
    for x,y in outer:
        if x in M:key=x
        elif x in base:key=min(x,c-base[x])
        else:continue
        groups.setdefault(key,[]).append((x,y))
    nodes=[]
    for key,arcs in groups.items():
        if key in base:assert {x for x,y in arcs}=={key,c-base[key]}
        nodes.append(dict(kind='middle' if key in M else 'base',arcs=tuple(arcs),
                          weight=sum(y-x for x,y in arcs)))
    nodes.sort(key=lambda w:(w['kind']=='base',
        w['weight'] if w['kind']=='middle' else base[w['arcs'][0][0]]-w['arcs'][0][0],w['arcs']))
    for i,vertex in enumerate(nodes):
        needed=[]
        for j,other in enumerate(nodes):
            if any(a<x<y<b for a,b in vertex['arcs'] for x,y in other['arcs']):
                assert j<i
                needed.append(j)
        vertex['requires']=tuple(needed)
    assert len(nodes)==order(n,r,shape,u)
    return nodes

def ideals(nodes):
    def rec(i,S):
        if i==len(nodes):
            yield S
            return
        yield from rec(i+1,S)
        if all(k in S for k in nodes[i]['requires']):
            yield from rec(i+1,S+(i,))
    yield from rec(0,())

def evaluate(n,r,shape,u,verify=False):
    L,m,h,A,M,B=prepare(n,r,shape);c=u-m-1
    nodes=poset(n,r,shape,u)
    Y=flip(B,c)
    result=[]
    for sel in ideals(nodes):
        pairs=[p for i in sel for p in nodes[i]['arcs']]
        X2,Y2=move(M+B,Y,pairs)
        nu=recover(X2);gamma=recover(flip(Y2,c),-m)
        j=h-sum(nodes[i]['weight'] for i in sel)
        result.append(dict(ideal=sel,nu=nu,gamma=gamma,j=j))
    if verify:
        assert sorted((v['nu'],v['gamma'],v['j']) for v in result)==sorted(
            (v['nu'],v['gamma'],v['j']) for v in labels(n,r,L,u,True))
        for a in result:
            for b in result:
                assert all(x<=y for x,y in zip(a['nu'],b['nu']))==(set(a['ideal'])<=set(b['ideal']))
    return dict(order=len(nodes),nodes=nodes,labels=result,
                polynomial_by_degree=dict(Counter(a['j'] for a in result)))

if __name__=='__main__':
    import sys,json
    n,r,u,*shape=map(int,sys.argv[1:])
    print(json.dumps(evaluate(n,r,shape,u,True),indent=2))


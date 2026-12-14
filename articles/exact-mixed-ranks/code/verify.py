"""Reproduce the certificates. No third-party modules, network or random choices."""
from pathlib import Path
import argparse, json, platform, sys, time
from itertools import product
from fractions import Fraction as Q
from math import comb
from loops import Strings,schur,level,newton
from walks import read_colours,one_copy_columns,coloured_pair,Walk
from columns import certificate,spectrum,at_rank,joint_width
from cycles import binary,mixed,cycle_basis, joint
from reference import validate, calculate
from query import solve
from bands import bands,expand,short,check_large,bounds,T
from hooks import formula,partitions,weights,heads,nil_triples
from exterior import matrix_test,check_nil,shift_rank
ROOT = Path(__file__).resolve().parents[1]


def strings():
    rows = []
    cases=[(2,1,(1,),'0',[0,1,2]),(2,1,(1,),'1',[0,1]),
           (3,1,(1,),'0',[0,1,3]),(3,1,(1,),'2/7',[0,1]),
           (2,1,(2,),'-1/2',[0,1,3]),(2,1,(2,),'0',[0,1,2]),
           (2,1,(1,1),'3/2',[0,1]),(2,1,(2,1),'-1',[0,1,2]),
           (2,0,(1,),'3',[0,1,2])]
    for N,r,L,t,expected in cases:
        env = Strings(N,r)
        D=schur(N,L)
        n=sum(L)
        Y=env.young(L)
        assert (Y@Y).terms==Y.terms and Y.trace()==D
        P,s,coef=read_colours(env,L,t)
        probe={}
        if n==1:
            U,ss,cc=env.projector(L,t)
            assert cc==coef and s==ss and P.w==U.entries()
            if N==2 and r:
                for k,d in [(1,2),(1,3),(2,2)]:
                    probe[str((k,d))]=coloured_pair(P,s,N,k,d)
                assert env.pair(n,U,1,1)==[0,s]
        mats=one_copy_columns(P,N**n)
        actual=spectrum(mats,D)
        assert actual==expected,(L,t,actual)
        test=solve(N,r,L,Q(t),'gt')
        assert actual==test['ranks']
        if D>=3 and s==2:
            gain=[certificate([mats],[2],w)['gain'] for w in (1,2,3)]
            assert gain==([2,1,0] if 2 not in actual else [1,1,1])
            probe['two']=gain
            if 2 not in actual:
                probe['at_d_5']=certificate([mats],[2],2,[1])
                assert probe['at_d_5']['gain']==1
        rows.append(dict(N=N,r=r,shape=L,t=t,D=D,s=s,coeff=list(map(str,coef)),
                         ranks=actual,probe=probe))
    return rows


def diagonal(row):
    return {(i,i):v for i,v in enumerate(row) if v}


def compressed():
    from short_walks import count
    skew=[{(i,j):1,(j,i):-1} for i,j in [(0,1),(0,2),(1,2)]]
    sym=[{(0,0):1},{(0,1):1,(1,0):1},{(1,1):1}]
    B=[[diagonal([1,0]),diagonal([0,1])],[diagonal([1,1]),diagonal([1,-1])],
       [diagonal([1,1]),diagonal([2,3])]]
    cases=[]
    for b,k,w,tail in [([skew],[1],4,[0]),([sym],[1],4,[0]),([sym,skew],[1,2],2,[0,0]),
                        ([sym,skew],[2,2],2,[1,0]),(B,[1,1,2],3,[0,0,0]),(B,[2,2,1],3,[0,0,0])]:
        x=count(b,k,w,tail)
        y=certificate(b,k,w,tail)
        assert all(x[t]==y[t] for t in x)
        cases.append([k,x])
    full=count([skew],[2])
    assert full['gain']==full['states']==13366
    return dict(full_width=full,comparisons=cases)


def rectangular():
    # Two independent decisions on a common colour set, including k_i=0.
    small = [[{(0,0):1},{}],[{},{(0,0):1}],[{(0,0):1},{(0,0):1}]]
    cases=[]
    for group,expected in [(small,{(0,0,0),(0,1,1),(1,0,1),(1,1,0),(1,1,1)}),
        ([[diagonal([1,0]),diagonal([0,1])],[diagonal([1,1]),diagonal([1,-1])],
          [diagonal([1,1]),diagonal([2,3])]],{(0,0,0),(1,2,2),(2,1,2),(2,2,1),(2,2,2)})]:
        b,c=binary(group)
        d={k for k in product(range(max(max(t) for t in expected)+1),repeat=3)
                  if at_rank(group,k)}
        assert d==expected==b|{(0,0,0)}
        assert joint(group)[0]==expected
        cases.append(dict(values=sorted(d),binary=c))
    # Every nonzero 3-by-3 skew matrix has rank two.
    skew=[{(i,j):1,(j,i):-1} for i,j in [(0,1),(0,2),(1,2)]]
    assert certificate([skew],[1],level(3,1))['gain']==0
    assert certificate([skew],[2],1)['gain']>0  # rank two is the maximum, attained by a basis matrix.
    # A nonmonomial rank-one equation in three coefficients.
    sym=[{(0,0):1},{(0,1):1,(1,0):1},{(1,1):1}]
    pos=certificate([sym],[1],4)
    assert pos['gain']==9
    # A rank jump is not a Cartesian product of the marginal rank sets.
    shared3 = [[{(0,0):1},{},{}],[{},{(0,0):1},{}],
               [{(0,0):1},{(0,0):1},{(0,0):1}]]
    # First two outputs zero, third nonzero is possible. One cap has two variables.
    assert certificate(shared3,[0,0,1],2)['gain']==1
    # Nonreal directions and projective infinity are both accounted for.
    pencil=[[diagonal([1,1]),{(0,1):-1,(1,0):1}],[diagonal([1,1]),{}]]
    actual,split=binary(pencil)
    assert actual=={(2,2),(2,0),(1,2)}
    assert joint(pencil)[0]==actual|{(0,0)}
    # Binary width lower bounds for unrestricted spaces.
    sharp=[]
    for k in range(2,8):
        X=[diagonal([1]*(k+1)),{(j,j+1):1 for j in range(1,k)}]
        gains=[certificate([X],[k],a)['gain'] for a in (k,k+1)]
        assert gains[0]>0 and not gains[1]
        sharp.append([k,gains])
    return dict(pairs=cases,skew=[0,2],symmetric=pos,nonreal=split,sharp=sharp)


def complete_spaces():
    checked=[]
    for N,r,L,t,A in [(3,1,(2,1),'-1/2',[0,1,4]),(3,1,(2,1),'1/2',[0,1,3]),
                        (4,2,(2,2),'0',[0,1,2,20]),(5,2,(2,2,1),'0',[0,1,42]),
                        (3,1,(1,1),'1/2',[0,1,3]),(2,1,(2,1),'-1',[0,1,2]),
                        (4,1,(3,2,2,1),'-3/2',None),(4,2,(1,1,1,1),'0',[0,1]),
                        (3,0,(2,),'2/3',list(range(7)))]:
        if A is None:
            # Diagonal twist of the hook. Check the parameter before using the shortcut.
            assert solve(N,r,L,Q(t))['ranks']==solve(4,1,(2,1,1),Q(-1,2))['ranks']
            continue
        result=solve(N,r,L,Q(t),'gt')
        assert result['ranks']==A
        checked.append([N,r,L,t,result])
    return checked


def hook_short():
    out = []
    for h in range(11):
        vals = []
        for p in product((0,1),repeat=h):
            vals.append(sum(T(p[:j].count(1-a)) for j,a in enumerate(p)))
        assert max(vals)==bounds(h)[1]
    for m in range(2,11):
        x=short(m)
        y=short(m,lambda p:shift_rank(p,3,2))
        assert x==y
        out.append(x)
    previous=json.loads((ROOT/'data/previous.json').read_text())['hook4']
    for m in (2,3,4):
        rec=formula(m)
        assert rec['-1/2']==sorted(expand(bands(m)))
        if m==4:
            for t in ('-1/2','1'):
                assert rec[t]==previous[t]['ranks']
    return out


def exterior_checks(complete):
    res=[]
    for m in range(2,6 if complete else 4):
        e=matrix_test(m,True)
        n=m+2
        q=comb(m,2)
        rt,E,w=calculate(n,1,(2,1,1),['-1/2','1','0'])
        assert len(w)==e['D']
        assert rt=={'-1/2':{1:m*m,2:q*q},'1':{1:1,2:q*q},'0':{2:q*q}}
        e['GT']=rt
        for name,(l,k,M,L,R,t) in e['ranks'].items():
            assert t in expand(bands(m))
            if name=='root':
                assert k==1
            if name=='nilpotent':
                assert k==nil_triples((m-1,))
            if name=='opposite':
                assert k==T(m//2)*(m-m//2)
            if name=='two_blocks':
                assert k==2
            if name=='mixed':
                j=() if m==2 else (m-2,)
                assert k==nil_triples(j)+heads(weights(j,2))
            if name=='collision':
                j=() if m==4 else (m-4,)
                assert k==nil_triples(j)+3*heads(weights(j,2))+1
        res.append(e)
    return res


def normalized(obj):
    return json.loads(json.dumps(obj,ensure_ascii=False))


def task(label,func,save):
    print('checking',label,flush=True)
    path=ROOT/('data/'+label+'.json')
    t=time.perf_counter()
    obj=normalized(func())
    if save:
        path.write_text(json.dumps(obj,ensure_ascii=False,indent=1,sort_keys=True)+'\n',
                        encoding='utf-8',newline='\n')
    assert obj==json.loads(path.read_text(encoding='utf-8')),label
    print('PASS',label,'%.3fs'%(time.perf_counter()-t),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true',help='write newly computed JSON before comparison')
    parser.add_argument('--core',action='store_true')
    a=parser.parse_args()
    print(platform.platform(),sys.version)
    if not __debug__:
        raise RuntimeError('Run without Python -O.')
    start=time.perf_counter()
    def large():
        assert all(check_large(m) for m in range(11,201))
        return dict(range=[11,200],all_pass=True)
    for label,fn in [('strings',strings),('rectangles',rectangular),('short_walks',compressed),
                     ('full_spaces',complete_spaces),('cycles',mixed),
                     ('hook_intervals',hook_short),('inequalities',large),
                     ('nilpotents',lambda:check_nil(12))]:
        task(label,fn,a.save)
    if not a.core:
        task('exterior',lambda:exterior_checks(True),a.save)
        task('full_auxiliary',lambda:validate(True,True),a.save)
    print('PASS',('core' if a.core else 'full'),'%.3fs'%(time.perf_counter()-start))


if __name__=='__main__':
    main()


"""Independent convention checks and rejection tests. No optimizer is imported."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from fractions import Fraction as F
from flint import ctx, arb, arb_mat
from true_jets import exact, require, block, order, angular, identity
from mixed import load_spec, CENTER, PARAM, certify
from param_jets import WIDTH, Jets, DEG, Z5
from verify_family import load_rays, check

ROOT=Path(__file__).resolve().parents[1]/'certificates'


def add(*rows):
    y={}
    for row in rows:
        for k,v in row.items():
            y[k]=y.get(k,0)+v
    return y


def scale(c,row):
    return {k:c*v for k,v in row.items()}


def mul(left,right):
    result={}
    for (i,k),v in left.items():
        for (j,l),w in right.items():
            key=(i+j,k+l)
            result[key]=result.get(key,0)+v*w
    return result


def derivative(g,sign):
    # z=(1+s+t)/2, w=(1+s-t)/2 ; s=z+w-1, t=z-w
    return add({(i-1,k):x*i for (i,k),x in g.items() if i>0},
               {(i,k-1):sign*x*k for (i,k),x in g.items() if k>0})


def full(jet):
    return {(i,2*k):v for (i,k),v in jet.items()}


def casimir(jet,D,ell,u,v,N):
    """Substitute into the two-variable partial differential equation,
    multiplied by z-w. No Gegenbauer or level recursion is used in this test.
    """
    g=full(jet)
    A,B=u/2,v/2
    shell={}
    L={}
    half=exact('1/2')
    z={}; w={}
    for sign in [1,-1]:
        z[sign]={(0,0):half,(1,0):half,(0,1):sign*half}
        w[sign]=add({(0,0):arb(1)},scale(-1,z[sign]))
        dg=derivative(g,sign)
        dd=derivative(dg,sign)
        shell[sign]=mul(w[sign],dg)
        L[sign]=add(mul(mul(z[sign],z[sign]),
                        add(mul(w[sign],dd),scale(-(1+A+B),dg))),
                    scale(-A*B,mul(z[sign],g)))
    eigen=(D*(D-3)+ell*(ell+1))/2
    left=mul({(0,1):arb(1)},add(L[1],L[-1],scale(-eigen,g)))
    right=mul(mul(z[1],z[-1]),add(shell[1],scale(-1,shell[-1])))
    residue=add(left,right)
    for key,x in residue.items():
        if sum(key)<=N-1:
            require(x.contains(0),'Casimir equation at '+str(key))


def reject(fn,*arg):
    try:
        fn(*arg)
    except ValueError:
        return
    raise ArithmeticError('negative control accepted')


def tests():
    ctx.prec=224
    ctx.cap=DEG+1
    N,H=9,200
    table=angular(N,H+12)
    a,b=[exact(CENTER[n]) for n in ('a','b')]
    d=b-a
    count=0
    for D,ell,short in [(a,0,False),(exact('2.0001'),1,False),
                        (exact('6.112674'),4,False),(arb(3),2,True)]:
        pair=[(d,d),(-d,-d),(d,-d)] if not short else [(arb(0),arb(0))]
        data=[]
        for u,v in pair:
            (g,),_=block(D,ell,u,v,[(arb(0),False)],table,N,H,short=short)
            casimir(g,D,ell,u,v,N)
            count+=1
            data.append(g)
        if not short:
            # Simultaneous exchange of the two pairs.
            pw={(i,k):x*((-1)**i)*arb(4)**(-d)
                for (i,k),x in full(identity(-2*d,N)).items()}
            residue=add(mul(pw,full(data[0])),scale(-1,full(data[1])))
            for key,x in residue.items():
                if sum(key)<=N:
                    require(x.contains(0),'Euler transform')
    print(count,'Casimir substitutions and three reversed-pair expansions passed')

    # Compare the formal family with independent real re-evaluation on a corner.
    jets=Jets(N,H,12)
    ha,hb=map(exact,WIDTH[:2])
    A=a-ha
    B=b+hb
    d=B-A
    target=jets.odd_ray(exact('2.0001'),1)
    (an,),_=block(exact('2.0001'),1,d,-d,[(A+B,True)],table,N,H)
    (ar,),_=block(exact('2.0001'),1,-d,-d,[(A+B,False)],table,N,H)
    obs=jets.zero+jets.zero+[-an[k] for k in jets.odd]+[
        (-1)**(i+1)*arb(2)**d*ar[i,k] for i,k in jets.keys]
    def compare(pair,obs):
        data,err=pair
        for j,x in enumerate(obs):
            y=sum(((-1)**key[0]*col[j] for key,col in data.items()),arb(0))
            require((x-y+arb(0,err[j].upper())).contains(0),'parameter expansion')
    compare(target,obs)
    s=exact('-2.37')
    target=jets.even_ray(jets.even_parts(exact('5.25'),2),s)
    (ja,jb),_=block(exact('5.25'),2,arb(0),arb(0),
                    [(2*A,False),(2*B,True)],table,N,H)
    obs=([ja[k] for k in jets.odd]+[s*s*jb[k] for k in jets.odd]+jets.zero
         +[s*ja[k] for k in jets.keys])
    compare(target,[v/(1+s*s) for v in obs])
    print('opposite corner evaluations passed')
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'mutant.json'
        def fails(obj,fn):
            path.write_text(json.dumps(obj),encoding='utf8')
            reject(fn,path)
        raw=json.loads((ROOT/'box15.json').read_text(encoding='utf8'))
        load_rays(ROOT/'box15.json')
        for row in [['o','2',1,'0'],['e','4.7499',2,'5'],
                    ['e','7',3,'0'],['o','2.99',0,'0']]:
            fails([row+raw[0][4:]]+raw[1:],load_rays)
        fails(raw+[raw[-1]],load_rays)
        fails([raw[0][:5]+['1']+raw[0][6:]],load_rays)
        square=load_spec(ROOT/'ising15.json')
        square['center']['a']='0.50'
        fails(square,load_spec)
    reject(block,exact('2.0001'),1,d,-d,[(A+B,True)],table,N,42)
    reject(block,arb(2),1,d,d,[(A+B,True)],table,N,H)
    reject(certify,arb_mat([[arb(1)]]),arb_mat([[arb(-1)]]))
    reject(check,dict(defect=arb(1)))
    reject(check,dict(defect=arb(0),correction=arb(1),margin=arb(1)))
    print('12 negative controls passed')


if __name__=='__main__':
    tests()


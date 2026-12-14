"""Solve the typed primitive relation at fixed points using ALL d^2 variables.
No Cartan, degree or highest weight is imposed. The second scalar variable u
is handled by interpolation. The Lie basis comes from exterior columns.
"""
from fractions import Fraction as Q
from collections import defaultdict
from flagcheck import column_model
from check_gt import compose,inc,pivot_add,recover
from sanity import eye,kron,crossings
from catalog import contents,DATA,load,dump

def solve(z):
    n,r,lam=z['N'],z['r'],z['shape']
    E,wt=column_model(n,lam)
    d=len(wt)
    C={(i*d+a,j*d+b):x for (j,i),A in E.items() for (a,b),x in A.items()}
    J=kron({(i,n-r+i):1 for i in range(r)},eye(d),d)
    I=eye(n*d)
    S=sorted(contents(list(lam)+[0]*(n-len(lam))))
    data=C,J,I,d,S,E
    record={}
    for t in sorted(set(map(Q,z['solutions']))|{Q(1,7)}):
        piv={}
        steps=[]
        for u in range(len(S)+1):
            R,G=crossings(data,t,u)
            left=compose(R,compose(J,G))
            right=compose(G,compose(J,R))
            eq=defaultdict(dict)
            for (a,b),c in left.items():
                for j in range(d):inc(eq[a,b-b%d+j],(b%d)*d+j,c)
            for (a,b),c in right.items():
                for i in range(d):inc(eq[a-a%d+i,b],i*d+a%d,-c)
            for row in sorted(eq.values(),key=len):pivot_add(piv,row)
            steps.append(len(piv))
        ans=recover(piv,d*d)
        assert len(ans)==z['generic_dimension']+sum(z['roots'].get(str(t),{}).values())
        # Only AFTER solving, project the entire kernel onto each degree.
        grade={}
        for T in ans:
            groups=defaultdict(dict)
            for k,x in T.items():
                g=sum(wt[k//d][:r])-sum(wt[k%d][:r])
                groups[g][k]=x
            for g,A in groups.items():pivot_add(grade.setdefault(g,{}),A)
        gd={str(g):len(p) for g,p in grade.items()}
        assert sum(gd.values())==len(ans)
        assert gd=={str(len(z['first'])-1):z['generic_dimension']}|z['roots'].get(str(t),{})
        record[str(t)]=dict(pivot_counts=steps,dimension=len(ans),graded=gd)
    return dict(unknowns=d*d,u=list(range(len(S)+1)),fibres=record)

def run(models,verbose=False):
    out={}
    for k in ['4_2_21','4_2_22','4_2_211','4_2_31']:
        out[k]=solve(models[k])
        if verbose: print(k,out[k],flush=True)
    return out
if __name__=='__main__':
    dump(DATA/'direct.json',run(load(DATA/'gt.json'),True))

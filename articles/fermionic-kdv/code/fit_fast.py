"""Select a full-rank exact interpolation subsystem by modular row pivots.
All coefficients and training checks are rational. Holdout comparisons modular.
"""
import argparse,json
from fractions import Fraction as F
from shifted_fit import jets,feat,modrat
from row_coefficients import parts
import sympy as S
from sympy.polys.matrices import DomainMatrix

def select(X,P):
    piv={};ids=[]
    for i,row in enumerate(X):
        v=[modrat(x,P) for x in row]
        for j,b in sorted(piv.items()):
            if v[j]:
                c=v[j];v=[(a-c*t)%P for a,t in zip(v,b)]
        j=next((j for j,t in enumerate(v) if t),None)
        if j is None:continue
        s=pow(v[j],-1,P);piv[j]=[t*s%P for t in v];ids.append(i)
        if len(ids)==len(row):break
    return ids

def run(M=10,train=8,check=14,P=1000003):
    data=[]
    for n in range(train+1):data.extend(jets(n,M));print('exact training grade',n,'branches',len(data),flush=True)
    polys={}
    for m in range(M+1):
        basis=[p for p in parts(m+3) if min(p)>=2];X=[feat(p,m+3) for p,_ in data];Y=[e[m] for _,e in data]
        ids=select(X,P)
        if len(ids)!=len(basis):print('underdetermined',m,len(ids),len(basis),flush=True);continue
        A=DomainMatrix.from_Matrix(S.Matrix([X[i] for i in ids])).convert_to(S.QQ)
        b=DomainMatrix.from_Matrix(S.Matrix([Y[i] for i in ids])).convert_to(S.QQ)
        num,den=A.solve_den(b);sol=[F(x/S.Rational(den)) for x in num.to_Matrix()]
        assert all(sum(x*y for x,y in zip(row,sol))==e for row,e in zip(X,Y))
        print('order',m,'terms',len(basis),'primitive',sol[0],flush=True)
        polys[m]=dict(basis=[list(p) for p in basis],coefficients=[str(x) for x in sol])
    with open('shifted_polynomials.json','w') as f:json.dump(polys,f,indent=2)
    pc={m:[modrat(F(x),P) for x in v['coefficients']] for m,v in polys.items()};cnt=0
    for n in range(train+1,check+1):
        for p,es in jets(n,M,P):
            for m,c in pc.items():assert sum(a*modrat(b,P) for a,b in zip(c,feat(p,m+3)))%P==es[m],(n,p,m)
            cnt+=1
        print('modular holdout grade',n,'branches',cnt,flush=True)
    print('PASS',cnt,'holdout branches; orders',list(polys),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--order',type=int,default=10);p.add_argument('--train',type=int,default=8);p.add_argument('--check',type=int,default=14);a=p.parse_args();run(a.order,a.train,a.check)

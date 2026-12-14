"""Rational check of the two-variable Hessian and all linear terms.
Uses only Python's standard library. T' is computed by independent Lagrange inversion.
"""
from fractions import Fraction as F
from math import factorial as fac
from pathlib import Path
from kdv_series import primitives,stirling
import json,sys

def test(file):
    data=json.loads(Path(file).read_text(encoding='utf8'))
    n=max(map(int,data)); kmax=max(map(int,data['0']))
    h=n+kmax+2
    a,g=primitives(h)
    rho=stirling(h)
    tp=[a[i]/fac(i+1) for i in range(h+1)]
    # V[i][r]=[p^r] T'(p) T(p)^i/i!
    V=[tp]
    for i in range(1,h+1):
        V.append([sum((V[i-1][r-j]*tp[j-1]/(i*j) for j in range(1,r-i+2)),F(0))
                  for r in range(h+1)])
    singles=0;pairs=0
    for m in range(n+1):
        for k in range(kmax+1):
            r=k+m
            c=fac(r)*sum(rho[i]*V[k+i][r] for i in range(m+1))
            assert c==F(data[str(m)][str(k)].get(str(r+2),'0'))
            singles+=1
    C=[[sum((-1)**b*rho[i+b+1]*rho[j-b] for b in range(j+1))
        for j in range(n-i)] for i in range(n)]
    assert all(C[i][j]==C[j][i] for i in range(n) for j in range(n-i))
    for m in range(1,n+1):
        for r in range((m-1)//2+1):
            s=m-1-r
            L=sum(C[i][j]*V[i][r]*V[j][s] for i in range(r+1) for j in range(s+1))
            value=-(r+s+2)*fac(r)*fac(s)*L/(1+int(r==s))
            assert value==F(data[str(m)]['1'].get(f'{s+2} {r+2}','0'))
            if not r:assert value==(s+2)*g[s+1]/(1+int(s==0))
            pairs+=1
    print("PASS exact comparisons at order",n,"linear slots",singles,"quadratic slots",pairs)
if __name__=='__main__':
    test(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('spectra22.json'))


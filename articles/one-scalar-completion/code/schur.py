"""Independent positive-matrix and Schur-complement check, using integers."""
from fractions import Fraction
from math import comb
from decimal import Decimal, localcontext

def interval(t,d,n=100,prec=45):
    assert t*4<=d
    r=10**prec
    num=[t**(2*k+1) for k in range(2*n+1)]
    den=[d**(2*k+1) for k in range(2*n+1)]
    A=[[0]*(n+1) for i in range(n+1)]
    rows=[[comb(2*i,j)*2**j for j in range(2*i+1)] for i in range(n+1)]
    for i in range(n+1):
        for j in range(i+1):
            factor=4*sum(a*b for a,b in zip(rows[i],rows[j]))
            A[i][j]=A[j][i]=(r*factor*num[i+j])//den[i+j]
    u=[r]+[0]*n
    for k in range(140):
        v=[r]+[sum(a*b for a,b in zip(row,u))//r for row in A[1:]]
        if v==u:
            break
        u=v
    assert all(x>=0 for x in u)
    residue=[sum(a*b for a,b in zip(row,u))-x*r for row,x in zip(A,u)]
    # l^1 controls the l^2 residual, also including the zeroth row error.
    q=Fraction(9,16)
    tail=q**(n+1)/(1-q)*Fraction(sum(u),r)
    floor_error=Fraction((n+1)*sum(u),r*r)
    norm_bound=tail+floor_error+Fraction(sum(map(abs,residue[1:])),r*r)
    trial=Fraction(residue[0],r*r)
    # ||b||/(1-||F||) < 2, so this controls the signed Schur excess.
    return trial-2*norm_bound,trial+2*norm_bound

def run():
    data=[]
    for t in (248902349960110177,248902349960110178):
        a,b=interval(t,10**18)
        assert b<0 if t%2 else a>0
        with localcontext() as ctx:
            ctx.prec=14
            def show(x):
                return str(Decimal(x.numerator)/Decimal(x.denominator))
            data.append(dict(c_times_1e18=t,n=100,precision=45,left=show(a),right=show(b),
                             exact=[str(a),str(b)]))
    return data

if __name__=='__main__':
    for v in run():
        print({k:x for k,x in v.items() if k!='exact'})


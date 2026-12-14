"""Exact coefficient test of the change of order in I section 9.
Use K,J,L,H at indices 0,1,2,3. For S(x)S(-x) keep w_1
by eliminating it against the (0,0) entry of index 2.
"""
from pathlib import Path
import sys
from coefficients import *

def tr_matrix(i):
    return total(letter(i,h,h) for h in range(2))

def entry(q,i,j):
    return total(scaled(times([letter(q-l,i,k),letter(l,k,j)]),(-1)**l)
                 for k in range(2) for l in range(q+1))

w1=entry(2,0,0)
u,v=letter(0,0,1),letter(1,0,1)
bc4=times([tr_matrix(1),tr_matrix(2)])
UR4=total((scaled(total(times([letter(0,i,j),letter(3,j,i)])
                 for i,j in product(range(2),repeat=2)),4),
                 scaled(times([tr_matrix(0),tr_matrix(3)]),-2)))

def space(d,e,w,zero=False):
    X=Quotient(1,0,0,(0,))
    X.col={u:i for i,u in enumerate(words(2,d,e,w))}
    X.nc=len(X.col)
    X.case=[2,d,e,list(w),zero]
    def make():
        for q in range(e+1):
            for i,j in product(range(2),repeat=2):
                wt=list(w)
                wt[i]-=1
                wt[j]+=1
                g=entry(q,i,j)
                if q==2 and i==j and not zero:g=total([g,scaled(w1,-1)])
                if not g:continue
                for z in words(2,d-2,e-q,tuple(wt)):yield times(({z:1},g))
    X.add(make())
    return X

def truncate(X,a):
    return X.add({z:1} for z in X.col if sum(i==0 for i,j,k in z)>=a)

def test(q):
    wt=q+1,-q-1
    M=times([u]*q+[v])
    b=times([u]*(q+1)+[bc4])
    c=times([M,w1])
    high=times([u]*(q+1)+[UR4])
    identity=total([b,scaled(c,4),scaled(high,-1)])
    A=space(q+1,1,wt)
    truncate(A,q+1)
    check(A.reduce(M),'input vanishes')
    X=space(q+3,3,wt)
    raw=X.summary()
    check(not X.reduce(identity),'lift equation')
    check(X.reduce(c),'scalar was a zero divisor before taking normal symbols')
    truncate(X,q+2)
    check(not X.reduce(total([b,scaled(c,4)])),'order q+1')
    # Degree q+1 of w1 times the ideal is computed before
    # reduction. Include every monomial with at least q+1 K letters.
    X.add(times([w1,{z:1}]) for z in words(2,q+1,1,wt)
          if sum(i==0 for i,j,k in z)>=q+1)
    check(X.reduce(b),'output lost in source')
    Y=space(q+3,3,wt,True)
    truncate(Y,q+2)
    check(not Y.reduce(b),'output survives in target')
    Z=space(q+3,3,wt)
    truncate(Z,q+1)
    check(not Z.reduce(c),'not torsion')
    words.cache_clear()
    return dict(q=q,weight=wt,input_before=A.summary(),raw=raw,
               normal_then_scalar=X.summary(),scalar_then_normal=Y.summary(),
               torsion=Z.summary(),input_nonzero=True,identity=True,
               image_nonzero_before_specialization=True,image_zero_after=True)

def check_arc():
    import sympy as sp
    t,x,b,c=sp.symbols('t x b c')
    I=sp.eye(2)
    X=sp.Matrix([[0,1],[0,0]])
    S=t*X+x*(b*I+t*c/b*X)+x**2*c*I
    W=(S*S.subs(x,-x)).applyfunc(sp.expand)
    check(W==(-b*b*x*x+c*c*x**4)*I)
    G=sp.groebner([b**2,c**2],b,c)
    return dict(arc_product=[str(W[0,0]),str(W[1,1])],
                residue_of_bc=str(G.reduce(b*c)[1]))

def run(quick=False):
    result=[test(q) for q in range(3,6 if quick else 13)]
    A=check_arc()
    check(A['residue_of_bc']=='b*c')
    return dict(field='Q',tests=result,arc=A)
if __name__=='__main__':
    A=run('--quick' in sys.argv)
    print('digest',digest(A))
    if '--write' in sys.argv:
        (Path(__file__).resolve().parents[1]/'data'/'normal.json').write_text(json.dumps(A,indent=1)+'\n',encoding='utf-8')


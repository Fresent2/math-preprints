"""Rigorous checks for the fixed-spin paper. No floating-point comparisons.
The two arithmetic routes to the stress coefficient are independent.
"""
from fractions import Fraction as F
from pathlib import Path
from math import comb
import argparse
import json


def require(v, name):
    if not v:
        raise ValueError(name)


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise RuntimeError('negative control accepted')


# Rational gamma ratio using barriers for r(y)=Gamma(y+1/2)^2/Gamma(y)^2.
A = tuple(map(F, ('-1/4', '1/32', '1/128', '-5/2048', '-23/8192',
                   '53/65536', '593/262144', '-5165/8388608',
                   '-110123/33554432', '231743/268435456',
                   '8113223/1073741824')))


def barrier(seq, sign):
    # Clear y^d*(y+1)^d, then use powers of z=y-16 on [0,infinity).
    d = len(seq)-1
    poly = [F(0)]*(2*d+4)
    def add(coeff, p, q, l):
        for i in range(p+1):
            for j in range(q+1):
                poly[i+j+l] += (coeff*comb(p,i)*16**(p-i) *
                                 comb(q,j)*17**(q-j))
    for i,c in enumerate((F(1),)+seq,-1):
        for j in range(3):
            add(c*comb(2,j)*F(33,2)**(2-j),d-i,d,j)
            add(-c*comb(2,j)*16**(2-j),d,d-i,j)
    require(sign in (-1,1) and any(poly) and
            all(v*sign >= 0 for v in poly) and poly[0]*sign>0, 'barrier sign')
    return max(i for i,v in enumerate(poly) if v)


def ratio_bounds(x):
    require(x>0, 'positive gamma argument')
    q = F(1)
    for i in range(64):
        q *= ((x+i)/(x+i+F(1,2)))**2
    y = x+64
    low = y+sum(c/y**j for j,c in enumerate(A[:-1]))
    return q*low, q*(low+A[-1]/y**10)


def atan_bounds(q):
    s = sum(F((-1)**i, (2*i+1)*q**(2*i+1)) for i in range(24))
    return s, s+F(1, 49*q**49)


def pi_bounds():
    a,b = atan_bounds(5)
    c,d = atan_bounds(239)
    return 16*a-4*d,16*b-4*c


def constant(a,t):
    p,q = pi_bounds()
    lo,hi = ratio_bounds(a-F(1,2))
    return 16*a*a*lo/(q*t),16*a*a*hi/(p*t)


def decimals(x,y,d=19):
    def fmt(i):
        s=str(i).zfill(d+1)
        return s[:-d]+'.'+s[-d:]
    return [fmt(x*10**d//1),fmt(-(-y*10**d//1))]


def arb_check(a,t,lo,hi):
    from flint import arb,ctx
    ctx.prec=192
    def num(x):
        return arb(x.numerator)/x.denominator
    v=num(a)
    r=16*v*v*(v.gamma()/((v-arb(1)/2).gamma()))**2/(arb.pi()*num(t))
    require(num(lo)<r<num(hi), 'Arb enclosure not in rational enclosure')
    return r.str(32)


def table(use_arb):
    cert={}
    cert['barrier_degrees']=[barrier(A[:-1], -1),barrier(A,1)]
    p,q=pi_bounds()
    require(3<p<q<F(22,7) and q-p<F(1,10**31),'Machin formula')
    t=F('.946538675')
    r=F('4.2e-8')
    for label,a,h in [('sigma',F('.518148806'),F('2.4e-8')),
                      ('epsilon',F('1.41262528'),F('29e-8'))]:
        row={}
        for name,x,y in [('min',a-h,t+r),('center',a,t),('max',a+h,t-r)]:
            lo,hi=constant(x,y)
            require(0<lo<hi and hi-lo<F(1,10**20),'rational interval width')
            thresholds={'sigma':('.00142295344','.00142296118'),
                        'epsilon':('7.531495793','7.531508609')}
            lower,upper=map(F,thresholds[label])
            require(lower<lo<hi<upper,'reported constants')
            v={'a':str(x),'T':str(y),'rational_outward':decimals(lo,hi)}
            if use_arb:
                v['arb192']=arb_check(x,y,lo,hi)
            row[name]=v
        cert[label]=row
    reject(barrier,A[:-1],1)
    reject(barrier,A[:-1]+(-A[-1],),1)
    reject(ratio_bounds,F(0))
    return cert


def coefficients(factor,n):
    out=[F(1)]
    for i in range(1,n+1):
        out.append(out[-1]*F(2*i-1,2*i)*(factor+i-1)/(factor+i-F(1,2)))
    return out


def convolution(a,b,n):
    return [sum(a[j]*b[i-j] for j in range(i+1)) for i in range(n+1)]


def coeff(v,k,n):
    return sum((-1)**j*comb(k,j)*v[n-j] for j in range(min(n,k)+1))


def orthogonal(g,h,n):
    v=convolution(coefficients(g,n),coefficients(1-h,n),n)
    require(coeff(v,1,n)==0,'residue identity')


def sign_tests():
    n1=n2=0
    for J in (2,4,16,128):
        for g in (J+F(1,4),J+F(1,2),J+F(3,4),J+F(5,3)):
            for l in range(1,25):
                h=g+2*l
                orthogonal(g,h,l)
                n1+=1
                u=coefficients(g,l)
                v=coefficients(1-h-F(1,4),l)
                require(coeff(convolution(u,v,l),1,l)<0, 'shifted sign')
                for k in range(1,12,2):
                    require((-1)**min(k,l)*coeff(v,k,l)>0, 'beta sign')
                    n2+=1
    reject(orthogonal,F(19,4),F(19,4)+F(9,4),1)
    return {'residues_and_shifts':n1,'beta_signs':n2,'negative_controls':4}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--no-arb',action='store_true')
    p.add_argument('--json',type=Path)
    a=p.parse_args()
    cert=table(not a.no_arb)
    cert['algebra_tests']=sign_tests()
    s=json.dumps(cert,indent=2)
    print(s)
    if a.json:
        a.json.write_text(s+'\n',encoding='utf8')
    print('PASS spin')


if __name__=='__main__':
    main()

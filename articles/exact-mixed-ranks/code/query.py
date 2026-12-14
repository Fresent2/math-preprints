"""User entry point, e.g. python -B -X utf8 code/query.py 4 2 2,2 0
Use -- before the four arguments to protect a negative fraction.
"""
from fractions import Fraction
from argparse import ArgumentParser
import json
from loops import Strings,schur
from walks import read_colours,one_copy_columns
from columns import spectrum
from reference import calculate
from cycles import joint,cycle_basis
from bands import bands,expand
from math import comb


def solve(n,r,shape,t,mode='auto'):
    assert 0 <= 2*r <= n and n>=1 and len(shape)<=n
    assert all(i>=0 for i in shape) and sorted(shape,reverse=True)==list(shape)
    D = schur(n,shape)
    if r==0:
        return dict(D=D,ranks=list(range(D+1)),method='zero seed')
    if D==1:
        return dict(D=D,ranks=[0,1],method='one-dimensional module')
    if mode=='strings':
        P,s,_ = read_colours(Strings(n,r),shape,t)
        basis = one_copy_columns(P,n**sum(shape))
        return dict(D=D,s=s,method='strings and occupations',ranks=spectrum(basis,D))
    pad = list(shape)+[0]*(n-len(shape))
    a = pad[-1]
    lam = tuple(x-a for x in pad if x>a)
    t = Fraction(t)+a
    if mode=='auto' and r==1 and lam==(2,1,1) and n>=4:
        m=n-2
        q=comb(m,2)
        if t==Fraction(-1,2):
            ranks=sorted(expand(bands(m)))
        else:
            ranks=list(range(q+1))
            if t==1:
                ranks.append(m+2*q+comb(m,3))
        return dict(D=D,method='hook intervals',ranks=ranks)
    H,_,wt = calculate(n,r,lam,[str(t)],keep=True)
    assert len(wt)==D
    basis = [M for b in H[str(t)].values() for M in b]
    p = len(cycle_basis([basis]))
    if mode=='size':
        return dict(D=D,s=len(basis),cycle_dimension=p,max_colours=min(p+1,len(basis)),
                    method='size only')
    ranks = sorted(i for (i,) in joint([basis])[0])
    return dict(D=D,s=len(basis),cycle_dimension=p,ranks=ranks,method='GT, cycles and columns')


if __name__=='__main__':
    arg = ArgumentParser(description=__doc__)
    arg.add_argument('--mode',choices=('size','auto','gt','strings'),default='auto')
    arg.add_argument('N',type=int)
    arg.add_argument('r',type=int)
    arg.add_argument('shape',help='comma separated row lengths, 0 for empty')
    arg.add_argument('t',type=Fraction,help='spectral point as a rational number')
    z=arg.parse_args()
    ans=solve(z.N,z.r,tuple(map(int,z.shape.split(','))),z.t,z.mode)
    print(json.dumps(ans,ensure_ascii=False))


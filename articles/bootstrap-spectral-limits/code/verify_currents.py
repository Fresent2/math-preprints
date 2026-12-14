"""Rational conformal-frame calculation for three ordered spin-two insertions.

Coordinates 0,1,2 label the spatial axes. Tensor slots 0,1,2 refer to the
operators at 0, e_0 and infinity. These labels are independent. No parity
or Bose permutation constraints are imposed in solving conservation.
"""
from fractions import Fraction as Q
from itertools import product

pairs=((0,0),(1,1),(0,1),(0,2),(1,2))
idx=list(product(range(5),repeat=3))


def require(test,msg):
    if not test:
        raise ArithmeticError(msg)


def basis(t,a,b):
    i,j=pairs[t]
    if a==b==2 and i==j:
        return -1
    return int((i,j)==(min(a,b),max(a,b)))


def replace(triple,slot,key):
    v=list(triple)
    v[slot]=key
    return tuple(v)


def update(row,key,value):
    if value:
        row[key]=row.get(key,0)+value
        if not row[key]:
            del row[key]


def generator(a,b):
    """Diagonal action of L_ab = e_a e_b^T - e_b e_a^T on V^{tensor 3}."""
    def component(i,j,t):
        return int(i==a)*basis(t,b,j)-int(i==b)*basis(t,a,j)
    mat={}
    for triple in idx:
        out={}
        for k in range(3):
            i,j=pairs[triple[k]]
            for t in range(5):
                update(out,replace(triple,k,t),component(i,j,t)+component(j,i,t))
        mat[triple]=out
    return mat


def conservation(slot,D):
    for i,j,k in product(range(3),range(5),range(5)):
        out={}
        for a,t in product(range(3),range(5)):
            s=basis(t,a,i)
            if s:
                triple=(t,j,k) if slot==0 else (j,t,k)
                for key,v in D[a][triple].items():
                    update(out,key,s*v)
        yield out


def insert(table,row):
    """Sparse Gaussian elimination over the rationals."""
    row={k:Q(v) for k,v in row.items() if v}
    while row:
        p=min(row)
        value=row[p]
        if p not in table:
            table[p]={k:v/value for k,v in row.items()}
            return True
        for key,v in table[p].items():
            update(row,key,-value*v)
    return False


def permutation(triple,g):
    # O=diag(1,-1,1). R=diag(-1,-1,1). Use only proper conformal maps
    # for the two generators. Parity is tested separately.
    def sign(diag,t):
        i,j=pairs[t]
        return diag[i]*diag[j]
    O=(1,-1,1)
    R=(-1,-1,1)
    i,j,k=triple
    if g=='12':
        dst=(j,i,k)
        matrices=(R,R,R)
    elif g=='13':
        dst=(k,j,i)
        matrices=(O,R,O)
    else:
        require(g=='parity','unknown operation')
        dst=triple
        matrices=(O,O,O)
    val=1
    for t,m in zip(triple,matrices):
        val*=sign(m,t)
    out={triple:1}
    update(out,dst,-val)
    return out


def run(verbose=True):
    table={}
    for row in generator(2,1).values():
        insert(table,row)
    require(len(table)==106,'SO(2) invariants')
    D=[{x:{x:-3} for x in idx},generator(1,0),generator(2,0)]
    for k in (0,1):
        for row in conservation(k,D):
            insert(table,row)
    require(len(table)==122,'conservation at the finite insertions')
    for g in ('12','13'):
        for triple in idx:
            require(not insert(table,permutation(triple,g)),'slot symmetry failed')
    for triple in idx:
        insert(table,permutation(triple,'parity'))
    require(len(table)==123,'parity decomposition')
    if verbose:
        print('Frame space 125, SO(2) invariants 19, conserved 3.')
        print('Both transpositions act trivially. Parity even 2, odd 1.')
    return 106,122,123


if __name__=='__main__':
    run()


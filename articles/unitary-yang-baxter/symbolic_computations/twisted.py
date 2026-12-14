"""Finite field checks of the paired flat-coefficient tower and its Gauss trace.

All label arithmetic here is in F_p with p prime. Complex roots of unity
are compared via their integer coefficient histograms, never by rounding.
The proof in the text also handles general finite abelian groups.
"""
from __future__ import annotations
from itertools import product
from collections import Counter
from functools import lru_cache
import numpy as np


def field_rank(A,p):
    A=np.array(A,dtype=np.int64)%p
    m,n=A.shape
    k=0
    for j in range(n):
        i=next((i for i in range(k,m) if A[i,j]),None)
        if i is None:
            continue
        A[[k,i]]=A[[i,k]]
        A[k]=(A[k]*pow(int(A[k,j]),-1,p))%p
        col=A[:,j].copy()
        col[k]=0
        A=(A-col[:,None]*A[k,:])%p
        k+=1
        if k==m:break
    return k


def inverse(A,p):
    A=np.array(A,dtype=np.int64)%p
    n=A.shape[0]
    aug=np.hstack([A,np.eye(n,dtype=np.int64)])
    for j in range(n):
        i=next((i for i in range(j,n) if aug[i,j]),None)
        if i is None:
            raise ValueError("degenerate pairing")
        aug[[j,i]]=aug[[i,j]]
        aug[j]=(aug[j]*pow(int(aug[j,j]),-1,p))%p
        c=aug[:,j].copy()
        c[j]=0
        aug=(aug-c[:,None]*aug[j,:])%p
    return aug[:,n:]


def flat_check(C,T,p):
    """Direct coefficient checks for ν(x,y)=ζ^(x C y), τ(x,y)=ζ^(x T y).
    Return (unitary, braid). Equality of p-term histograms is exact because
    both sides have equal total mass and 1+...+x^(p-1) is cyclotomic.
    """
    C,T=np.array(C,dtype=np.int64),np.array(T,dtype=np.int64)
    X=np.array(list(product(range(p),repeat=len(C))),dtype=np.int64)
    bil=(X@C@X.T)%p
    adj=(X@T@X.T)%p
    u=all(len(set(np.bincount(col,minlength=p)))==1 for col in bil.T[1:])
    diag=np.diag(bil)
    # Axes of both arrays are (s,t,x). Use the unsigned sums directly.
    left=(bil[:,None,:]-diag-adj.T[None,:,:])%p
    right=(bil.T[None,:,:]-diag-adj[:,None,:])%p
    b=all(np.array_equal((left==i).sum(axis=2),(right==i).sum(axis=2)) for i in range(p))
    return bool(u),bool(b)


def exhaustive(p,r=2):
    matrices=[np.array(k,dtype=np.int64).reshape(r,r)
              for k in product(range(p),repeat=r*r)]
    hits=[]
    units=0
    for C in matrices:
        ok=field_rank(C,p)==r
        if ok:
            inv=inverse(C,p)
            units+=1
        for T in matrices:
            u,b=flat_check(C,T,p)
            assert u==ok
            if ok:
                E=(-inv@T)%p
                predicted=not np.any((E.T@C@E-C)%p)
                assert predicted==b
                if b:
                    hits.append(dict(C=C.tolist(),T=T.tolist(),E=E.tolist()))
    return dict(prime=p,rank=r,checked=len(matrices)**2,perfect_pairings=units,
                unitary_braid_pairs=len(hits),solutions=hits)


def regular_operator(C,T,p):
    """Sparse cyclotomic entries. Columns contain (row, power of ζ_p).
    The common factor is |H|^-1/2.
    """
    C,T=np.array(C),np.array(T)
    X=np.array(list(product(range(p),repeat=len(C))),dtype=np.int64)
    N=len(X)
    index={tuple(x):i for i,x in enumerate(X)}
    return dict(p=p,number_of_labels=N,C=C.tolist(),T=T.tolist(),
        normalization=f'1/sqrt({N})',
        columns=[[(N*index[tuple((x+g)%p)]+j,int((g@C@x+g@T@y)%p)) for g in X]
                  for x in X for j,y in enumerate(X)])


def verify_regular(M,full=True):
    """Direct two- and three-leg verification on columns, independent of
    the coefficient equation. For p prime, subtracting histograms leaves a
    constant vector iff the cyclotomic sums agree.
    """
    p,N,cols=M['p'],M['number_of_labels'],M['columns']
    for i,left in enumerate(cols):
        for j,right in enumerate(cols):
            if i==j: continue
            a=dict(left)
            counts=Counter((k-a[b])%p for b,k in right if b in a)
            assert len({counts[x] for x in range(p)})==1
        assert len(dict(left))==len(left)==N
    if not full:return True
    def triple(col,order):
        state={(col,0):1}
        for site in order:
            out=Counter()
            for (k,phase),mult in state.items():
                j=k//N if site==0 else k%(N*N)
                for row,ex in cols[j]:
                    m=row*N+k%N if site==0 else (k//(N*N))*N*N+row
                    out[m,(phase+ex)%p]+=mult
            state=out
        return state
    for i in range(N**3):
        a=triple(i,(0,1,0))
        b=triple(i,(1,0,1))
        for j in set(x[0] for x in a.keys()|b.keys()):
            assert len({a[j,k]-b[j,k] for k in range(p)})==1
    return True


def relation_matrix(n,word):
    """Integral word matrix prior to tensoring with the pairing C."""
    l=len(word)
    D=np.zeros((l,l),dtype=np.int64)
    groups={}
    for j,g in enumerate(word):
        if not 1<=abs(g)<n:raise ValueError(g)
        groups.setdefault(abs(g),[]).append(j)
        D[j,j]=int(g<0)
        for i in range(j):
            if abs(word[i])==abs(g):
                D[i,j]+=1
            elif abs(word[i])==abs(g)+1:
                D[j,i]+=1
    vectors=[]
    for J in groups.values():
        for j in J[1:]:
            a=np.zeros(l,dtype=np.int64)
            a[j],a[J[0]]=1,-1
            vectors.append(a)
    V=np.array(vectors,dtype=np.int64).reshape(len(vectors),l)
    return V@D@V.T,n-len(groups)


def gauss(M,p):
    """Return [phase power of i, exponent of sqrt(p)] or None for zero."""
    M=np.array(M,dtype=np.int64)%p
    phase=0
    exp=0
    if p!=2:
        M=((M+M.T)*pow(2,-1,p))%p
        while M.size and np.any(M):
            i=next((i for i,a in enumerate(np.diag(M)) if a),None)
            if i is None:
                i,j=np.argwhere(M)[0]
                M[i,:]+=M[j,:]
                M[:,i]+=M[:,j]
                M%=p
            M[[0,i]]=M[[i,0]]
            M[:,[0,i]]=M[:,[i,0]]
            a=int(M[0,0])
            phase+=(1 if p%4==3 else 0)+(2 if pow(a,(p-1)//2,p)!=1 else 0)
            exp+=1
            M=(M[1:,1:]-pow(a,-1,p)*np.outer(M[1:,0],M[0,1:]))%p
        return [phase%4, exp+2*len(M)]
    while M.size:
        P=(M+M.T)%2
        if not np.any(P):
            if np.any(np.diag(M)):return None
            exp+=2*len(M)
            break
        i,j=map(int,np.argwhere(P)[0])
        order=[i,j]+[k for k in range(len(M)) if k not in (i,j)]
        M=M[np.ix_(order,order)]
        P=(M+M.T)%2
        phase+=2*int(M[0,0]*M[1,1])
        exp+=2
        L=np.eye(len(M),dtype=np.int64)
        L[2:,0],L[2:,1]=P[2:,1],P[2:,0]
        M=(L@M@L.T)[2:,2:]%2
    return [phase%4,exp]


def alexander_count(n,word,C,p):
    """Read letters in their written order, as in the radical proof."""
    r=len(C)
    T=(-inverse(C,p)@np.array(C).T)%p
    U=inverse(T,p)
    M=np.eye(n*r,dtype=np.int64)
    for g in word:
        a=(abs(g)-1)*r
        b=a+r
        u,v=M[a:b].copy(),M[b:b+r].copy()
        if g>0:
            M[a:b]=(u+T@(v-u))%p
            M[b:b+r]=u
        else:
            M[a:b]=v
            M[b:b+r]=(v+U@(u-v))%p
    return p**(n*r-field_rank(M-np.eye(n*r,dtype=np.int64),p))


def evaluate(n,word,C,p):
    D,c=relation_matrix(n,word)
    M=np.kron(D,C)%p
    rank=field_rank((M+M.T)%p,p)
    col=alexander_count(n,word,C,p)
    assert col==p**(len(C)*c+len(M)-rank)
    val=gauss(M,p)
    if val is None:
        assert p==2
    else:
        val[1]+=len(C)*(n-len(word))
        assert p**val[1]==col
    return val,col


def samples():
    from .database import DB, ROOT, read_lines, write_lines, save
    dest=ROOT/'exact_certificates'
    for p in (2,3):
        data=exhaustive(p)
        save(dest/f'flat_F{p}.json',data)
        print(p,data['checked'],data['unitary_braid_pairs'],flush=True)
    C=[[1,1],[0,-1]]
    M=regular_operator(C,(-np.array(C)%3).tolist(),3)
    assert verify_regular(M)
    save(dest/'regular_81.json',M)
    def rows():
        choices={'binary':([[1]],2),'ternary':([[1]],3),'paired3':(C,3),
                 'paired5':([[1,1],[0,-1]],5),'alternating3':([[0,1],[-1,0]],3)}
        for k in read_lines(DB/'classical.jsonl'):
            yield dict(name=k['name'],**{key:evaluate(k['n'],k['word'],c,p)
                  for key,(c,p) in choices.items()})
    write_lines(DB/'gauss.jsonl',rows())


if __name__=='__main__':
    samples()


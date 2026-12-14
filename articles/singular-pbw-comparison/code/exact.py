"""Sparse exact arithmetic. Monomials are sorted tuples of variable numbers."""
from fractions import Fraction
from hashlib import sha256
import json

def check(test, message='check failed'):
    if not test:
        raise AssertionError(message)

def encode(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(',',':'), allow_nan=False)

def digest(v):
    return sha256(encode(v).encode('utf8')).hexdigest()

def rows_view(rows):
    return [[[list(m) if isinstance(m,tuple) else m,str(y)] for m,y in sorted(r.items())] for r in rows]

def addto(z, k, v):
    if not v: return
    s=z.get(k,0)+v
    if s: z[k]=s
    else: z.pop(k,None)

def axpy(s,p,c=1):
    if c:
        for k,x in p.items(): addto(s,k,c*x)
    return s

def scale(p,c):
    if not c: return {}
    return {m:c*v for m,v in p.items()}

def plus(*ps):
    out={}
    for p in ps: axpy(out,p)
    return out

def prod(p,q):
    z={}
    for m,x in p.items():
        for n,y in q.items(): addto(z,tuple(sorted(m+n)),x*y)
    return z

def mono(*m):
    return {tuple(sorted(m)):1}

def div(p,c):
    if c==1: return dict(p)
    if c==-1:return scale(p,-1)
    return {m:Fraction(v,c) for m,v in p.items()}

def reduce_row(p, table):
    z=p.copy()
    rest={}
    while z:
        k=max(z)
        a=z.pop(k)
        if k in table:axpy(z,table[k],-a)
        else:rest[k]=a
    return rest

def echelon(rows, full=False, track=None):
    """Tracks row numbers selecting a triangular minor. Tail excludes the unit pivot."""
    table={}
    for i,r in enumerate(rows):
        z=dict(r)
        while z:
            k=max(z)
            a=z.pop(k)
            if k in table:
                axpy(z,table[k],-a)
            else:
                table[k]=div(z,a)
                if track is not None:track.append([i,k,str(a)])
                break
    if full:
        for k in sorted(table):table[k]=reduce_row(table[k],table)
    return table

def expand(table):
    return [dict([(k,1),*table[k].items()]) for k in sorted(table)]

def check_same(X,Y):
    tx=echelon(X,True)
    ty=echelon(Y,True)
    check(tx==ty, ('different row spaces',len(tx),len(ty)))
    return len(tx)

def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8',newline='\n')

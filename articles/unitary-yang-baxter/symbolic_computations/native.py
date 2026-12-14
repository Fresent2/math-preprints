"""Optional ctypes front end to counter.c. Pure Python remains available."""
from __future__ import annotations
from ctypes import CDLL, c_void_p, c_int
from pathlib import Path
from functools import lru_cache
import numpy as np
from .colour import relations,plan


@lru_cache(None)
def library(path):
    fn=CDLL(str(Path(path).resolve())).evaluate
    fn.argtypes=[c_int]*5+[c_void_p]*10
    fn.restype=c_int
    return fn


def histogram(ribbon,n,word,path=None,presentation=None):
    if not path:
        if presentation is not None:
            raise ValueError('Custom presentations require the optional native evaluator')
        return ribbon.histogram(n,word)
    t=ribbon.t
    num,rel=relations(n,word) if presentation is None else presentation
    assert len(rel)==len(word) and all(0<=u<num for row in rel for u in row)
    assert 0<num<=256 and 0<=len(word)<=256
    ops=[]
    assigned=set()
    for m in plan(num,rel):
        key=('seed','out','in','eq','pre').index(m[0])
        v=list(m[1:])+[0]*(4-len(m))
        assert all(0<=u<num for u in v)
        target=(0,2,1,None,0)[key]
        if key:
            assert all(x in assigned for j,x in enumerate(v) if j!=target)
        if target is not None:
            assert v[target] not in assigned
            assigned.add(v[target])
        ops.append([key,*v])
    assert len(assigned)==num
    if any(m[0]==4 for m in ops) and not hasattr(t,'_all'):
        t.fibres(np.array([0]),np.array([0]))
    ops=np.array(ops,dtype=np.int32)
    cr=np.array([[o,a,1 if g>0 else -1]for (o,a,b),g in zip(rel,reversed(word))],dtype=np.int32)
    answer=np.zeros(ribbon.r,dtype=np.int64)
    arrays=[t.L,t.inv,ribbon.H,getattr(t,'_all',None),getattr(t,'_off',None),ops,cr,
            t.reps,t.weights,answer]
    for a,T in zip(arrays,[np.int16]*4+[np.int32]*4+[np.int64]*2):
        assert a is None or (a.flags.c_contiguous and a.dtype==T)
    status=library(path)(t.q,ribbon.r,len(t.reps),len(ops),len(word),
                 *[a.ctypes.data if a is not None else None for a in arrays])
    if status:raise ArithmeticError(('backtracking error',status))
    return [int(x)for x in answer]

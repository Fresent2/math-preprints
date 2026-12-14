"""Verify the four-seed bottlenecks separately, with early consistency tests."""
from __future__ import annotations
from pathlib import Path
import argparse,json,hashlib
from .database import DB,ROOT,read_lines,save
from .dual import audit_arcs
from .atlas import CODES
from .colour import plan
from .oriented import make
from .native import histogram


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lib',required=True)
    opt=p.parse_args()
    records=[a for a in read_lines(DB/'classical.jsonl') if a['name'] in
             ['12n_553','12n_554','12n_555','12n_556','12n_642']]
    assert len(records)==5
    orders={}
    for r in records:
        data=[]
        for j in (0,1):
            w=r['word'][::-1]if j else r['word']
            for v in (w,[-x for x in w]):
                moves=plan(*audit_arcs(r['n'],v))
                kinds=[m[0]for m in moves]
                k=kinds.count('seed')
                assert k<=4
                if k==4:
                    assert 'eq' in kinds[:len(kinds)-1-kinds[::-1].index('seed')]
                data.append(' '.join(kinds))
        orders[r['name']]=data
    hashes={}
    for code in CODES:
        Q=make(code)
        bank={k:(a,b)for k,a,b in read_lines(DB/'oriented'/(code+'.jsonl'))}
        digest=hashlib.sha256()
        for r in records:
            for j in (0,1):
                w=r['word'][::-1]if j else r['word']
                for mir,v in enumerate((w,[-x for x in w])):
                    actual=histogram(Q,r['n'],v,opt.lib,audit_arcs(r['n'],v))
                    target=bank[r['name']][j^mir]
                    if mir:target=target[:1]+target[:0:-1]
                    assert actual==target,(code,r['name'],j,mir)
                    digest.update(json.dumps(actual,separators=(',',':')).encode()+b'\n')
        hashes[code]=digest.hexdigest()
        print(code,'four operations checked',flush=True)
        del Q
    save(ROOT/'exact_certificates'/'four_arc.json',dict(orders=orders,checks=200,sha256=hashes))


if __name__=='__main__':
    main()


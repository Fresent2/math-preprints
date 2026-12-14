"""Source extraction and independent polynomial audit, runnable offline.

Run from the project root with python -m symbolic_computations.database.
Use --extract PATH/TO/csv_data only to rebuild the frozen KnotInfo excerpt.
"""
from __future__ import annotations
import argparse, ast, csv, hashlib, json
from pathlib import Path
from . import polynomials as p

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT/'knot_database'
LINKS = {'L2a1{1}':'Hopf_positive', 'L2a1{0}':'Hopf_negative',
         'L5a1{0}':'Whitehead', 'L6a4{0,0}':'Borromean'}
SELECT = ('0_1','3_1','mirror_3_1','4_1','Hopf_positive','Hopf_negative',
          'Whitehead','Borromean','8_17','reverse_8_17','11n_34','11n_42',
          'reverse_11n_34','reverse_11n_42','11n_19','5_2','11n_57',
          '8_16','10_156','10_25','10_56','10_40','10_103',
          '11a_19','11a_25','11n_4','11n_21','11n_35','11n_43')


def literal(t):
    return ast.literal_eval(t.replace('{','[').replace('}',']'))


def save(path, x):
    path.write_text(json.dumps(x, sort_keys=True, indent=2, ensure_ascii=False)+'\n', encoding='utf8')


def read_lines(path):
    with open(path, encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_lines(path, records):
    with path.open('w', encoding='utf8', newline='\n') as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, separators=(',',':'))+'\n')
            f.flush()


def extract(folder):
    rows, meta = [], {}
    for kind in ('knot','link'):
        path=folder/(kind+'info_data_complete.csv')
        meta[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with open(path, encoding='utf-8', newline='') as inp:
            it=csv.DictReader(inp, delimiter='|')
            next(it)
            for r in it:
                islink = kind=='link'
                if islink and r['name'] not in LINKS:
                    continue
                if not islink and int(r['crossing_number'])>12:
                    continue
                fields=['name','crossing_number','braid_notation','braid_index',
                        'jones_polynomial_vector','kauffman_polynomial_vector']
                if islink:
                    fields += ['conway_polynomial','homflypt_polynomial_vector',
                               'multivariable_alexander','linking_matrix','components']
                else:
                    fields += ['homfly_polynomial_vector','alexander_polynomial_vector',
                               'symmetry_type','arf_invariant']
                rows.append({k:r[k] for k in fields})
    if len(rows)!=2978+len(LINKS):
        raise ValueError(f"Unexpected database size {len(rows)}")
    write_lines(DB/'source.jsonl',rows)
    save(DB/'source_hashes.json',dict(package='database_knotinfo', version='2026.9.1',sha256=meta))


def braids(row):
    b=literal(row['braid_notation'] or '[]')
    if row['name'] in LINKS:
        return [tuple(b)]
    choices=b if b and isinstance(b[0],list) else [b]
    return [(max(map(abs,w), default=0)+1,w) for w in choices]


def vector(raw, scale=1):
    if raw == 1 or raw == [1]:
        return p.ONE
    low, high, *seq=raw
    if len(seq)!=high-low+1:
        raise ValueError(raw)
    return {((low+j)*scale,0):c for j,c in enumerate(seq) if c}


def bivector(txt, scale=1):
    if not txt:
        return p.ONE
    low,high,*seq=literal(txt)
    if high-low+1!=len(seq):
        raise ValueError(txt)
    out={}
    for i,v in enumerate(seq):
        p.add(out,vector(v,scale),dz=scale*(low+i))
    return out


def table_polynomials(row):
    if row['name'] in LINKS:
        conway = {'L2a1{1}': {(0,1):1},'L2a1{0}':{(0,1):-1},
                  'L5a1{0}':{(0,3):1}, 'L6a4{0,0}':{(0,4):1}}[row['name']]
        assert p.polynomial_text(conway).replace(' ','') == row['conway_polynomial'].replace(' ','')
        A=p.specialize(conway)
        H=bivector(row['homflypt_polynomial_vector'])
        J=vector(literal(row['jones_polynomial_vector']))
    else:
        A=vector(literal(row['alexander_polynomial_vector']),2)
        A=p.shift(A,-(min(A)[0]+max(A)[0])//2)
        if sum(A.values())==-1: A=p.shift(A,coef=-1)
        J=vector(literal(row['jones_polynomial_vector']),2)
        H=bivector(row['homfly_polynomial_vector'],2)
    K=bivector(row['kauffman_polynomial_vector'])
    return dict(J=J, H=H, K=K, A=A)


def evaluate(n, word):
    H=p.homfly(n,word)
    J=p.specialize(H,True)
    if p.bracket_jones(n,word)!=J:
        raise ArithmeticError(('independent Jones calculations disagree',n,word))
    A=p.specialize(H)
    K=p.kauffman(n,word)
    return dict(J=J, H=H, K=K, A=A)


def audit_one(row):
    expected=table_polynomials(row)
    key=LINKS.get(row['name'],row['name'])
    choices=sorted(braids(row), key=lambda b: (len(b[1]), b[0]))
    options = []
    for n,w in choices:
        for sign in (1,-1):
            word = [sign*a for a in w]
            found = evaluate(n,word)
            diff = sorted(k for k in found if found[k]!=expected[k])
            options.append((len(diff), dict(name=key, source=row['name'], n=n, word=word,
                 source_mirror=sign<0, crossings=int(row['crossing_number']),
                 components=len(p.gauss(n,word)), discrepancy=diff,
                 **{k:p.serial(v) for k,v in found.items()})))
            if not diff:
                return options[-1][1]
    return min(options,key=lambda v:v[0])[1]


def all_records(rows, selected=False):
    for j,row in enumerate(rows):
        key=LINKS.get(row['name'],row['name'])
        if selected and key not in SELECT:
            continue
        try:
            rec = audit_one(row)
        except Exception:
            print('Failed on',key,flush=True)
            raise
        if rec['discrepancy'] or rec['source_mirror']:
            print(key, rec['discrepancy'],rec['source_mirror'], flush=True)
        if not selected and j%125==0:
            print('Classical polynomials',j,key,flush=True)
        yield rec
        if key in ('3_1','8_17','11n_34','11n_42'):
            mirror = key=='3_1'
            word = [-a for a in rec['word']] if mirror else rec['word'][::-1]
            extra = evaluate(rec['n'], word)
            if not mirror:
                assert all(p.serial(v)==rec[k] for k,v in extra.items())
            yield {**rec, 'name':('mirror_' if mirror else 'reverse_')+key,
                   'transformation':'mirror' if mirror else 'reverse',
                   'word':word, **{k:p.serial(v) for k,v in extra.items()}}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--extract',type=Path)
    ap.add_argument('--selected', action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.extract:
        extract(args.extract)
    file=args.out or DB/('selected_classical.jsonl' if args.selected else 'classical.jsonl')
    write_lines(file,all_records(read_lines(DB/'source.jsonl'),args.selected))
    records=list(read_lines(file))
    print('Checked',len(records),'nonmatches',sum(bool(x['discrepancy']) for x in records))


if __name__=='__main__':
    main()


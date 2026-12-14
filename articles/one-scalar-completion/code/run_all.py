"""Run from any directory with Python 3.11+ and SymPy 1.14.0."""
import argparse
import json
from pathlib import Path
import sys
import time
import frame, schur, sewing, charges, matching_traces, cones, graphs, distance, four

RESULTS=Path(__file__).resolve().parents[1]/'results'
TESTS={'four':four.run,'cones':cones.run, 'graphs':graphs.run, 'distance':distance.run, 'charges':charges.run,
       'matching_traces':matching_traces.run, 'frame':frame.run,
       'schur':schur.run, 'sewing':sewing.certify}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--verify',action='store_true',help="compare with bundled data (default)")
    group.add_argument('--write',action='store_true',help="replace generated result files")
    parser.add_argument('--only',nargs='+',choices=list(TESTS))
    args=parser.parse_args()
    if not __debug__:
        sys.exit("The checks require assertions. Remove the -O option.")
    if args.write:
        RESULTS.mkdir(exist_ok=True)
    for key in args.only or TESTS:
        then=time.monotonic()
        answer=json.dumps(TESTS[key](),ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n'
        path=RESULTS/(key+'.json')
        if args.write:
            path.write_text(answer,encoding='utf8',newline='\n')
        if json.loads(path.read_text(encoding='utf8'))!=json.loads(answer):
            sys.exit(f"Mismatch in {path.name}")
        print(key, 'written' if args.write else 'verified', round(time.monotonic()-then,2),'seconds',flush=True)


if __name__=='__main__':
    main()


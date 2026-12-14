"""Run the exact checks, compare with saved JSON and regenerate the plot."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import importlib
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
MODULES = ("growth","scalar_regions","mixed","obstruction","ward_geometry","cuts")
if not __debug__:
    raise SystemExit("Run without -O. The code uses assertions.")
sys.dont_write_bytecode = True


def dump(obj):
    return (json.dumps(obj, ensure_ascii=False, default=str, indent=2)+"\n").encode("utf-8")


def compute():
    for name in MODULES:
        print("Computing",name,flush=True)
        result = importlib.import_module(name).run()
        assert result
        yield name+".json",dump(result)
    plot=importlib.import_module("region_plot").generate().encode("ascii")
    yield "region.tex",plot


def main():
    parser=ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true",help="Check shipped files, the default")
    group.add_argument("--write",type=Path,metavar="DIR",help="Write new results into DIR")
    args=parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True,exist_ok=True)
    failed=[]
    for name,content in compute():
        print(" ",name,hashlib.sha256(content).hexdigest()[:16],flush=True)
        if args.write:
            (args.write/name).write_bytes(content)
        else:
            path=ROOT/("." if name=="region.tex" else "results")/name
            if not path.exists():
                failed.append(str(path)+" is missing")
            elif name.endswith(".json"):
                if json.loads(path.read_bytes())!=json.loads(content):
                    failed.append(name+" has a different value")
            elif path.read_bytes().replace(b"\r\n",b"\n")!=content:
                failed.append(name+" has different coordinates")
    if failed:
        raise SystemExit("\n".join(failed))
    print("PASS",len(MODULES),"data sets and the figure",flush=True)


if __name__=="__main__":
    main()


"""Run finite exact checks, numerical probes and, when requested, Lean."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import numpy
import sympy
import mpmath
import independent
import gaps
import twist
import contact

base=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lean",help="path to Lean 4.24 executable")
    parser.add_argument("--save",type=Path,help="write JSON to this path")
    opts=parser.parse_args()
    if not __debug__:raise RuntimeError("These checks require enabled assertions")
    result={"python":platform.python_version(),
            "packages":{s.__name__:s.__version__ for s in (numpy,sympy,mpmath)}}
    result['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(base.iterdir()) if p.suffix in ('.py','.lean') and p.name!="verify_release.py"}
    for m in [contact,independent,gaps,twist]:
        result[m.__name__]=m.run()
        print(m.__name__,"passed",flush=True)
    if opts.lean:
        cmd=opts.lean
        version=subprocess.check_output([cmd,"--version"]).decode('utf8','replace').strip()
        p=subprocess.run([cmd,"Discrete.lean"],cwd=base,stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
        s=p.stdout.decode("utf8","replace").strip()
        if p.returncode or "sorryAx" in s or "error:" in s:
            print(s)
            raise RuntimeError("Lean check failed")
        assert s.count("VertexBounds.")>=11
        result["lean"]={"version":version,"axioms_report":s.splitlines()}
        print("Lean passed",flush=True)
    else: result["lean"]="not run, use --lean to enable"
    s=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    if opts.save:opts.save.write_text(s,encoding="utf8")
    else:print(s)
if __name__=="__main__":main()

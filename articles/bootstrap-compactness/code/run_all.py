"""Reference verifier for all arithmetic certificates, Python >=3.10, stdlib only.
Run from any directory. The default is read-only and compares the archived report.
"""
import sys
sys.dont_write_bytecode=True
import argparse, json, tempfile, time
from pathlib import Path
import verify_bernstein as cubic
import verify_quintic as epsilon
import verify_stress as sigma
import verify_closed as lattice
import verify_witnesses as blocks
import verify_closed_witness as fullgrid
import verify_auxiliary as aux
import verify_potts as potts
import verify_families as families

ROOT=Path(__file__).resolve().parents[1]/"certificates"
def tamper():
    """Negative controls change copies only and leave the input files intact."""
    passed=[]
    def must_fail(f,tag):
        try: f()
        except ArithmeticError:
            passed.append(tag)
        else:raise ArithmeticError("negative control passed incorrectly: "+tag)
    with tempfile.TemporaryDirectory(prefix="bootstrap-check-") as tmp:
        file=Path(tmp)/"damaged.json"
        for mod,source,tag in ((cubic,cubic.FILE,"cubic"),(epsilon,epsilon.FILE,"epsilon"),
                               (sigma,sigma.SOURCE,"stress"),(lattice,lattice.FILE,"Newton"),
                               (potts,potts.FILE,"doublet"),(families,families.FILE,"family")):
            c=json.loads(source.read_text(encoding="utf8"))
            if mod is cubic:c["pieces"][0]["coeff"][0]=["-1","0"]
            elif mod is lattice:c["coefficients"][0][0]="95"
            elif mod is families:c["families"][0]["coefficients"][0][0]="16"
            elif mod is potts:c["tests"][0]["functional"]=[0]*len(c["tests"][0]["functional"])
            else:
                for t in c["terms"]:
                    if t[:3]==[0,0,0]:
                        t[3]="-123"
                        break
                else:c["terms"].append([0,0,0,"-123","0"])
            file.write_text(json.dumps(c),encoding="utf8")
            must_fail(lambda:mod.verify(file,verbose=False),tag)
    # All-zero first row cannot be a preconditioner.
    for kind in ("open","closed"):
        c=json.loads((ROOT/f"witness_{kind}.json").read_text(encoding="ascii"))
        c["left"][0]=[0]*len(c["left"])
        if kind=="closed":must_fail(lambda:fullgrid.verify(c,False,False),kind)
        else:must_fail(lambda:blocks.verify(kind,c,False),kind)
    return passed

def suite():
    d={}
    def step(name,fn):
        t=time.perf_counter()
        d[name]=fn()
        print(f"PASS  {name:32} {time.perf_counter()-t:6.2f} s",flush=True)
    step("exact_auxiliary",lambda:aux.verify(False))
    step("cubic_3d_total_zero",lambda:cubic.verify(verbose=False))
    step("epsilon_3d",lambda:epsilon.verify(verbose=False))
    step("stress_3d",lambda:sigma.verify(verbose=False))
    step("potts_3d",lambda:potts.verify(verbose=False))
    step("infinite_lattice",lambda:lattice.verify(verbose=False))
    step("lattice_families",lambda:families.verify(verbose=False))
    for name in ("open","pole","square"):
        step("witness_"+name,lambda:blocks.verify(name,verbose=False))
    step("witness_closed",lambda:fullgrid.verify(verbose=False,graph=False))
    step("rejected_modifications",tamper)
    return json.loads(json.dumps(d))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="replace only the derived verification report")
    parser.add_argument("--show",action="store_true",help="print the full machine-readable results")
    opt=parser.parse_args()
    d=suite()
    file=ROOT/"verification.json"
    if opt.write: file.write_bytes((json.dumps(d,indent=2,sort_keys=True)+"\n").encode("ascii"))
    expected=json.loads(file.read_text(encoding="ascii"))
    if d!=expected: raise ArithmeticError("derived report differs from archive")
    if opt.show:print(json.dumps(d,indent=2,sort_keys=True))
    print("PASS  all arithmetic checks, negative controls and archived bounds")


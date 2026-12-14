"""Run the exact checks, optional numerical probes and optional Lean check.

Example: python run_checks.py --lean lean --out reproduced.json
No installation and no network access are performed.
"""
import argparse, json, subprocess, shutil, os, platform, sys, importlib.metadata
from pathlib import Path
sys.dont_write_bytecode=True
import gram_exact
import energy_exact
import analytic_exact
import adjoint_exact
import moments_exact
import disk_threshold
import representation_exact

def main():
    if not __debug__:
        raise SystemExit("Run Python without -O. These checks use assertions.")
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,help="Optional UTF-8 JSON destination")
    parser.add_argument("--lean",metavar="EXE",help="Path to lean or command available on PATH")
    parser.add_argument("--no-numerics",action="store_true",help="Skip floating diagnostics")
    args=parser.parse_args()
    out={"python":platform.python_version(),
         "sympy":importlib.metadata.version("sympy")}
    for name,module in (("continued_Gram",gram_exact),("energy",energy_exact),("transformations",analytic_exact),("resolvent_moments",moments_exact),("disk_transition",disk_threshold),("adjoint_boundary",adjoint_exact),("descendants",representation_exact)):
        print("Running", name, flush=True)
        out[name]=module.run()
    if not args.no_numerics:
        import numerical_probes
        out["scipy"]=importlib.metadata.version("scipy")
        out["numerical_checks"]=numerical_probes.run()
    if args.lean:
        exe=shutil.which(args.lean) or str(Path(args.lean).resolve())
        root=Path(__file__).resolve().parent
        def lean(*argv):
            p=subprocess.run([exe,*argv],cwd=root,encoding="utf8",errors="replace",
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if p.returncode:
                raise RuntimeError(p.stdout)
            return p.stdout.strip()
        ver=lean("--version")
        print(ver,flush=True)
        output=lean("DiscreteChecks.lean")
        assert "sorryAx" not in output
        assert "Radial.first_negative_factor" in output
        out["lean"]={"version":ver,"kernel_report":output}
    else:
        out["lean"]="not run, pass --lean with a Lean 4.24.0 executable"
    if args.out:
        args.out.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("PASS.",sum(v["representative_blocks"] for v in out["continued_Gram"]["finite_grams"]),
          "Gram blocks,",out["energy"]["virasoro"]["all_exact_commutators"],"commutator checks,",
          out["transformations"]["Gegenbauer_polynomial_and_trace_tests"], "angular cases,",
          sum(x["commutator_matrix_checks"] for x in out["descendants"]), "Lie matrix checks,",
          len(out["transformations"]["boost_trace_certificates"]), "boost trace intervals,",
          out["adjoint_boundary"]["extrapolation_moments"],"one-sided extrapolation identities.")
    if not args.lean:
        print("Lean was skipped.")
    if args.no_numerics:
        print("Floating diagnostics were skipped.")

if __name__=="__main__":
    main()
